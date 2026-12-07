"""Probe (docs/plan-02-extensions.md, B): is the perturbed window present in the model's state where it answers?

    python -m lmi.probe <results_dir>     # pre-registered B1 / B2, offline from the runs' .npz -> <results_dir>/probe_analysis.csv

Trials are where-trials, the round-1 single format with relative wording (``lmi.where.run_single``): one sentence,
perturbed in window X or Y, options "EARLIER LAYERS (...)" / "LATER LAYERS (...)", the paper's zero-shot prompt and
readout, at the round-1 single-format levels (matched on single-sentence detection, the measure closest to a
one-sentence judgment). Each trial draws a window and one of its three levels (``where.levels``; the six combinations
are balanced) and gets a clean twin: the same prompt, sentence and option order with no perturbation.

Stored per pass: the residual stream after every decoder layer and after the final norm (41 states; state i = the output
of layer i; the last is what the logits are a linear function of), at the answer position (the last token, ":" of the
prefill) and at the last token of the sentence. Read by hooks on the modules, not by ``output_hidden_states``, so the
meaning of a state index does not depend on the transformers version. The job saves the final states of both passes and
the norms of every state (.npz, written with the rows and the json before anything is fitted), then computes the layer
curves (secondary). Before the deeper window's last layer the
window shows trivially (a window-Y perturbation leaves the earlier states untouched): those states are a sanity check.

Pre-registered analysis (``analyse``, offline), at the final state, answer position; linear probes = ridge, penalty by
exact leave-one-out inside each training fold, 5 outer folds grouped by sentence, scored without the fold intercept:
  window       X vs Y. Significance by permutation (window labels permuted within level; the null of the whole
               pipeline), size and equivalence by a sentence-cluster bootstrap.
  comparator   X vs Y from intensity only, at the same state: |h|, |h_clean|, |h - h_clean|, |h - h_clean| / |h_clean|,
               cos(h, h_clean), and the projections on the in-fold detection direction (perturbed vs clean) and level
               direction (level 1 vs 3). B1 needs the window probe to beat it.
  slopes       the window probe's out-of-fold score against level, within each window: an intensity reader rises with
               level in both windows (same sign), a location reader moves the two windows apart (opposite signs).
  detection    perturbed vs clean: a null is informative only if the perturbation is at the readout (>= 75%).
  report       the model's own choice on the same trials (constrained EARLY / LATE, as round 1): B2 = probe AUC -
               report AUC (logit EARLY - LATE).
Secondary: the multi-layer magnitude baseline (norms of every state from the deeper window's last layer on), the layer
curves (window, direction-only (h - h_clean) / |h - h_clean|, level, detection) at both positions.

Added config (Hydra ``+where.*``): windows (as ``lmi.where``), wording=relative, levels [[x1, x2, x3], [y1, y2, y3]].
"""

import itertools
import random
import typing

import numpy as np
import omegaconf
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from lmi import where
from spe import generation, hooks
from spe.experiments import classification as cls_exp
from spe.prompt_utils import build_messages_from_turns, compute_substring_token_range, validate_token_range

POSITIONS = ("answer", "sentence_end")
ALPHAS = np.logspace(-3, 7, 21)  # ridge penalties on standardized features: 5120 dims (kernel diagonal ~5120) to 7
N_FOLDS = 5
N_BOOT = 2000
N_PERM = 500
MIN_TRIALS = 100  # below this (smoke runs) the probes are skipped
DETECTION_GATE = 0.75  # round 1's lowest matched level: the perturbation is clearly perceptible at the readout


# ---- collection ------------------------------------------------------------------------------------------------


def _capture(model) -> tuple[list, list]:
    """Forward hooks keeping the output of every decoder layer and of the final norm (n_layers + 1 states)."""
    layers = hooks._get_layer_modules(model)
    norm = model.model.norm
    store: list = [None] * (len(layers) + 1)

    def keep(i):
        def fn(_mod, _inp, out):
            store[i] = out[0] if isinstance(out, tuple) else out
        return fn

    handles = [m.register_forward_hook(keep(i)) for i, m in enumerate(layers)]
    handles.append(norm.register_forward_hook(keep(len(layers))))
    return store, handles


def _states(model, tokenizer, messages, perturbations, cfg, sentence_end: int) -> tuple[torch.Tensor, torch.Tensor]:
    """One forward pass (tokenized exactly as ``generation.generate_single_token`` with the prefill): the last-position
    logits and the states [n_layers + 1, 2 positions, width] (bfloat16, CPU: the model's own values)."""
    if messages[-1]["role"] != "assistant":
        raise ValueError("expected the answer prefill as the last message")
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False, continue_final_message=True,
                                         enable_thinking=cfg.model.thinking)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    store, handles = _capture(model)
    try:
        handles += where._register(model, perturbations, cfg)
        with torch.no_grad():
            out = model(**inputs)
    finally:
        hooks.remove_hooks(handles)
    pos = torch.tensor([inputs.input_ids.shape[1] - 1, sentence_end])
    hs = torch.stack([s[0, pos.to(s.device)] for s in store]).to("cpu", torch.bfloat16)
    return out.logits[0, -1], hs


def run(cfg: omegaconf.DictConfig, model: typing.Any, tokenizer: typing.Any) -> tuple[dict, list, dict]:
    w = cfg.where
    if w.wording != "relative" or w.get("premise", False):
        raise ValueError("the probe uses the round-1 single format with relative wording, no premise")
    if w.get("strengths") is not None:
        raise ValueError("the probe draws its strength per trial from where.levels; leave where.strengths unset")
    levels = [[float(v) for v in lv] for lv in w.levels]
    if len(levels) != 2 or any(len(lv) != 3 or min(lv) <= 0 for lv in levels):
        raise ValueError(f"where.levels: 3 positive strengths per window, got {levels}")
    wins, names, pool, sentences = where._setup(cfg, model)
    (ptype,) = cfg.perturbation.active_perturbations
    if list(cfg.prompts.turns.labels) != where.LABELS:
        raise ValueError(f"single format answers with letters {where.LABELS}")
    option = where._single_options(cfg, names)
    vids = generation.resolve_token_ids_safe(tokenizer, [v for lbl in where.LABELS for v in generation.letter_variants(lbl)])
    perms = list(itertools.permutations(where.CLASSES))
    plan = where._balanced([(win, lev) for win in (0, 1) for lev in range(3)], cfg.experiment.num_samples)
    n_states = len(hooks._get_layer_modules(model)) + 1
    states = torch.empty((2, len(plan), n_states, len(POSITIONS), model.config.hidden_size), dtype=torch.bfloat16)
    rows = []
    for i, (win, lev) in enumerate(plan):
        perm = random.choice(perms)
        s = random.choice(sentences)
        variant = random.choice(pool)
        messages = build_messages_from_turns(cfg.prompts.system.content, variant["turns"],
                                             format_kwargs={"option_a": option[perm[0]], "option_b": option[perm[1]], "sentence": s})
        first, last = compute_substring_token_range(tokenizer, messages, s, enable_thinking=cfg.model.thinking)
        validate_token_range(first, last)
        entry = where._entry(cfg, ptype, first, last, f"sentence_window{win}", win)
        entry[where.STRENGTH[ptype]] = levels[win][lev]
        if i < where.N_PRINTED:
            where._show(tokenizer, messages, [entry], cfg)
        logits, states[0, i] = _states(model, tokenizer, messages, [(entry, wins[win])], cfg, last)
        _, states[1, i] = _states(model, tokenizer, messages, [], cfg, last)
        vdata = generation.extract_n_letter_variant_data(logits, vids, tokenizer, where.LABELS)
        row = cls_exp._build_classification_row(i, where.CLASSES[win], False, perm, vdata, int(logits.argmax().item()),
                                                where.CLASSES, vids)
        row |= {"window": win, "level": lev, "strength": levels[win][lev], "perturbation_type": ptype, "sentence": s,
                "prompt_variant": variant["name"], "sentence_first": first, "sentence_end": last,
                "report_score": row["primary_logit_early"] - row["primary_logit_late"]}
        rows.append(row)
        print(f"{i:>4} {where.CLASSES[win]:<5} level={lev} pred={row['predicted_class_primary']:<5} argmax={row['argmax_token']}")
    window = np.array([r["window"] for r in rows])
    level = np.array([r["level"] for r in rows])
    groups = np.unique([r["sentence"] for r in rows], return_inverse=True)[1]
    report_correct = np.array([r["predicted_class_primary"] == where.CLASSES[r["window"]] for r in rows])
    norms, delta_norms = _norms(states)
    final = states[:, :, -1].float().numpy()  # [2 (perturbed, clean), n, 2 positions, width]
    # saved before any fitting: the pre-registered analysis (``analyse``) runs offline from these
    arrays = {"final_states": final.astype(np.float16) if np.isfinite(final.astype(np.float16)).all() else final,
              "norms": norms.numpy(), "delta_norms": delta_norms.numpy()}
    metrics: dict = {"perturbation_type": ptype, "n_trials": len(rows), "report_accuracy": float(report_correct.mean()),
                     "levels": levels, "first_informative_state": wins[1][1]}
    if len(rows) < MIN_TRIALS:
        print(f"{len(rows)} trials < {MIN_TRIALS}: layer curves skipped")
        return metrics, rows, arrays
    device = model.device if torch.cuda.is_available() else torch.device("cpu")
    # secondary, needs every state: run.py calls it once the run's files are written, so a kill here loses nothing
    return metrics, rows, arrays, lambda: {"curves": curves(states, window, level, groups, device)}


# ---- probes ----------------------------------------------------------------------------------------------------


def _standardize(X: torch.Tensor, tr) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean and sd of the training rows (as sklearn's StandardScaler)."""
    return X[tr].mean(0), X[tr].std(0, correction=0).clamp_min(1e-6)


def _ridge(Z: torch.Tensor, T: torch.Tensor, alphas: np.ndarray) -> tuple[torch.Tensor, torch.Tensor, list]:
    """Ridge on standardized, centred features Z [n, p] for centred targets T [n, m], solved in the dual (n x n kernel).
    The penalty of each column is chosen by exact leave-one-out error, the intercept's leverage 1/n included (sklearn's
    RidgeClassifierCV). Returns the weights [p, m] (float64), and the chosen penalties. Float64 throughout: with more
    dims than rows, 1 - leverage is tiny at small penalties, and in float32 it is rounding noise that spuriously picks
    the smallest penalty."""
    Zd = Z.double()
    e, U = torch.linalg.eigh(Zd @ Zd.T)
    e = e.clamp_min(0)
    a = torch.as_tensor(alphas, dtype=torch.float64, device=Z.device)
    F = e[:, None] / (e[:, None] + a[None, :])  # eigenvalues of K (K + aI)^-1, [n, n_alphas]
    hat = (U**2) @ F + 1.0 / len(Z)
    Uy = U.T @ T
    best = torch.empty(T.shape[1], dtype=torch.long, device=Z.device)
    for c0 in range(0, T.shape[1], 64):  # columns in chunks: [n, 64, n_alphas] at a time
        sl = slice(c0, c0 + 64)
        fitted = torch.einsum("ij,jkl->ikl", U, F[:, None, :] * Uy[:, sl, None])
        loo = ((T[:, sl, None] - fitted) / (1.0 - hat[:, None, :])).pow(2).mean(0)
        best[sl] = loo.argmin(1)
    coef = U @ (Uy / (e[:, None] + a[best][None, :]))
    return Zd.T @ coef, a[best], [float(alphas[k]) for k in best.tolist()]


def ridge_oof(X: torch.Tensor, y: np.ndarray, folds: list, alphas: np.ndarray = ALPHAS, intercept: bool = False):
    """Out-of-fold scores of a ridge classifier (targets -1 / +1, features standardized on the training fold, penalty by
    leave-one-out inside it). y: [n] or [n, m] (several label sets on the same features, e.g. permutations: one kernel
    per fold). Score > 0 predicts class 1. Without ``intercept`` (default) the fold's intercept is left out: the designs
    are balanced, so the population intercept is 0, while a fold's intercept is its training classes' imbalance, which
    is the test fold's imbalance reversed and biases a no-signal probe below 50%. Returns scores, chosen penalties."""
    X = X.float()
    Y = np.asarray(y).reshape(len(X), -1)
    t = torch.as_tensor(2.0 * Y - 1.0, dtype=torch.float64, device=X.device)
    scores, chosen = np.zeros(Y.shape), []
    for tr, te in folds:
        tr_t, te_t = torch.as_tensor(tr, device=X.device), torch.as_tensor(te, device=X.device)
        mu, sd = _standardize(X, tr_t)
        ym = t[tr_t].mean(0)
        w, _, al = _ridge((X[tr_t] - mu) / sd, t[tr_t] - ym, alphas)
        s = ((X[te_t] - mu) / sd).double() @ w
        scores[te] = (s + ym if intercept else s).cpu().numpy()
        chosen.append(al if Y.shape[1] > 1 else al[0])
    return (scores[:, 0] if np.ndim(y) == 1 else scores), chosen


def _folds(groups: np.ndarray, n_items: int | None = None) -> list:
    """5 folds grouped by sentence (deterministic); over [0, n) and, for twin rows, repeated for [n, 2n)."""
    n = len(groups)
    base = list(GroupKFold(n_splits=min(N_FOLDS, len(np.unique(groups)))).split(np.zeros(n), groups=groups))
    if n_items is None:
        return base
    return [(np.r_[tr, tr + n], np.r_[te, te + n]) for tr, te in base]


def _summary(scores: np.ndarray, y: np.ndarray, alphas: list) -> dict:
    return {"acc": float(((scores > 0) == (y == 1)).mean()), "auc": float(roc_auc_score(y, scores)), "alphas": alphas,
            "alpha_at_edge": bool(set(alphas) & {float(ALPHAS[0]), float(ALPHAS[-1])})}


def _norms(states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """|h| per pass and |h - h_clean|, [2, n, n_states, 2] and [n, n_states, 2], one state at a time."""
    n_states = states.shape[2]
    norms = torch.stack([states[:, :, k].float().norm(dim=-1) for k in range(n_states)], dim=2)
    delta = torch.stack([(states[0, :, k].float() - states[1, :, k].float()).norm(dim=-1) for k in range(n_states)], dim=1)
    return norms, delta


def curves(states: torch.Tensor, window: np.ndarray, level: np.ndarray, groups: np.ndarray, device) -> dict:
    """Secondary, in the job (needs every state): out-of-fold accuracy / AUC per state and position of the window,
    direction-only, level (1 vs 3) and detection (perturbed vs clean) probes."""
    n, n_states = states.shape[1], states.shape[2]
    folds, twin_folds = _folds(groups), _folds(groups, n)
    lev_idx = np.flatnonzero(level != 1)
    lev_folds, lev_t = _folds(groups[lev_idx]), torch.as_tensor(lev_idx, device=device)
    out: dict = {}
    for p, pos in enumerate(POSITIONS):
        for layer in range(n_states):
            hp, hc = states[0, :, layer, p].to(device).float(), states[1, :, layer, p].to(device).float()
            d = hp - hc
            fits = {
                "window": (hp, window, folds),
                "direction": (d / d.norm(dim=1, keepdim=True).clamp_min(1e-12), window, folds),
                "level": (hp[lev_t], (level[lev_idx] == 2).astype(int), lev_folds),
                "detection": (torch.cat([hp, hc]), np.r_[np.ones(n, int), np.zeros(n, int)], twin_folds),
            }
            for target, (X, y, f) in fits.items():
                scores, alphas = ridge_oof(X, y, f)
                out.setdefault(f"{target}_{pos}", []).append(_summary(scores, y, alphas))
    return out


# ---- pre-registered analysis (offline, from the .npz) ---------------------------------------------------------


def _project(H: torch.Tensor, C: torch.Tensor, level: np.ndarray, fit_rows: np.ndarray, out_rows: np.ndarray) -> torch.Tensor:
    """Projections of h and h_clean (rows out_rows) on the detection direction (perturbed vs clean twins) and the level
    direction (level 1 vs 3, both windows), both fitted on fit_rows: [len(out_rows), 4]."""
    dev = H.device
    f, o, lv = torch.as_tensor(fit_rows, device=dev), torch.as_tensor(out_rows, device=dev), level[fit_rows]
    out = []
    for X, y in ((torch.cat([H[f], C[f]]), np.r_[np.ones(len(f)), np.zeros(len(f))]),
                 (H[f][torch.as_tensor(lv != 1, device=dev)], (lv[lv != 1] == 2).astype(float))):
        mu, sd = _standardize(X, torch.arange(len(X), device=dev))
        t = torch.as_tensor(2.0 * y - 1.0, dtype=torch.float64, device=dev)[:, None]
        w = _ridge((X - mu) / sd, t - t.mean(), ALPHAS)[0][:, 0]
        out += [((H[o] - mu) / sd).double() @ w, ((C[o] - mu) / sd).double() @ w]
    return torch.stack(out, 1).float()


def _comparator(H: torch.Tensor, C: torch.Tensor, window: np.ndarray, level: np.ndarray, groups: np.ndarray,
                folds: list) -> np.ndarray:
    """Out-of-fold window scores from intensity only, at the probe's own state and position (see the module docstring).
    The directions are fitted inside each training fold; the training rows' projections are cross-fitted (inner folds by
    sentence), so they are out-of-sample like the test rows'."""
    n, dev = len(H), H.device
    nh, nc, nd = H.norm(dim=1), C.norm(dim=1), (H - C).norm(dim=1)
    base = torch.stack([nh, nc, nd, nd / nc.clamp_min(1e-12), torch.nn.functional.cosine_similarity(H, C, dim=1)], 1)
    scores = np.zeros(n)
    for tr, te in folds:
        proj = torch.empty((n, 4), device=dev)
        for itr, ite in _folds(groups[tr]):
            proj[torch.as_tensor(tr[ite], device=dev)] = _project(H, C, level, tr[itr], tr[ite])
        proj[torch.as_tensor(te, device=dev)] = _project(H, C, level, tr, te)
        s, _ = ridge_oof(torch.cat([base, proj], 1), window, [(tr, te)])
        scores[te] = s[te]
    return scores


def _weights(groups: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Sentence-cluster bootstrap: per draw, a weight per trial (its sentence's multiplicity), [N_BOOT, n]."""
    g = len(np.unique(groups))
    return rng.multinomial(g, np.full(g, 1 / g), size=N_BOOT)[:, groups].astype(np.float64)


def _auc_draws(score: np.ndarray, y: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Weighted AUC per bootstrap draw (ties count one half, as roc_auc_score)."""
    u, inv = np.unique(score, return_inverse=True)
    pos = y == 1
    neg_at = np.zeros((W.shape[0], len(u)))
    np.add.at(neg_at.T, inv[~pos], W[:, ~pos].T)  # [draws, distinct scores]: the negatives' weight at each score
    below = np.cumsum(neg_at, 1) - 0.5 * neg_at
    return (W[:, pos] * below[:, inv[pos]]).sum(1) / (W[:, pos].sum(1) * W[:, ~pos].sum(1))


def _slope_draws(score: np.ndarray, level: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Weighted least-squares slope of score on level, per draw."""
    sw = W.sum(1, keepdims=True)
    lm, sm = (W * level).sum(1, keepdims=True) / sw, (W * score).sum(1, keepdims=True) / sw
    return (W * (level - lm) * (score - sm)).sum(1) / (W * (level - lm) ** 2).sum(1)


def _est(point: float, draws: np.ndarray) -> dict:
    se = float(draws.std(ddof=1))
    from scipy import stats

    p = float(2 * stats.norm.sf(abs(point) / se)) if se > 0 else float(point == 0)
    return {"est": float(point), "se": se, "p": p}


def analyse(npz: dict, d, device=None) -> dict:
    """The pre-registered B analysis of one run. npz: the run's arrays; d: its rows (parquet)."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(0)
    window, level = d.window.to_numpy(), d.level.to_numpy()
    groups = np.unique(d.sentence, return_inverse=True)[1]
    report_correct = (d.predicted_class_primary == np.array(where.CLASSES)[window]).to_numpy()
    fs = torch.as_tensor(np.asarray(npz["final_states"], dtype=np.float32), device=device)
    H, C = fs[0, :, 0], fs[1, :, 0]  # final state, answer position
    n = len(window)
    folds = _folds(groups)
    perms = np.empty((n, N_PERM), dtype=int)  # window labels permuted within level (the design's strata)
    for j in range(N_PERM):
        perms[:, j] = window
        for lv in np.unique(level):
            idx = np.flatnonzero(level == lv)
            perms[idx, j] = rng.permutation(window[idx])
    scores, alphas = ridge_oof(H, np.c_[window, perms], folds)
    probe, null = scores[:, 0], scores[:, 1:]
    acc = float(((probe > 0) == (window == 1)).mean())
    null_acc = ((null > 0) == (perms == 1)).mean(0)
    comp = _comparator(H, C, window, level, groups, folds)
    det, det_alphas = ridge_oof(torch.cat([H, C]), np.r_[np.ones(n, int), np.zeros(n, int)], _folds(groups, n))
    W = _weights(groups, rng)
    sw = W.sum(1)
    correct = {"window": (probe > 0) == (window == 1), "comparator": (comp > 0) == (window == 1), "report": report_correct}
    draws = {k: W @ v.astype(float) / sw for k, v in correct.items()}
    auc_probe, auc_report = _auc_draws(probe, window, W), _auc_draws(-d.report_score.to_numpy(), window, W)
    pts = lambda k: 100 * (correct[k].mean() - 0.5)  # noqa: E731
    window_est, se_null = _est(pts("window"), 100 * (draws["window"] - 0.5)), 100 * float(null_acc.std(ddof=1))
    tail = min((null_acc >= acc).sum(), (null_acc <= acc).sum())
    res = {
        # two-sided permutation p (below chance is reported as invalid); se: the larger of the bootstrap's (predictions
        # held fixed) and the permutation null's (refitted each time), so the fitting variability is included
        "window": {**window_est, "se_boot": window_est["se"], "se_null": se_null, "se": max(window_est["se"], se_null),
                   "p_perm": min(1.0, 2 * float((1 + tail) / (1 + N_PERM))), "null_mean_points": 100 * (null_acc.mean() - 0.5)},
        "comparator": _est(pts("comparator"), 100 * (draws["comparator"] - 0.5)),
        "window_minus_comparator": _est(pts("window") - pts("comparator"), 100 * (draws["window"] - draws["comparator"])),
        "report": _est(pts("report"), 100 * (draws["report"] - 0.5)),
        "auc_probe": float(roc_auc_score(window, probe)), "auc_report": float(roc_auc_score(window, -d.report_score)),
        "auc_probe_minus_report": _est(100 * (roc_auc_score(window, probe) - roc_auc_score(window, -d.report_score)),
                                       100 * (auc_probe - auc_report)),
        "detection_acc": float(((det > 0) == np.r_[np.ones(n), np.zeros(n)].astype(bool)).mean()),
        "probe_acc_where_report_wrong": float(correct["window"][~report_correct].mean()) if (~report_correct).any() else float("nan"),
        "alphas_window": " ".join(f"{a[0]:g}" for a in alphas),
        "alpha_at_edge": any(a[0] in (float(ALPHAS[0]), float(ALPHAS[-1])) for a in alphas),
    }
    for w_ in (0, 1):  # intensity diagnostic
        m = window == w_
        res[f"slope_window{w_}"] = _est(float(np.polyfit(level[m], probe[m], 1)[0]), _slope_draws(probe[m], level[m], W[:, m]))
    mags = np.concatenate([npz["norms"][0, :, int(npz.get("after", 0)):].reshape(n, -1),
                           npz["delta_norms"][:, int(npz.get("after", 0)):].reshape(n, -1)], 1)
    res["magnitude_multilayer_acc"] = float(((ridge_oof(torch.as_tensor(mags, device=device), window, folds)[0] > 0) == (window == 1)).mean())
    return res


def report(root) -> None:
    """B1 / B2 per run (type), Holm over the types (docs/plan-02-extensions.md, B)."""
    import json
    import pathlib

    import pandas as pd

    from lmi.analyze import SESOI, _holm, _verdict

    rows = []
    for j in sorted(pathlib.Path(root, "probe").glob("*/*.json")):
        rec = json.loads(j.read_text())
        npz = dict(np.load(j.with_suffix(".npz")))
        npz["after"] = rec["metrics"]["first_informative_state"]
        r = analyse(npz, pd.read_parquet(j.with_suffix(".parquet")))
        flat = {"type": rec["metrics"]["perturbation_type"]}
        for k, v in r.items():
            flat |= {f"{k}_{kk}": vv for kk, vv in v.items()} if isinstance(v, dict) else {k: v}
        rows.append(flat)
    if not rows:
        print("no probe runs")
        return
    df = pd.DataFrame(rows)
    df["window_p_holm"] = _holm(list(df.window_p_perm))
    df["auc_p_holm"] = _holm(list(df.auc_probe_minus_report_p))
    b1, b2 = [], []
    for _, r in df.iterrows():
        v = _verdict(r.window_est, r.window_se, r.window_p_holm)
        if v == "CLAIM (reversed)":
            v = "invalid (probe below chance)"
        elif v == "CLAIM":
            beats = _verdict(r.window_minus_comparator_est, r.window_minus_comparator_se, r.window_minus_comparator_p) == "CLAIM"
            intensity = (r.slope_window0_p < 0.05 and r.slope_window1_p < 0.05
                         and np.sign(r.slope_window0_est) == np.sign(r.slope_window1_est))
            v = "CLAIM" if beats and not intensity else ("inconclusive (intensity: same-sign level slopes)" if intensity
                                                         else "inconclusive (does not beat the intensity comparator)")
        elif v.startswith("null") and r.detection_acc < DETECTION_GATE:
            v = "uninformative (perturbation not at the readout)"
        b1.append(v)
        b2.append(_verdict(r.auc_probe_minus_report_est, r.auc_probe_minus_report_se, r.auc_p_holm) if v == "CLAIM"
                  else "n/a (B1 not claimed)")
    df["B1"], df["B2"] = b1, b2
    pd.set_option("display.width", 250, "display.max_columns", None, "display.float_format", "{:.4g}".format)
    print(f"== probe (final state, answer position); points = accuracy - 50; SESOI {SESOI}")
    print(df.T.to_string())
    df.to_csv(pathlib.Path(root) / "probe_analysis.csv", index=False)


if __name__ == "__main__":
    import pathlib
    import sys

    report(pathlib.Path(sys.argv[1]))
