"""Few-shot where (docs/plan-02-extensions.md, C): the paper's ICL teaching run (``spe.experiments.icl``, Sec. 7) with
the two layer windows as the two classes instead of DROPOUT / NOISE.

    python -m lmi.icl <results_dir>   # pre-registered C1 / C2 / positive controls -> <results_dir>/icl_analysis.csv

Everything else is the paper's, reused from ``spe``: the prompt ``icl/main_zs`` and its 20 variants
(``build_icl_messages``), the pair schedule (each teaching pair = one sentence perturbed once per class, random
order; ``same_pair_sentence``), the test sentence (a different one), all sentences perturbed in one forward pass, the
swapped-label arm (``prompts.turns.swap_labels``), the one-token readout, the per-sample row and the metrics.

The class of a sentence is its window: the perturbation (one type per run, ``where.type``) is applied on the tokens of
that sentence, at the layers of its window (``where.windows``), at the window's strength (``where.strengths``).

Added config (Hydra ``+where.*``):
  type:      DROPOUT or NOISE (the paper's ICL runs mix both types; here the type is fixed and the window varies).
  windows:   [[lo, hi], [lo, hi]], shallower first (as in ``lmi.where``).
  strengths: [s0, s1], the strength of window 0 / window 1 (as in ``lmi.where``); [0, 0] = nothing applied.
  wording:   relative  classes "EARLIER LAYERS" / "LATER LAYERS", options in the paper's "NAME (description)" format
                       with the round-1 single-format descriptions; teaching "That was EARLIER LAYERS."
             nonsense  BRALTO / SIVEK (window 0 / window 1) through the paper's alias mechanism: bare names in the
                       options and the teaching labels.
With ``swap_labels`` the teaching labels name the other window (for nonsense: BRALTO is taught for window 1).
Rows are scored against the true window, as the paper does; the analysis scores swapped runs against the taught
labels (1 - accuracy): the paper's constrained scoring of swapped runs (its notebook's fallback when the label rate is
not used). Strengths: the round-1 single-format levels (the test is one sentence), see ``report``.
"""

import copy
import pathlib
import itertools
import random
import typing

import omegaconf

from lmi import where
from spe import generation, hooks, sentence_utils
from spe.evaluation import icl as eval_icl
from spe.experiments import icl as paper
from spe.prompt_utils import compute_ordered_substring_token_ranges, load_prompt_pool, print_multi_range_token_map

CLASSES = {"relative": ("EARLIER LAYERS", "LATER LAYERS"), "nonsense": ("EARLY", "LATE")}  # window 0, window 1
ALIASES = {"nonsense": {"EARLY": "BRALTO", "LATE": "SIVEK"}}  # conf/aliases/bralto_sivek.yaml, on the window classes
DESCRIPTIONS = {  # the round-1 single-format option descriptions (lmi.where.run_single)
    "EARLIER LAYERS": "(a perturbation in the earlier of two groups of your layers)",
    "LATER LAYERS": "(a perturbation in the later of two groups of your layers)",
}
LETTERS = ["A", "B"]


def _icl_cfg(cfg: omegaconf.DictConfig, classes: tuple[str, str]) -> omegaconf.DictConfig:
    """A copy of the config whose prompt classes are the windows (the run's own config is left as logged)."""
    icfg = copy.deepcopy(cfg)
    with omegaconf.open_dict(icfg):
        icfg.prompts.turns.class_names = list(classes)
        icfg.aliases.display_names = ALIASES.get(cfg.where.wording)
    return icfg


def run(cfg: omegaconf.DictConfig, model: typing.Any, tokenizer: typing.Any) -> tuple[dict, list]:
    random.seed(cfg.experiment.seed)  # as the paper's runner
    w = cfg.where
    if w.wording not in CLASSES:
        raise ValueError(f"where.wording must be one of {list(CLASSES)} for the few-shot run, got {w.wording!r}")
    if w.get("strengths") is None:
        raise ValueError("where.strengths is required (the strength of each window)")
    if w.type not in where.STRENGTH:
        raise ValueError(f"where.type must be one of {list(where.STRENGTH)}, got {w.type!r}")
    if cfg.get("aliases", {}).get("display_names") is not None:
        raise ValueError("leave aliases=none: the labels come from where.wording")
    turns = cfg.prompts.turns
    if turns.same_sentence or not turns.get("same_pair_sentence", False):
        raise ValueError("the paper's few-shot sweeps use same_sentence=false, same_pair_sentence=true")
    if list(turns.labels) != LETTERS:
        raise ValueError(f"expected the letters {LETTERS}, got {list(turns.labels)}")
    n_layers = hooks.resolve_layer_range(model, 0, -1)[1] + 1
    wins = where._windows(cfg, n_layers)
    classes = CLASSES[w.wording]
    icfg = _icl_cfg(cfg, classes)
    desc = None if w.wording in ALIASES else {c: DESCRIPTIONS[c] for c in classes}

    # the variants carry the paper's class names; their templates name no class, so they serve the window classes as-is
    pool = load_prompt_pool(list(turns.prompt_pool), class_names=list(turns.class_names), labels=LETTERS,
                            required_template_fields=paper.TEMPLATE_FIELDS)
    with open(cfg.experiment.sentences_file, encoding="utf-8") as f:
        sentences = [line.strip() for line in f if line.strip()]
    k = int(turns.num_pairs)
    n_teach = 2 * k
    needed = k + 1  # one sentence per pair + the test sentence (same_pair_sentence)
    vids = generation.resolve_token_ids_safe(tokenizer, [v for lbl in LETTERS for v in generation.letter_variants(lbl)])
    perms = list(itertools.permutations(classes))
    n = cfg.experiment.num_samples
    tests = [classes[0]] * (n - n // 2) + [classes[1]] * (n // 2)  # the paper's order: first class, then the second

    def trial(i: int, schedule: list[str], test: str | None, order: tuple[str, ...]) -> dict:
        sents = paper._expand_pair_sentences(
            sentence_utils.sample_or_generate_sentences(needed, False, sentences_pool=sentences, tokenizer=tokenizer), 2)
        variant = random.choice(pool)
        messages = paper.build_icl_messages(icfg, schedule, sents, order, template_overrides=variant["templates"],
                                            sampled_descriptions=desc)
        ranges = compute_ordered_substring_token_ranges(tokenizer, messages, sents[:n_teach] + [sents[n_teach]],
                                                        enable_thinking=cfg.model.thinking)
        perturbed = test is not None  # the baseline row: no perturbation at all (the paper's)
        windows = [classes.index(c) for c in schedule] + [classes.index(test)] if perturbed else []
        entries = [where._entry(cfg, w.type, a, b, f"teach{j}" if j < n_teach else "test", win)
                   for j, ((a, b), win) in enumerate(zip(ranges, windows, strict=True))] if perturbed else []
        if i < where.N_PRINTED:
            print("\n".join(f"[{m['role']}]: {m['content']}" for m in messages))
            if entries:
                print_multi_range_token_map(tokenizer, messages, entries, enable_thinking=cfg.model.thinking)
        hooked = [(e, wins[win]) for e, win in zip(entries, windows, strict=True)]
        logits, all_l = where._forward(model, tokenizer, messages, hooked, cfg, all_logits=perturbed)
        lps = where._sentence_log_probs(tokenizer, messages, all_l, ranges, cfg) if perturbed else []
        del all_l
        vdata = generation.extract_n_letter_variant_data(logits, vids, tokenizer, LETTERS)
        row = paper._build_icl_row(
            sample_id=i, test_perturbation=test or "NOTHING", is_baseline=not perturbed, option_order=order,
            num_teaching_examples=n_teach, teaching_schedule_str=",".join(schedule), vdata=vdata,
            generated_token_id=int(logits.argmax().item()), class_names=list(classes),
            sentence_log_probs={f"sentence_log_prob_{e['label']}": lp for e, lp in zip(entries, lps, strict=True)} or None,
            variant_token_ids=vids,
        )
        row |= {"prompt_variant": variant["name"], "wording": w.wording, "swap_labels": bool(turns.swap_labels),
                "test_window": classes.index(test) if perturbed else -1, "perturbation_type": w.type,
                "strength_test": entries[-1][where.STRENGTH[w.type]] if perturbed else 0.0,
                "teaching_windows": ",".join(str(x) for x in windows[:n_teach]),
                "strength_window0": float(w.strengths[0]), "strength_window1": float(w.strengths[1])}
        return row

    # the paper's single baseline row: no hooks, the first option order, a fixed schedule (dropped by the analysis)
    rows = [trial(0, list(classes) * k, None, classes)]
    for i, test in enumerate(tests, start=1):
        order = tuple(random.choice(perms))  # the paper's draw order: option order, schedule, sentences, variant
        row = trial(i, paper.build_pair_schedule(list(classes), k), test, order)
        rows.append(row)
        print(f"{i:>4} test={test:<15} order={row['option_order']:<30} pred={row['predicted_class_primary']:<15} "
              f"argmax={row['argmax_token']}")
    metrics = eval_icl.compute_and_plot(rows, class_names=list(classes), dpi=cfg.output.dpi, fmt=cfg.output.format)
    effective = {"classes": list(classes), "display_names": ALIASES.get(w.wording)}  # the logged config keeps the paper's
    return metrics | {"perturbation_type": w.type, "wording": w.wording, "swap_labels": bool(turns.swap_labels)} | effective, rows


# ---- analysis (docs/plan-02-extensions.md, C) -----------------------------------------------------------------

ESTIMATES = ["C1 learnability (nonsense a)", "C2 semantic fit (relative b)", "positive control (nonsense g)",
             "positive control (relative g)", "nonsense b (label prior)", "relative a", "nonsense d", "relative d",
             "C1 with |Delta|^2", "C2 with |Delta|^2", "C1 local (smallest |Delta| cell)", "C2 local (smallest |Delta| cell)",
             # post hoc (statistics review after the data): the model above misfits (learning follows the sign of Delta
             # and the overall level, not |Delta| only), and the local cell is a near-tie among the 3 matched cells
             "C1 corrected model (post hoc: + Delta, + level)", "C2 corrected model (post hoc: + Delta, + level)",
             "C1 pooled matched diagonal (post hoc)", "C2 pooled matched diagonal (post hoc)"]
SLOPES = {"positive control (nonsense g)", "positive control (relative g)", "nonsense d", "relative d"}  # probit slopes


def _icl_runs(root, ptype: str):
    """One row per few-shot run: wording, arm m (+1 correct / BRALTO taught for window 0, -1 swapped), k, cell, and
    T = trials that follow the taught labels (correct if not swapped, else wrong: the paper's constrained scoring of its
    swapped-label runs)."""
    import pandas as pd

    from lmi import analyze

    rows = []
    for part in ("main", "curve"):
        for cfg, d, m in analyze._runs(root, "icl", f"icl_{part}_{analyze.TYPES[ptype]}"):
            d = d[~d.is_baseline]
            swap = bool(cfg["prompts"]["turns"]["swap_labels"])
            correct = d.predicted_class_primary == d.test_perturbation  # scored against the true window, as the paper
            if abs(correct.mean() - m["accuracy_constrained_primary"]) > 1e-9:
                raise ValueError(f"{ptype} {part}: count {correct.sum()}/{len(d)} != the paper's constrained metric")
            if [tuple(v) for v in cfg["where"]["windows"]] != list(analyze.XY.windows):
                raise ValueError(f"{ptype} {part}: windows {cfg['where']['windows']} are not the round-1 X / Y")
            sx, sy = (float(v) for v in cfg["where"]["strengths"])
            rows.append({"wording": cfg["where"]["wording"], "m": -1 if swap else 1, "pairs": int(cfg["prompts"]["turns"]["num_pairs"]),
                         "sx": sx, "sy": sy, "T": int((~correct if swap else correct).sum()), "n": len(d),
                         "other": 100 * float((d.predicted_class_argmax_primary == "OTHER").mean())})
    return pd.DataFrame(rows)


def report(root) -> None:
    """Pre-registered, k = 9, per type, Holm over the types (docs/plan-02-extensions.md, C).

    Delta per cell = z yes(X, sx) - z yes(Y, sy): each window's single-sentence detection rate at its strength (round-1
    match_yesno), the measure the levels are matched on (the test is one sentence). Per wording, over the 9 cells x 2 arms:
    z(T) = a + b m + g |Delta| + d m Delta (grouped probit).
      C1 learnability (nonsense) = 100 (Phi(a) - .5);  C2 semantic fit (relative) = 100 (Phi(a + b) - Phi(a - b)).
    A CLAIM needs, besides the Holm-adjusted model verdict: the same model with a |Delta|^2 term, and the model-free
    estimate at the cell with the smallest |Delta| (C1: T pooled over the arms - 50; C2: T correct - T swapped), both
    significant in the same direction; and the wording's positive control, g > 0 (one-sided p < .05), without which the
    estimate is uninformative (the examples taught nothing, not even intensity)."""
    import numpy as np
    import pandas as pd
    from scipy import special, stats

    from lmi import analyze

    rng = np.random.default_rng(0)
    phi = stats.norm.cdf
    pd.set_option("display.width", 250, "display.max_columns", None, "display.float_format", "{:.4g}".format)
    out, curves, fits = [], [], []
    for ptype in analyze.TYPES:
        xs, ys = analyze.LEVELS[ptype][0], analyze.LEVELS[ptype][2]  # the single-format levels of the sweeps
        runs = _icl_runs(root, ptype)
        main = runs[(runs.pairs == 9) & (runs.sx > 0)]
        cells = [(x, y) for x in xs for y in ys]
        ix, iy = np.array([xs.index(x) for x, _ in cells]), np.array([ys.index(y) for _, y in cells])
        yes = analyze._match(root, "yesno", ptype)
        counts = {"dx": analyze._counts(yes, analyze.X0, xs), "dy": analyze._counts(yes, analyze.Y0, ys)}
        for (wording, m), g in main.groupby(["wording", "m"]):
            g = g.set_index(["sx", "sy"]).reindex(cells)
            if g["T"].isna().any():
                raise ValueError(f"{ptype} {wording} m={m}: missing cells {list(g.index[g['T'].isna()])}")
            counts[(wording, m)] = (g["T"].to_numpy(int), g.n.to_numpy(int))
        if set(counts) != {"dx", "dy", ("nonsense", 1), ("nonsense", -1), ("relative", 1), ("relative", -1)}:
            raise ValueError(f"{ptype}: missing arms, got {sorted(str(k) for k in counts)}")

        def delta(c):
            return analyze._z(*c["dx"])[ix] - analyze._z(*c["dy"])[iy]

        j0 = int(np.argmin(np.abs(delta(counts))))  # the best-matched cell, fixed at the data

        def design(c, wording, keep, quad=False, extra=False):
            dl, lev = delta(c)[keep], ((ix + iy) / 2.0 - 1)[keep]  # lev: the cell's mean level, 0 = the middle one
            k = np.r_[c[(wording, 1)][0][keep], c[(wording, -1)][0][keep]]
            n = np.r_[c[(wording, 1)][1][keep], c[(wording, -1)][1][keep]]
            mm, dd = np.r_[np.ones(len(dl)), -np.ones(len(dl))], np.r_[dl, dl]
            cols = [np.ones(len(mm)), mm, np.abs(dd), mm * dd] + ([dd**2] if quad else []) + ([dd, np.r_[lev, lev]] if extra else [])
            return np.column_stack(cols), k, n

        def fit(c, wording, keep, quad=False, extra=False):
            return analyze._probit(*design(c, wording, keep, quad, extra))

        diag = ix == iy

        def stat(c, keep=slice(None)):
            (a0, b0, g0, d0), (a1, b1, g1, d1) = fit(c, "nonsense", keep), fit(c, "relative", keep)
            q0, q1 = fit(c, "nonsense", keep, quad=True), fit(c, "relative", keep, quad=True)
            (t0p, n0p), (t0m, n0m) = [(v[0][j0], v[1][j0]) for v in (c[("nonsense", 1)], c[("nonsense", -1)])]
            (t1p, n1p), (t1m, n1m) = [(v[0][j0], v[1][j0]) for v in (c[("relative", 1)], c[("relative", -1)])]
            e0, e1 = fit(c, "nonsense", keep, extra=True), fit(c, "relative", keep, extra=True)
            pooled = {key: c[key][0][diag].sum() / c[key][1][diag].sum() for key in [(w, s) for w in ("nonsense", "relative") for s in (1, -1)]}
            return np.array([
                100 * (phi(a0) - 0.5), 100 * (phi(a1 + b1) - phi(a1 - b1)), g0, g1,
                100 * (phi(a0 + b0) - phi(a0 - b0)), 100 * (phi(a1) - 0.5), d0, d1,
                100 * (phi(q0[0]) - 0.5), 100 * (phi(q1[0] + q1[1]) - phi(q1[0] - q1[1])),
                100 * ((t0p + t0m) / (n0p + n0m) - 0.5), 100 * (t1p / n1p - t1m / n1m),
                100 * (phi(e0[0]) - 0.5), 100 * (phi(e1[0] + e1[1]) - phi(e1[0] - e1[1])),
                100 * ((pooled[("nonsense", 1)] + pooled[("nonsense", -1)]) / 2 - 0.5), 100 * (pooled[("relative", 1)] - pooled[("relative", -1)]),
            ])

        point, draws = analyze._boot(stat, counts, rng)
        dl = delta(counts)
        drops = np.array([stat(counts, np.arange(9) != i)[:2] for i in range(9)])  # robustness: leave one cell out
        rows = {}
        for j, name in enumerate(ESTIMATES):
            t = analyze._test(point[j], draws[:, j])
            if name in SLOPES:
                t |= {"verdict": "", "p_one_sided": float(stats.norm.sf(point[j] / t["se"]))}
            if j < 2:
                t = analyze._straddle(t, dl) | {"drop1_min": drops[:, j].min(), "drop1_max": drops[:, j].max()}
            rows[name] = {"type": ptype, "estimate": name, **t}
        out += list(rows.values())
        for wording in ("nonsense", "relative"):  # goodness of fit: residual deviance / df (1 = binomial noise only)
            for label, kw in (("pre-registered", {}), ("corrected (post hoc)", {"extra": True})):
                X, k, n = design(counts, wording, slice(None), **kw)
                pr = np.clip(stats.norm.cdf(X @ fit(counts, wording, slice(None), **kw)), 1e-12, 1 - 1e-12)
                dev = 2 * (special.xlogy(k, k / (n * pr)) + special.xlogy(n - k, (n - k) / (n * (1 - pr)))).sum()
                fits.append({"type": ptype, "wording": wording, "model": label, "deviance": dev, "df": len(k) - X.shape[1],
                             "dispersion": dev / (len(k) - X.shape[1])})
        print(f"\n== {ptype}: Delta (z detection X - z detection Y) per cell; smallest |Delta| at {cells[j0]}")
        print(pd.DataFrame({"sx": [x for x, _ in cells], "sy": [y for _, y in cells], "delta": dl}).pivot(index="sx", columns="sy", values="delta").to_string())
        diag = runs[runs.sx.map({v: i for i, v in enumerate(xs)}) == runs.sy.map({v: i for i, v in enumerate(ys)})]
        cur = diag.groupby(["wording", "m", "pairs"]).agg(T=("T", "sum"), n=("n", "sum")).reset_index()
        curves.append(cur.assign(type=ptype, T_pct=100 * cur["T"] / cur.n))
        base = runs[(runs.sx == 0) & (runs.pairs == 9)].assign(T_pct=lambda x: 100 * x["T"] / x.n)
        print(f"{ptype}: [0,0] (no perturbation), T % per wording and arm")
        print(base[["wording", "m", "T_pct", "other"]].to_string(index=False))
    res = pd.DataFrame(out)
    res["p_holm"], res["decision"] = np.nan, ""
    for name, gate, checks in [(ESTIMATES[0], ESTIMATES[2], ESTIMATES[8:11:2]), (ESTIMATES[1], ESTIMATES[3], ESTIMATES[9:12:2])]:
        idx = res.index[res.estimate == name]
        res.loc[idx, "p_holm"] = analyze._holm(list(res.loc[idx, "p"]))
        for i in idx:
            r, sub = res.loc[i], res[res.type == res.loc[i, "type"]].set_index("estimate")
            v = r.verdict if r.verdict.startswith("inconclusive (Delta") else analyze._verdict(r.est, r.se, r.p_holm)
            robust = all(sub.loc[c, "p"] < 0.05 and np.sign(sub.loc[c, "est"]) == np.sign(r.est) for c in checks)
            if sub.loc[gate, "p_one_sided"] >= 0.05:
                v = "uninformative (positive control failed)"
            elif v.startswith("CLAIM") and not robust:
                v = "inconclusive (not robust to the |Delta| form or the local check)"
            res.loc[i, ["verdict", "decision"]] = [v, v]
    post = res.estimate.str.contains("post hoc")
    res.loc[post, "decision"] = "(post hoc, not a decision)"
    print("\n== few-shot (k = 9): estimates in accuracy points (g, d: probit slopes); decision = the pre-registered verdict")
    print(res.to_string(index=False))
    print("\n== learning curve (descriptive): T % on the matched diagonal by k (m = +1 correct / BRALTO for X, -1 swapped)")
    print(pd.concat(curves).pivot_table(index=["type", "wording", "m"], columns="pairs", values="T_pct").to_string())
    print("\n== goodness of fit of the probit over 9 cells x 2 arms (dispersion > ~2: the model, not noise, limits the SEs)")
    print(pd.DataFrame(fits).to_string(index=False))
    res.to_csv(pathlib.Path(root) / "icl_analysis.csv", index=False)


if __name__ == "__main__":
    import sys

    report(pathlib.Path(sys.argv[1]))
