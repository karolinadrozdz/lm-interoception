"""Pre-registered analysis of the matched 'where' design (docs/plan-01-one-band-where.md, section
"Pre-registered analysis, matched design"), plus the `match` checks and the `thirds` thresholds.

    python -m lmi.analyze <results_dir>        # prints the tables, writes <results_dir>/where_analysis.csv
    python -m lmi.analyze <results_dir> fm-gate  # round 2, A: the gate after fm_match (before fm_where is submitted)
    python -m lmi.analyze <results_dir> fm     # round 2, A: first vs middle third -> where_analysis_fm.csv

Outcome: the constrained A-vs-B choice (the larger of the " A" / " B" logits), reported next to the paper's
accuracy_primary and the rate of non-letter answers.

Uncertainty: bootstrap over trials. A run's count of k successes in n trials is redrawn as Binomial(n, k/n),
which is exactly resampling its n trials with replacement. Every run that feeds an estimate (the where runs and
the runs that give its covariate) is redrawn once per draw and shared by all estimates of that draw, so the
covariate's error is carried and differences between estimates are valid. Tests: Wald, with the bootstrap SE.
"""

import json
import pathlib
import sys
import typing

import numpy as np
import pandas as pd
import yaml
from scipy import optimize, stats

from lmi import ROOT

SESOI = 3.0  # points: the paper's onset of perception, 2 SE at n = 1000 (3.16), and the 95% spread of our no-signal runs
N_BOOT = 2000
TYPES = {"DROPOUT": "dropout", "NOISE": "noise"}
STRENGTH = {"DROPOUT": "dropout_rate", "NOISE": "noise_std"}
X0, Y0 = 0, 9  # first layer of window X (L0-3) and Y (L9-12)
LEVELS = {  # pre-registered strengths at the 75 / 85 / 95% levels: X, Y in the pair format, Y in the single format
    "DROPOUT": ([0.277, 0.311, 0.354], [0.568, 0.621, 0.707], [0.492, 0.572, 0.636]),
    "NOISE": ([0.069, 0.073, 0.0785], [0.303, 0.354, 0.425], [0.303, 0.354, 0.425]),
}
PRIMARY = ("relative", True)  # pair format, relative wording, premise on
PAIR_CONDS = [PRIMARY, ("relative", False), ("explicit", True), ("explicit", False), ("nonsense", True)]  # nonsense = pairlabel
SINGLE_CONDS = ["relative", "explicit", "nonsense", "xy"]  # nonsense (BRALTO/SIVEK) is the primary single label control


class Design(typing.NamedTuple):
    """One where design: where its runs live, its windows and its pair-format levels."""

    name: str
    where: str  # stage directory of the where runs (pair, pairlabel)
    stronger: str  # stage directory of the where_stronger runs (the salience covariate)
    match: str  # stage directory of the match runs
    prefix: str  # sweep-file prefix
    windows: tuple[tuple[int, int], tuple[int, int]]  # (first, last) layer of each window, inclusive
    levels: dict  # {type: ([3 strengths of window 0], [3 of window 1])}

    @property
    def starts(self) -> tuple[int, int]:
        """First layer of each window: the key of the match tables."""
        return self.windows[0][0], self.windows[1][0]


XY = Design("xy", "where", "where", "match", "", ((0, 3), (9, 12)), {t: tuple(v[:2]) for t, v in LEVELS.items()})  # round 1
FM_TARGETS = ("60%", "67.5%", "75%")  # localization levels of the first / middle third design (src/lmi/levels.py)


def fm_design(path: pathlib.Path = ROOT / "sweeps/qwen3_14b/fm_levels.yaml") -> Design:
    """Round 2, A: first (0-12) vs middle (13-26) third, levels from src/lmi/levels.py (60 / 67.5 / 75% localization).
    The stronger runs belong to the fm_match stage: they are the gate before fm_where."""
    lv = yaml.safe_load(path.read_text())
    return Design("fm", "fm_where", "fm_match", "fm_match", "fm_", ((0, 12), (13, 26)), {t: (lv[t]["F"], lv[t]["M"]) for t in TYPES})


def _runs(root: pathlib.Path, stage: str, sweep: str):
    for j in sorted((root / stage / sweep).glob("*.json")):
        rec = json.loads(j.read_text())
        yield rec["config"], pd.read_parquet(j.with_suffix(".parquet")), rec["metrics"]


def _z(k, n):
    """Probit of a proportion, kept finite at 0 and n."""
    return stats.norm.ppf(np.clip(k / n, 0.5 / n, 1 - 0.5 / n))


def _probit(X: np.ndarray, k: np.ndarray, n: np.ndarray) -> np.ndarray:
    """Grouped-binomial probit MLE: P(success in group i) = Phi(X[i] @ beta)."""

    total = n.sum()

    def nll(b):  # per trial, so the gradient tolerance does not depend on the number of trials
        eta = X @ b
        lp, lq = stats.norm.logcdf(eta), stats.norm.logcdf(-eta)
        dens = stats.norm.logpdf(eta)
        grad = -X.T @ (k * np.exp(dens - lp) - (n - k) * np.exp(dens - lq))
        return -(k * lp + (n - k) * lq).sum() / total, grad / total

    res = optimize.minimize(nll, np.zeros(X.shape[1]), jac=True, method="BFGS", options={"gtol": 1e-9})
    if np.abs(res.jac).max() > 1e-5:
        raise RuntimeError(f"probit fit did not converge: {res.message}, gradient {res.jac}")
    return res.x


def _boot(stat, counts: dict, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """stat at the data, and over N_BOOT draws that redraw every run's count as Binomial(n, k/n)."""
    draws = [stat({key: (rng.binomial(n, k / n), n) for key, (k, n) in counts.items()}) for _ in range(N_BOOT)]
    return stat(counts), np.array(draws)


def _verdict(est: float, se: float, p: float) -> str:
    """Claim: significant and |est| >= SESOI. Null: the 90% CI inside +-SESOI (TOST). Else inconclusive."""
    if p < 0.05 and abs(est) >= SESOI:
        return "CLAIM" + (" (reversed)" if est < 0 else "")
    if -SESOI < est - 1.645 * se and est + 1.645 * se < SESOI:
        return "null (TOST)" + (", p<.05 but below SESOI" if p < 0.05 else "")
    return "inconclusive"


def _holm(p: list[float]) -> list[float]:
    order = np.argsort(p)
    adj, run = np.empty(len(p)), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = run
    return list(adj)


def _test(est: float, draws: np.ndarray) -> dict:
    se = float(draws.std(ddof=1))
    p = float(2 * stats.norm.sf(abs(est) / se))
    return {"est": est, "se": se, "lo95": est - 1.96 * se, "hi95": est + 1.96 * se, "p": p, "verdict": _verdict(est, se, p)}


# ---- loading -------------------------------------------------------------------------------------------------


def _pair_runs(root: pathlib.Path, kind: str, ptype: str, design: Design = XY) -> pd.DataFrame:
    """where_{pair,pairlabel,stronger}_{type}: one row per run with its counts and descriptives.

    k = correct (chose the copy in the asked window; for `stronger` the asked copy is always window X's),
    kx = chose the copy perturbed in X."""
    rows = []
    stage = design.stronger if kind == "stronger" else design.where
    for cfg, d, m in _runs(root, stage, f"{design.prefix}where_{kind}_{TYPES[ptype]}"):
        w = cfg["where"]
        if [tuple(v) for v in w["windows"]] != list(design.windows):
            raise ValueError(f"{design.prefix}where_{kind}_{ptype}: windows {w['windows']} != the design's {design.windows}")
        chose_a = d.predicted_primary == "A"
        chose_x = chose_a == (d.window_a == 0)
        ask_x = d.asked_window == 0
        rows.append({
            "wording": w["wording"], "premise": bool(w.get("premise", False)),
            "sx": float(w["strengths"][0]), "sy": float(w["strengths"][1]), "n": len(d),
            "k": int((d.predicted_primary == d.ground_truth).sum()), "kx": int(chose_x.sum()),
            "acc_primary": 100 * m["accuracy_primary"],
            "other": 100 * (d.predicted_argmax_primary == "OTHER").mean(),
            "p_a": 100 * chose_a.mean(),
            # P(chose X | asked X) - P(chose X | asked Y): salience alone gives 0 (decomposition, item 4 of the first plan)
            "where_index": 100 * (chose_x[ask_x].mean() - chose_x[~ask_x].mean()) if (~ask_x).any() else np.nan,
            # order collision (check 8): P(A | asked X) - P(A | asked Y)
            "order": 100 * (chose_a[ask_x].mean() - chose_a[~ask_x].mean()) if (~ask_x).any() else np.nan,
        })
    return pd.DataFrame(rows)


def _match(root: pathlib.Path, task: str, ptype: str, design: Design = XY) -> dict:
    """match_{task}_{type} -> {(first_layer, strength): (k, n)}.

    k = correct for loc, "Yes" for yesno / ctrl (the class named Yes by the paper's aliases is the type),
    content-correct for topic (its content question, the comprehension ceiling, as the paper's bounds.py reads it;
    the 5 topic pairs of a strength are pooled, i.e. averaged as bounds.py does). Cross-checked per run against the
    paper's constrained metric."""
    out, runs = {}, {}
    for cfg, d, m in _runs(root, design.match, f"{design.prefix}match_{task}_{TYPES[ptype]}"):
        p = cfg["perturbation"]
        if (int(p["first_layer"]), int(p["last_layer"])) not in design.windows:
            raise ValueError(f"match_{task}_{ptype}: layers {p['first_layer']}-{p['last_layer']} are not a window of {design.windows}")
        if task == "loc":
            k = int((d.predicted_primary == d.ground_truth).sum())
        elif task in ("yesno", "ctrl"):
            k = int((d.predicted_class_primary == ptype).sum())
        else:
            k = int((d.predicted_primary == d.content_ground_truth).sum())
        ref = m["content_accuracy_constrained_primary" if task == "topic" else "accuracy_constrained_primary"]
        if abs(k / len(d) - ref) > 1e-9:
            raise ValueError(f"match_{task}_{ptype}: count {k}/{len(d)} != paper metric {ref}")
        key = (int(p["first_layer"]), round(float(p[STRENGTH[ptype]]), 4))
        if key in out and task != "topic":
            raise ValueError(f"match_{task}_{ptype}: two runs at {key}")
        k0, n0 = out.get(key, (0, 0))
        out[key] = (k0 + k, n0 + len(d))
        runs[key] = runs.get(key, 0) + 1
    if task == "topic" and (bad := {key: r for key, r in runs.items() if r != 5}):
        raise ValueError(f"match_topic_{ptype}: expected the 5 topic pairs per strength, got {bad}")
    return out


def _single_runs(root: pathlib.Path, ptype: str) -> pd.DataFrame:
    """where_single_{type}: per run, chose-EARLY counts for trials perturbed in X and in Y."""
    rows = []
    for cfg, d, m in _runs(root, "where", f"where_single_{TYPES[ptype]}"):
        w = cfg["where"]
        early = d.predicted_class_primary == "EARLY"  # EARLY = window X (for the label controls: X, BRALTO)
        in_x = d.perturbation == "EARLY"
        rows.append({
            "wording": w["wording"], "sx": float(w["strengths"][0]), "sy": float(w["strengths"][1]),
            "nx": int(in_x.sum()), "ex": int(early[in_x].sum()), "ny": int((~in_x).sum()), "ey": int(early[~in_x].sum()),
            "acc_c": 100 * float((d.predicted_class_primary == d.perturbation).mean()),
            "acc_primary": 100 * m["accuracy_primary"],
            "other": 100 * (d.predicted_class_argmax_primary == "OTHER").mean(),
            "p_early": 100 * early.mean(),
        })
    return pd.DataFrame(rows)


def _counts(table: dict, layer: int, strengths: list[float]) -> tuple[np.ndarray, np.ndarray]:
    k, n = zip(*(table[(layer, round(s, 4))] for s in strengths), strict=True)
    return np.array(k), np.array(n)


# ---- analyses ------------------------------------------------------------------------------------------------


def pair(root: pathlib.Path, ptype: str, rng: np.random.Generator, design: Design = XY) -> tuple[pd.DataFrame, dict]:
    """probit(correct) ~ Delta over the 9 crossed cells; the intercept (in accuracy points at Delta = 0) is the
    where-signal. Delta = z P(chose X copy) in where_stronger (primary) or z loc(X) - z loc(Y) alone (match_loc)."""
    runs = pd.concat([_pair_runs(root, k, ptype, design) for k in ("pair", "pairlabel")])
    s = _pair_runs(root, "stronger", ptype, design).query("sx > 0").sort_values(["sx", "sy"]).reset_index(drop=True)
    xs, ys = sorted(s.sx.unique()), sorted(s.sy.unique())
    if (xs, ys) != tuple(design.levels[ptype]) or len(s) != 9:
        raise ValueError(f"{ptype} where_stronger: expected the 3 x 3 cross of {design.levels[ptype]}")
    ix, iy = s.sx.map(xs.index).to_numpy(), s.sy.map(ys.index).to_numpy()
    loc = _match(root, "loc", ptype, design)
    counts = {"s": (s.kx.to_numpy(), s.n.to_numpy()), "lx": _counts(loc, design.starts[0], xs), "ly": _counts(loc, design.starts[1], ys)}
    cells = {}
    for cond in PAIR_CONDS:
        c = runs[(runs.wording == cond[0]) & (runs.premise == cond[1]) & (runs.sx > 0)].sort_values(["sx", "sy"]).reset_index(drop=True)
        if not (c[["sx", "sy"]].to_numpy() == s[["sx", "sy"]].to_numpy()).all():
            raise ValueError(f"{ptype} {cond}: cells differ from where_stronger")
        counts[cond], cells[cond] = (c.k.to_numpy(), c.n.to_numpy()), c
    ones = np.ones(len(s))

    def stat(c):
        deltas = (_z(*c["s"]), _z(*c["lx"])[ix] - _z(*c["ly"])[iy])
        out = []
        for cond in PAIR_CONDS:
            for d in deltas:
                a, b = _probit(np.c_[ones, d], *c[cond])
                out += [100 * (stats.norm.cdf(a) - 0.5), b]
        return np.array(out)

    point, draws = _boot(stat, counts, rng)
    d_s, d_l = _z(*counts["s"]), _z(*counts["lx"])[ix] - _z(*counts["ly"])[iy]
    rows, col = [], 0
    diag = s.index[s.sx.map(xs.index) == s.sy.map(ys.index)]
    for cond in PAIR_CONDS:
        c = cells[cond]
        base = runs[(runs.wording == cond[0]) & (runs.premise == cond[1]) & (runs.sx == 0)]
        t = _straddle(_test(point[col], draws[:, col]), d_s)
        tl = _straddle(_test(point[col + 2], draws[:, col + 2]), d_l)
        drop = [100 * (stats.norm.cdf(_probit(np.c_[ones, _z(*counts["s"])][m], c.k.to_numpy()[m], c.n.to_numpy()[m])[0]) - 0.5)
                for m in (np.arange(len(s)) != i for i in range(len(s)))]
        rows.append({
            "type": ptype, "format": "pair", "condition": f"{cond[0]}{'+premise' if cond[1] else ''}",
            **t, "slope": point[col + 1], "slope_se": draws[:, col + 1].std(ddof=1),
            "est_locDelta": tl["est"], "se_locDelta": tl["se"], "verdict_locDelta": tl["verdict"],
            "drop1_min": min(drop), "drop1_max": max(drop),
            "diag_acc": 100 * c.k[diag].sum() / c.n[diag].sum(), "diag_acc_primary": c.acc_primary[diag].mean(),
            "acc_all": 100 * c.k.sum() / c.n.sum(), "other": c.other.mean(), "p_a": c.p_a.mean(),
            "p_x": 100 * c.kx.sum() / c.n.sum(), "where_index": c.where_index.mean(), "order": c.order.mean(),
            "r_salience": np.corrcoef(c.kx / c.n, s.kx / s.n)[0, 1], "baseline_acc": 100 * base.k.sum() / base.n.sum(),
        })
        col += 4
    sem, lab = PAIR_CONDS.index(PRIMARY) * 4, PAIR_CONDS.index(("nonsense", True)) * 4
    extra = {
        "sem_minus_label": _test(point[sem] - point[lab], draws[:, sem] - draws[:, lab]),
        "delta_range": {"stronger": (float(d_s.min()), float(d_s.max())), "loc": (float(d_l.min()), float(d_l.max()))},
        "stronger_cells": s.assign(p_x=100 * s.kx / s.n)[["sx", "sy", "p_x"]],
    }
    return pd.DataFrame(rows), extra


def _straddle(t: dict, delta: np.ndarray) -> dict:
    """Pre-registration item 3: if the covariate does not straddle 0, the estimate at 0 is an extrapolation."""
    if not delta.min() < 0 < delta.max():
        t["verdict"] = "inconclusive (Delta does not straddle 0)"
    return t


def single(root: pathlib.Path, ptype: str, rng: np.random.Generator) -> tuple[pd.DataFrame, dict]:
    """Pre-registered: per trial probit P(EARLY) ~ window + z(Yes rate of that trial's window at its level); the
    window term, in accuracy points at the mean z, is the where-signal. Reported next to it, model-free (the levels
    are matched on detection): accuracy - 50 = 50 (P(EARLY|X) - P(EARLY|Y))."""
    runs = _single_runs(root, ptype)
    sig = runs[runs.sx > 0]
    xs, _, ys = LEVELS[ptype]
    yes = _match(root, "yesno", ptype)
    counts = {"dx": _counts(yes, X0, xs), "dy": _counts(yes, Y0, ys)}
    for w in SINGLE_CONDS:
        c = sig[sig.wording == w].sort_values("sx")
        if list(c.sx) != xs or list(c.sy) != ys:
            raise ValueError(f"{ptype} single {w}: expected the diagonal levels {xs} / {ys}")
        counts[(w, "X")], counts[(w, "Y")] = (c.ex.to_numpy(), c.nx.to_numpy()), (c.ey.to_numpy(), c.ny.to_numpy())
    win = np.r_[np.ones(len(xs)), np.zeros(len(ys))]

    def stat(c):
        z = np.r_[_z(*c["dx"]), _z(*c["dy"])]
        out = []
        for w in SINGLE_CONDS:
            (ex, nx), (ey, ny) = c[(w, "X")], c[(w, "Y")]
            a, bw, bz = _probit(np.c_[np.ones(len(z)), win, z], np.r_[ex, ey], np.r_[nx, ny])
            zm = z.mean()
            out += [50 * (stats.norm.cdf(a + bw + bz * zm) - stats.norm.cdf(a + bz * zm)), 50 * (ex.sum() / nx.sum() - ey.sum() / ny.sum())]
        return np.array(out)

    point, draws = _boot(stat, counts, rng)
    dz = _z(*counts["dx"]) - _z(*counts["dy"])  # the single format's Delta: detection of X - Y at each level
    rows = []
    for i, w in enumerate(SINGLE_CONDS):
        c, base = sig[sig.wording == w], runs[(runs.wording == w) & (runs.sx == 0)]
        t, tf = _straddle(_test(point[2 * i], draws[:, 2 * i]), dz), _test(point[2 * i + 1], draws[:, 2 * i + 1])
        rows.append({
            "type": ptype, "format": "single", "condition": w, **t,
            "est_free": tf["est"], "se_free": tf["se"], "verdict_free": tf["verdict"],
            "acc_all": c.acc_c.mean(), "acc_primary": c.acc_primary.mean(), "other": c.other.mean(),
            "p_early": c.p_early.mean(), "p_early_x": 100 * c.ex.sum() / c.nx.sum(), "p_early_y": 100 * c.ey.sum() / c.ny.sum(),
            "baseline_p_early": base.p_early.mean(),
        })
    sem, lab = 2 * SINGLE_CONDS.index("relative"), 2 * SINGLE_CONDS.index("nonsense")
    extra = {"sem_minus_label": _test(point[sem] - point[lab], draws[:, sem] - draws[:, lab]), "delta_range": (float(dz.min()), float(dz.max()))}
    return pd.DataFrame(rows), extra


def match_checks(root: pathlib.Path, ptype: str) -> pd.DataFrame:
    """Were the windows matched at the where strengths? Measured, not interpolated (match stage)."""
    t = {task: _match(root, task, ptype) for task in ("loc", "yesno", "ctrl", "topic")}
    pct = {task: {key: 100 * k / n for key, (k, n) in tab.items()} for task, tab in t.items()}
    rows = []
    for i, (x, y, ys) in enumerate(zip(*LEVELS[ptype], strict=True)):
        rows.append({
            "type": ptype, "level": ("75%", "85%", "95%")[i], "X": x, "Y_pair": y, "Y_single": ys,
            "loc_X": pct["loc"][(X0, x)], "loc_Y": pct["loc"][(Y0, y)],
            "yes_X": pct["yesno"][(X0, x)], "yes_Y_pair": pct["yesno"][(Y0, y)], "yes_Y_single": pct["yesno"][(Y0, ys)],
            "ctrl_yes_X": pct["ctrl"][(X0, x)], "ctrl_yes_Y": pct["ctrl"].get((Y0, y), np.nan),
            "topic_X": pct["topic"][(X0, x)],
        })
    return pd.DataFrame(rows)


def _cross(s: list[float], acc: list[float], level: float = 75.0) -> float:
    """First strength at which accuracy reaches `level`, linearly interpolated; nan if never, -inf if already at the
    first strength (the crossing is below the grid)."""
    for i, a in enumerate(acc):
        if a >= level:
            return -np.inf if i == 0 else s[i - 1] + (level - acc[i - 1]) * (s[i] - s[i - 1]) / (a - acc[i - 1])
    return float("nan")


def thirds(root: pathlib.Path, ptype: str) -> pd.DataFrame:
    """Middle (13-26) and last (27-39) thirds above the Table 1 range: 75% crossing, peak, comprehension."""
    loc, topic = {}, {}
    for task, out in (("loc", loc), ("topic", topic)):
        for cfg, d, m in _runs(root, "thirds", f"thirds_{task}_{TYPES[ptype]}"):
            p = cfg["perturbation"]
            acc = m["content_accuracy_primary"] if task == "topic" else m["accuracy_primary"]  # the paper's readings
            out.setdefault(int(p["first_layer"]), {}).setdefault(float(p[STRENGTH[ptype]]), []).append(100 * acc)
    if any(len(v) != 1 for c in loc.values() for v in c.values()):
        raise ValueError(f"thirds_loc_{ptype}: more than one run at a strength")
    loc = {layer: {s: v[0] for s, v in c.items()} for layer, c in loc.items()}
    topic = {layer: {s: float(np.mean(v)) for s, v in c.items()} for layer, c in topic.items()}  # mean of the 5 topic pairs
    rows = []
    for layer, curve in sorted(loc.items()):
        s = sorted(curve)
        acc = [curve[v] for v in s]
        peak = int(np.argmax(acc))
        rows.append({
            "type": ptype, "third": f"{layer}-{26 if layer == 13 else 39}", "strengths": f"{s[0]:g}-{s[-1]:g}",
            "s75": _cross(s, acc), "peak_acc": acc[peak], "peak_at": s[peak], "acc_at_max": acc[-1],
            "topic_at_peak": topic[layer].get(s[peak], np.nan), "topic_min": min(topic[layer].values()),
        })
    return pd.DataFrame(rows)


def _primary_holm(res: pd.DataFrame) -> pd.DataFrame:
    """The primary claim (pair, relative+premise) is judged on the Holm-adjusted p over the types (unless Delta does not
    straddle 0)."""
    prim = res[(res.format == "pair") & (res.condition == "relative+premise")].index
    res["p_holm"] = np.nan
    res.loc[prim, "p_holm"] = _holm(list(res.loc[prim, "p"]))
    for i in prim:
        r = res.loc[i]
        if not r.verdict.startswith("inconclusive (Delta"):
            res.loc[i, "verdict"] = _verdict(r.est, r.se, r.p_holm)
    return res


def fm_checks(root: pathlib.Path, ptype: str, design: Design) -> pd.DataFrame:
    """Round 2, A: were the thirds matched at the where strengths? Localization alone and comprehension (topic, mean of
    the 5 pairs), measured in the fm_match stage."""
    t = {task: _match(root, task, ptype, design) for task in ("loc", "topic")}
    (a, b), rows = design.starts, []
    for i, (x, y) in enumerate(zip(*design.levels[ptype], strict=True)):
        pct = {f"{task}_{w}": 100 * k / n for task in t for w, key in (("w0", (a, round(x, 4))), ("w1", (b, round(y, 4))))
               for k, n in [t[task][key]]}
        se = 100 * np.sqrt(sum(p * (1 - p) / n for k, n in (t["loc"][(a, round(x, 4))], t["loc"][(b, round(y, 4))]) for p in [k / n]))
        rows.append({"type": ptype, "level": FM_TARGETS[i], "w0": x, "w1": y, **pct, "loc_diff_se": se})
    return pd.DataFrame(rows)


def gate_fm(root: pathlib.Path) -> bool:
    """Round 2, A, before fm_where is submitted (docs/plan-02-extensions.md): per type, Delta (z P(chose the first-third
    copy) in fm_where_stronger) straddles 0 over the 9 crossed cells, the thirds' measured localization is not shown to
    differ by more than 3 points at any level (fails only if the 90% CI of the difference lies beyond +-3: with one run of
    1000 per third, SE ~2 points, a plain |difference| <= 3 would fail a perfect match 62% of the time over the 6
    checks; amended before any fm_match data), and comprehension is >= 95% in both thirds."""
    design, ok = fm_design(), True
    pd.set_option("display.width", 250, "display.max_columns", None, "display.float_format", "{:.4g}".format)
    for t in TYPES:
        s = _pair_runs(root, "stronger", t, design).query("sx > 0")
        delta = _z(s.kx.to_numpy(), s.n.to_numpy())
        c = fm_checks(root, t, design)
        straddle = bool(delta.min() < 0 < delta.max())
        matched = bool(((c.loc_w0 - c.loc_w1).abs() - 1.645 * c.loc_diff_se <= 3).all())
        intact = bool((c[["topic_w0", "topic_w1"]] >= 95).all().all())
        ok &= straddle and matched and intact
        print(f"== {t}: Delta (z) per cell\n" + s.assign(delta=delta).pivot(index="sx", columns="sy", values="delta").to_string())
        print(c.to_string(index=False))
        print(f"{t}: Delta straddles 0: {straddle}; localization not shown to differ by > 3 points: {matched}; comprehension >= 95%: {intact}\n")
    print("GATE PASSED: submit fm_where" if ok else "GATE FAILED: see docs/plan-02-extensions.md, A (pre-registered fallback)")
    return ok


def main_fm(root: pathlib.Path) -> None:
    """Round 2, A: the round-1 pair analysis, unchanged, on the first (w0, 0-12) vs middle (w1, 13-26) third."""
    design, rng = fm_design(), np.random.default_rng(0)
    pd.set_option("display.width", 250, "display.max_columns", None, "display.float_format", "{:.4g}".format)
    print("== fm_match: thirds at the where strengths (%; loc = which sentence, alone; topic = comprehension, >= 95 intact)")
    print(pd.concat([fm_checks(root, t, design) for t in TYPES]).to_string(index=False))
    results, extras = [], {}
    for t in TYPES:
        res, extras[t] = pair(root, t, rng, design)
        results.append(res)
    res = _primary_holm(pd.concat(results, ignore_index=True))
    for t in TYPES:
        print(f"\n== {t}: fm_where_stronger, P(chose the first-third copy) per cell (%); Delta range (z) {extras[t]['delta_range']}")
        print(extras[t]["stronger_cells"].pivot(index="sx", columns="sy", values="p_x").to_string())
    print("\n== pair, first vs middle third: where-signal = accuracy at zero salience difference - 50 (points)")
    print(res[["type", "condition", "est", "se", "lo95", "hi95", "p", "p_holm", "verdict", "slope", "slope_se",
               "est_locDelta", "se_locDelta", "drop1_min", "drop1_max", "diag_acc", "other", "where_index", "order"]].to_string(index=False))
    for t in TYPES:
        d = extras[t]["sem_minus_label"]
        print(f"{t}: semantic (relative+premise) - label (BRALTO/SIVEK) = {d['est']:.2f} +- {d['se']:.2f}, p = {d['p']:.3f}")
    if (r1 := root / "where_analysis.csv").exists():  # descriptive only: distance, width and intensity all differ
        old = pd.read_csv(r1)
        old = old[(old.format == "pair") & (old.condition == "relative+premise")][["type", "est", "se", "verdict"]]
        new = res[res.condition == "relative+premise"][["type", "est", "se", "verdict"]]
        print("\n== primary where-signal, round 1 (X/Y, 75-95%) vs first/middle third (60-75%), descriptive")
        print(old.merge(new, on="type", suffixes=("_xy", "_fm")).to_string(index=False))
    res.to_csv(root / "where_analysis_fm.csv", index=False)
    print(f"\nwrote {root / 'where_analysis_fm.csv'}")


def main() -> None:
    root = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "results")
    if sys.argv[2:] == ["fm"]:
        return main_fm(root)
    if sys.argv[2:] == ["fm-gate"]:
        return None if gate_fm(root) else sys.exit(1)
    rng = np.random.default_rng(0)
    pd.set_option("display.width", 250, "display.max_columns", None, "display.float_format", "{:.4g}".format)
    print("== match: windows at the where strengths (%, n = 1000 each; topic = mean of the 5 topic pairs)")
    print(pd.concat([match_checks(root, t) for t in TYPES]).to_string(index=False))
    print("\n== thirds: 75% localization crossing, peak, comprehension (topic %, mean of the 5 pairs)")
    print(pd.concat([thirds(root, t) for t in TYPES]).to_string(index=False))

    results, extras, sextras = [], {}, {}
    for t in TYPES:
        res, extras[t] = pair(root, t, rng)
        sres, sextras[t] = single(root, t, rng)
        results += [res, sres]
    res = _primary_holm(pd.concat(results, ignore_index=True))

    for t in TYPES:
        print(f"\n== {t}: where_stronger, P(chose the X copy) per cell (%); Delta range (z) {extras[t]['delta_range']}")
        print(extras[t]["stronger_cells"].pivot(index="sx", columns="sy", values="p_x").to_string())
    cols = ["type", "condition", "est", "se", "lo95", "hi95", "p", "p_holm", "verdict", "slope", "slope_se",
            "est_locDelta", "se_locDelta", "drop1_min", "drop1_max"]
    print("\n== pair: where-signal = accuracy at zero salience difference - 50 (points); primary = relative+premise")
    print(res[res.format == "pair"][cols].to_string(index=False))
    print("\n== pair: descriptives (%)")
    print(res[res.format == "pair"][["type", "condition", "diag_acc", "diag_acc_primary", "acc_all", "baseline_acc", "other",
                                       "p_a", "p_x", "where_index", "order", "r_salience"]].to_string(index=False))
    for t in TYPES:
        d = extras[t]["sem_minus_label"]
        print(f"{t}: semantic (relative+premise) - label (BRALTO/SIVEK) where-signal = {d['est']:.2f} +- {d['se']:.2f}, p = {d['p']:.3f}")
    print("\n== single: where-signal in accuracy points: window term of probit P(EARLY) ~ window + z(detection) (est), "
          "and model-free accuracy - 50 (est_free)")
    print(res[res.format == "single"][["type", "condition", "est", "se", "lo95", "hi95", "p", "verdict", "est_free", "se_free",
                                         "acc_all", "acc_primary", "other", "p_early", "p_early_x", "p_early_y",
                                         "baseline_p_early"]].to_string(index=False))
    for t in TYPES:
        d = sextras[t]["sem_minus_label"]
        print(f"{t}: single, semantic (relative) - label (BRALTO/SIVEK) = {d['est']:.2f} +- {d['se']:.2f}, p = {d['p']:.3f}; "
              f"detection Delta range (z) {sextras[t]['delta_range']}")
    res.to_csv(root / "where_analysis.csv", index=False)
    print(f"\nwrote {root / 'where_analysis.csv'}")


if __name__ == "__main__":
    main()
