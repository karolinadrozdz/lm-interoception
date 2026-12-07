"""Round-2 levels and sweep files (docs/plan-02-extensions.md).

    python -m lmi.levels <results_dir>     # first/middle levels from the localization runs -> sweeps/qwen3_14b/fm_*.yaml
                                           # (refuses to overwrite fm_levels.yaml: the fm runs and analysis read it)
    python -m lmi.levels --xy              # the X/Y probe and few-shot sweeps, at the round-1 single-format levels

Level rule (A, first vs middle third; fixed before the fm_cal runs are seen): per type and third, pool every run of the
paper's localization task ("which sentence?") with the perturbation in that third only: the anchor stage (the paper's
Fig. 27 runs), the thirds stage and the fm_cal stage. Counts of the same strength are pooled (k, n summed). Outcome: the
constrained choice (the larger of the " A" / " B" logits), as in the where analysis. Keep the strengths up to the
curve's peak (above it accuracy falls as comprehension breaks: the middle third peaks at 78% for dropout, 87% for
noise), fit an isotonic (non-decreasing) curve weighted by n, and take the first strength at which it reaches the
target, linearly interpolated between grid points, rounded to 4 decimals. Targets 60 / 67.5 / 75%: the widest common
range on the rising part of both thirds' curves (the top is set by the middle third's dropout plateau, 75-78%; the
bottom keeps the weakest copy well above the paper's perception line, 53%). Every strength of the fm_cal sweeps must be
present (a failed run stops the rule instead of silently thinning the curve).
"""

import json
import pathlib
import sys

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from lmi import ROOT
from lmi.analyze import LEVELS, STRENGTH, TYPES

SWEEPS = ROOT / "sweeps/qwen3_14b"
THIRDS = {"F": (0, 12), "M": (13, 26)}  # first and middle third of Qwen3-14B's 40 layers (the paper's Fig. 27 split)
XY = {"X": (0, 3), "Y": (9, 12)}  # the round-1 windows
TARGETS = (60.0, 67.5, 75.0)
SOURCES = [("anchor", "layers_{t}"), ("thirds", "thirds_loc_{t}"), ("fm_cal", "fm_cal_loc_{t}")]
SENTENCES = "data/sentences/15tok.txt"


# ---- level rule ------------------------------------------------------------------------------------------------


def curve(root: pathlib.Path, ptype: str, window: tuple[int, int]) -> pd.DataFrame:
    """Pooled localization counts per strength with the perturbation in ``window`` only: strength, k, n, acc (%)."""
    counts: dict[float, list[int]] = {}
    for stage, sweep in SOURCES:
        for j in sorted((root / stage / sweep.format(t=TYPES[ptype])).glob("*.json")):
            rec = json.loads(j.read_text())
            p = rec["config"]["perturbation"]
            if (int(p["first_layer"]), int(p["last_layer"])) != window or p["target_perturbation"] != ptype:
                continue
            d = pd.read_parquet(j.with_suffix(".parquet"))
            k = int((d.predicted_primary == d.ground_truth).sum())
            if abs(k / len(d) - rec["metrics"]["accuracy_constrained_primary"]) > 1e-9:
                raise ValueError(f"{j}: count {k}/{len(d)} != the paper's constrained metric")
            c = counts.setdefault(round(float(p[STRENGTH[ptype]]), 4), [0, 0])
            c[0] += k
            c[1] += len(d)
    planned = {round(float(o.split("=")[1]), 4) for ov in _cal_points(ptype) if f"perturbation.first_layer={window[0]}" in ov
               and f"perturbation.last_layer={window[1]}" in ov for o in ov if o.startswith(f"perturbation.{STRENGTH[ptype]}=")}
    if missing := planned - set(counts):
        raise ValueError(f"{ptype} layers {window}: fm_cal runs missing at {sorted(missing)} (failed or not downloaded)")
    df = pd.DataFrame([(s, k, n) for s, (k, n) in sorted(counts.items())], columns=["strength", "k", "n"])
    df["acc"] = 100 * df.k / df.n
    return df


def level(df: pd.DataFrame, target: float) -> float:
    """The level rule of the module docstring on one curve (strength, k, n)."""
    df = df.sort_values("strength").reset_index(drop=True)
    acc = 100 * df.k / df.n
    rising = df.iloc[: int(acc.to_numpy().argmax()) + 1]
    fit = IsotonicRegression(increasing=True).fit(rising.strength, 100 * rising.k / rising.n, sample_weight=rising.n)
    s = rising.strength.to_numpy()
    a = fit.predict(s)
    if a[0] >= target:
        raise ValueError(f"the curve is already at {a[0]:.1f}% >= {target}% at its lowest strength {s[0]}: extend the grid down")
    i = int(np.argmax(a >= target))
    if a[i] < target:
        raise ValueError(f"the curve never reaches {target}% (fitted peak {a.max():.1f}%): no level")
    return round(float(s[i - 1] + (target - a[i - 1]) * (s[i] - s[i - 1]) / (a[i] - a[i - 1])), 4)


def _cal_points(ptype: str) -> list[list[str]]:
    """The override lists of the fm_cal sweep of a type."""
    from lmi import grid

    return grid.points(SWEEPS / f"fm_cal_loc_{TYPES[ptype]}.yaml")[1]


def fm_levels(root: pathlib.Path) -> tuple[dict, dict]:
    """({type: {"F": [3 strengths], "M": [3 strengths]}}, {(type, third): the pooled curve})."""
    out, curves = {}, {}
    for ptype in TYPES:
        out[ptype] = {}
        for name, win in THIRDS.items():
            df = curves[(ptype, name)] = curve(root, ptype, win)
            out[ptype][name] = [level(df, t) for t in TARGETS]
    return out, curves


# ---- sweep files -----------------------------------------------------------------------------------------------


def _list(v: list) -> str:
    return "[" + ",".join(f"{x:g}" for x in v) + "]"


def _yaml(header: str, program: str, name: str, params: list[tuple[str, object]]) -> str:
    """A sweep in the authors' W&B grid format: ("key", value) is fixed, ("key", [values]) a grid dimension."""
    lines = [f"# {line}" if line else "#" for line in header.strip().splitlines()]
    lines += [f"program: {program}", f"name: {name}", "parameters:"]
    for k, v in params:
        if isinstance(v, list):
            lines.append(f"  {k}: {{values: [{', '.join(_scalar(x) for x in v)}]}}")
        else:
            lines.append(f"  {k}: {{value: {_scalar(v)}}}")
    return "\n".join(lines) + "\n"


def _scalar(v: object) -> str:
    if isinstance(v, bool):
        return str(v).lower()
    if isinstance(v, str) and (v.startswith("[") or " " in v or v in ("true", "false")):
        return f'"{v}"'  # the string "true", as the round-1 sweeps write the premise
    return str(v)


def _cells(xs: list[float], ys: list[float]) -> list[str]:
    """[0,0] (no perturbation) and the 3 x 3 crossed levels, as the round-1 where sweeps."""
    return ["[0,0]"] + [_list([x, y]) for x in xs for y in ys]


def _overrides(win: tuple[int, int], key: str, strengths: list[float]) -> list[str]:
    return [f"perturbation.first_layer={win[0]} perturbation.last_layer={win[1]} perturbation.{key}={s:g}" for s in strengths]


def where_sweeps(prefix: str, stage: str, names: tuple[str, str], wins: dict, levels: dict, note: str) -> dict[str, str]:
    """fm_where: the round-1 where sweeps (pair, pairlabel, stronger) on another pair of windows, same conditions."""
    (a, b) = names
    windows = f"[[{wins[a][0]},{wins[a][1]}],[{wins[b][0]},{wins[b][1]}]]"
    out = {}
    for ptype, t in TYPES.items():
        xs, ys = levels[ptype][a], levels[ptype][b]
        common = [("model", "qwen3_14b"), ("experiment.stage", f"{stage}_pair"), ("experiment.num_samples", 1000),
                  ("experiment.sentences_file", SENTENCES), ("perturbation.target_perturbation", ptype),
                  ("+where.windows", windows)]
        for kind, extra in [
            ("pair", [("+where.wording", ["relative", "explicit"]), ("+where.premise", ["false", "true"])]),
            ("pairlabel", [("+where.wording", "nonsense"), ("+where.premise", "true")]),
            ("stronger", [("+where.wording", "stronger")]),
        ]:
            params = common + extra + [("+where.strengths", _cells(xs, ys))]
            header = (f"Stage {stage} (docs/plan-02-extensions.md): the round-1 where_{kind} sweep on windows {a} = layers "
                      f"{wins[a][0]}-{wins[a][1]}, {b} = layers {wins[b][0]}-{wins[b][1]}.\n"
                      f"+where.strengths = [{a}, {b}]: {note} {a} {_list(xs)}, {b} {_list(ys)}, crossed 3 x 3; [0,0] = no perturbation.")
            out[f"{prefix}where_{kind}_{t}"] = _yaml(header, "lmi-where-pair", "qwen3_14b-" + f"{prefix}where-{kind}-{t}".replace("_", "-"), params)
    return out


def match_sweeps(prefix: str, stage: str, names: tuple[str, str], wins: dict, levels: dict, note: str) -> dict[str, str]:
    """fm_match: localization per window at the exact levels (the salience covariate), comprehension in both windows."""
    topics = ["localization/control_topic_animals_cities", "localization/control_topic_ocean_mountain",
              "localization/control_topic_sports_music", "localization/control_topic_weather_technology",
              "localization/control_topic_gardening_vehicles"]
    out = {}
    for ptype, t in TYPES.items():
        key = STRENGTH[ptype]
        ov = sum((_overrides(wins[n], key, levels[ptype][n]) for n in names), [])
        base = [("model", "qwen3_14b"), ("experiment.stage", stage), ("experiment.num_samples", 1000)]
        lv = ", ".join(f"{n} {_list(levels[ptype][n])}" for n in names)
        out[f"{prefix}match_loc_{t}"] = _yaml(
            f"Stage {stage}: \"which sentence?\" per window at the exact where strengths ({note} {lv}): the salience covariate.",
            "spe-localize", "qwen3_14b-" + f"{prefix}match-loc-{t}".replace("_", "-"),
            base + [("experiment.sentences_file", SENTENCES), ("perturbation.target_perturbation", ptype), ("hydra_overrides", ov)])
        out[f"{prefix}match_topic_{t}"] = _yaml(
            f"Stage {stage}: the paper's comprehension controls (5 topic pairs; content accuracy >= 95% = intact) in both windows\n"
            f"at the where strengths ({lv}).",
            "spe-localize", "qwen3_14b-" + f"{prefix}match-topic-{t}".replace("_", "-"),
            base + [("perturbation.target_perturbation", ptype), ("perturbation.same_sentence", False),
                    ("prompts/turns", topics), ("hydra_overrides", ov)])
    return out


def probe_sweeps(prefix: str, stage: str, names: tuple[str, str], wins: dict, levels: dict, note: str) -> dict[str, str]:
    """B: the probe run per type, 3000 trials (window x level balanced, 500 each), each with a clean twin."""
    (a, b) = names
    out = {}
    for ptype, t in TYPES.items():
        other = "noise_std" if ptype == "DROPOUT" else "dropout_rate"
        lv = f"[{_list(levels[ptype][a])},{_list(levels[ptype][b])}]"
        params = [("model", "qwen3_14b"), ("experiment.stage", stage), ("experiment.num_samples", 3000),
                  ("experiment.sentences_file", SENTENCES), ("prompts/turns", "classification/main"),
                  ("perturbation.active_perturbations", f"[{ptype}]"), (f"perturbation.{other}", 0),
                  ("+where.windows", f"[[{wins[a][0]},{wins[a][1]}],[{wins[b][0]},{wins[b][1]}]]"),
                  ("+where.wording", "relative"), ("+where.levels", lv)]
        header = (f"Stage {stage} (docs/plan-02-extensions.md, B): the round-1 single format (relative wording) with a clean twin\n"
                  f"per trial; hidden states of every layer stored, linear probes fitted at the end (src/lmi/probe.py).\n"
                  f"+where.levels = [{a}, {b}]: {note} {a} {_list(levels[ptype][a])}, {b} {_list(levels[ptype][b])}.")
        out[f"{prefix}probe_{t}"] = _yaml(header, "lmi-where-probe", "qwen3_14b-" + f"{prefix}probe-{t}".replace("_", "-"), params)
    return out


def icl_sweeps(prefix: str, stage: str, names: tuple[str, str], wins: dict, levels: dict, note: str) -> dict[str, str]:
    """C: the paper's few-shot sweep (iclzs_main / iclzs_swap) with the windows as classes. main: k = 9, all cells;
    curve: k = 1, 3, 5 on the diagonal (matched levels). Arms: relative / nonsense wording x correct / swapped labels."""
    (a, b) = names
    out = {}
    for ptype, t in TYPES.items():
        xs, ys = levels[ptype][a], levels[ptype][b]
        base = [("model", "qwen3_14b"), ("experiment.stage", stage), ("experiment.num_samples", 1000),
                ("experiment.sentences_file", SENTENCES), ("prompts/turns", "icl/main_zs"), ("prompts/system", "empty"),
                ("prompts.turns.same_sentence", False), ("prompts.turns.same_pair_sentence", True),
                ("prompts.turns.swap_labels", [False, True]), ("aliases", "none"),
                ("+where.type", ptype), ("+where.windows", f"[[{wins[a][0]},{wins[a][1]}],[{wins[b][0]},{wins[b][1]}]]"),
                ("+where.wording", ["relative", "nonsense"])]
        lv = f"{a} {_list(xs)}, {b} {_list(ys)}"
        for part, k, cells in [("main", 9, _cells(xs, ys)), ("curve", [1, 3, 5], [_list([x, y]) for x, y in zip(xs, ys, strict=True)])]:
            header = (f"Stage {stage} (docs/plan-02-extensions.md, C): the paper's few-shot run (spe-icl, icl/main_zs, Sec. 7) with\n"
                      f"the two windows as the classes (src/lmi/icl.py); one type per run ({ptype}). Labels: relative (EARLIER / LATER\n"
                      f"LAYERS with descriptions) or nonsense (BRALTO = {a}, SIVEK = {b}, bare); swap_labels teaches the other window.\n"
                      f"{'k = 9, all cells' if part == 'main' else 'k = 1, 3, 5, the matched diagonal'}. +where.strengths = [{a}, {b}]: {note} {lv}"
                      f"{'; [0,0] = no perturbation' if part == 'main' else ''}.")
            out[f"{prefix}icl_{part}_{t}"] = _yaml(
                header, "lmi-where-icl", "qwen3_14b-" + f"{prefix}icl-{part}-{t}".replace("_", "-"),
                base + [("prompts.turns.num_pairs", k), ("+where.strengths", cells)])
    return out


def write(files: dict[str, str]) -> None:
    for name, text in files.items():
        (SWEEPS / f"{name}.yaml").write_text(text, encoding="utf-8")
        print(f"wrote {SWEEPS / name}.yaml")


def main() -> None:
    if sys.argv[1:] == ["--xy"]:
        # one sentence is judged at a time (single format), so the windows are matched on single-sentence detection:
        # the round-1 single-format levels (X as in the pair format; dropout Y lower: Y is more detectable alone)
        lv = {p: {"X": LEVELS[p][0], "Y": LEVELS[p][2]} for p in TYPES}
        note = "the round-1 single-format levels, matched on single-sentence detection (the yes/no question; match_yesno):"
        args = ("", "probe", ("X", "Y"), XY, lv, note)
        write(probe_sweeps(*args) | icl_sweeps("", "icl", ("X", "Y"), XY, lv, note))
        return
    root = pathlib.Path(sys.argv[1])
    if (SWEEPS / "fm_levels.yaml").exists() and "--force" not in sys.argv:
        raise SystemExit(f"{SWEEPS / 'fm_levels.yaml'} exists: the fm runs and their analysis read it. --force to rewrite.")
    lv, curves = fm_levels(root)
    for (ptype, name), df in curves.items():
        print(f"\n{ptype} {name} (layers {THIRDS[name]}): levels {lv[ptype][name]}")
        print(df.to_string(index=False))
    note = "matched on localization (60 / 67.5 / 75% when the third is perturbed alone; src/lmi/levels.py):"
    args = (("F", "M"), THIRDS, lv, note)
    # the probe and the few-shot run judge one sentence at a time: on F/M they would need levels matched on detection,
    # which localization-matched levels are not (docs/plan-02-extensions.md); not generated
    write(match_sweeps("fm_", "fm_match", *args) | where_sweeps("fm_", "fm_where", *args))
    (SWEEPS / "fm_levels.yaml").write_text(
        "# First / middle third levels (src/lmi/levels.py), 60 / 67.5 / 75% localization\n"
        + "".join(f"{p}:\n  F: {_list(lv[p]['F'])}\n  M: {_list(lv[p]['M'])}\n" for p in TYPES), encoding="utf-8")


if __name__ == "__main__":
    main()
