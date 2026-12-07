"""Figures of round 1 for docs/round1_results.md, read from the runs and from where_analysis.csv (python -m lmi.analyze).

    python -m lmi.figures results/lmi-results docs/figures/round1

Every figure: one column per perturbation type (dropout | noise). Window X (layers 0-3) is blue, window Y (layers 9-12)
orange, everywhere.
"""

import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from lmi.analyze import LEVELS, SESOI, STRENGTH, TYPES, X0, Y0, _match, _runs

INK, INK2, GRID, AXIS, NEUTRAL = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#efefef"
X_COL, Y_COL = "#257de0", "#f47230"
THIRDS = {0: ("first third (L0-12)", "#a3a3a3"), 13: ("middle third (L13-26)", "#5e5e5e"), 27: ("last third (L27-39)", "#191919")}  # light = shallow
PAPER_RANGE = {"DROPOUT": (0.1, 0.46), "NOISE": (0.05, 0.1)}  # Table 1 strengths of the paper
PAIR_LABELS = {  # where_analysis.csv condition -> row label
    "relative+premise": "'earlier / later layers' + premise  (primary)",
    "relative": "'earlier / later layers'",
    "explicit+premise": "'layers 1-4 / 10-13 of 40' + premise",
    "explicit": "'layers 1-4 / 10-13 of 40'",
    "nonsense+premise": "'BRALTO / SIVEK layers' + premise  (label control)",
}
SINGLE_LABELS = {
    "relative": "EARLIER / LATER LAYERS",
    "explicit": "LAYERS 1-4 / 10-13 OF 40",
    "nonsense": "BRALTO / SIVEK  (label control)",
    "xy": "X / Y  (label control)",
}

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "Helvetica", "Arial", "DejaVu Sans"], "font.size": 9,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK, "axes.titlesize": 10, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "lines.linewidth": 2,
    "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight", "figure.facecolor": "white",
})


def _curves(root: pathlib.Path, sources: list[tuple[str, str]], ptype: str) -> dict[int, dict[float, float]]:
    """{first_layer: {strength: localization accuracy %}} over the given (stage, sweep) runs (repeats averaged)."""
    acc: dict[int, dict[float, list[float]]] = {}
    for stage, sweep in sources:
        for cfg, _, m in _runs(root, stage, sweep):
            p = cfg["perturbation"]
            acc.setdefault(int(p["first_layer"]), {}).setdefault(float(p[STRENGTH[ptype]]), []).append(100 * m["accuracy_primary"])
    return {layer: {s: float(np.mean(v)) for s, v in sorted(c.items())} for layer, c in acc.items()}


SITUATIONS = ["Y copy at a\nhigher level", "same level", "X copy at a\nhigher level"]


def _by_situation(root: pathlib.Path, ptype: str) -> tuple[np.ndarray, np.ndarray]:
    """Primary condition: (k, n) of "picks the X copy", [situation, asked window], pooling the crossed cells by which
    copy is at the higher matched level (Y higher: 3 cells, equal: 3, X higher: 3)."""
    xs, ys = LEVELS[ptype][:2]
    k, n = np.zeros((3, 2), int), np.zeros((3, 2), int)
    for cfg, d, _ in _runs(root, "where", f"where_pair_{TYPES[ptype]}"):
        w = cfg["where"]
        if w["wording"] != "relative" or not bool(w.get("premise", False)) or w["strengths"][0] == 0:
            continue
        sit = 1 + int(np.sign(xs.index(float(w["strengths"][0])) - ys.index(float(w["strengths"][1]))))
        chose_x = (d.predicted_primary == "A") == (d.window_a == 0)
        for a in (0, 1):
            m = d.asked_window == a
            k[sit, a] += int(chose_x[m].sum())
            n[sit, a] += int(m.sum())
    if (n == 0).any():
        raise ValueError(f"{ptype}: a situation has no trials")
    return k, n


def fig1(root: pathlib.Path, out: pathlib.Path) -> None:
    fig = plt.figure(figsize=(9, 5.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[0.5, 1], hspace=0.3, wspace=0.25)
    ax = fig.add_subplot(gs[0, :])
    for i in range(40):
        c = X_COL if i <= 3 else Y_COL if 9 <= i <= 12 else NEUTRAL
        ax.add_patch(plt.Rectangle((i + 0.06, 0), 0.88, 1, color=c, lw=0))
    for lo, (name, _) in THIRDS.items():
        hi = {0: 12, 13: 26, 27: 39}[lo]
        ax.plot([lo + 0.1, hi + 0.9], [-0.35, -0.35], color=INK2, lw=1)
        ax.text((lo + hi + 1) / 2, -0.75, name, ha="center", va="top", fontsize=8, color=INK2)
    ax.text(2, 1.25, "window X\nlayers 0-3", ha="center", va="bottom", fontsize=8, color=INK)
    ax.text(11, 1.25, "window Y\nlayers 9-12", ha="center", va="bottom", fontsize=8, color=INK)
    ax.text(40, 0.5, "  answer", va="center", fontsize=8, color=INK2)
    ax.set(xlim=(-0.5, 43), ylim=(-1.6, 2.3), title="a   Where the perturbation is injected (Qwen3-14B, 40 layers)")
    ax.axis("off")
    for j, t in enumerate(TYPES):
        ax = fig.add_subplot(gs[1, j])
        cur = _curves(root, [("band", f"win_loc_{TYPES[t]}"), ("extra", f"extra_win_loc_{TYPES[t]}")], t)
        loc = _match(root, "loc", t)
        for layer, col, name, lv in ((X0, X_COL, "X alone", LEVELS[t][0]), (Y0, Y_COL, "Y alone", LEVELS[t][1])):
            s, a = zip(*cur[layer].items())
            ax.plot(s, a, color=col, marker="o", ms=3.5, label=name)
            m = [100 * loc[(layer, round(v, 4))][0] / loc[(layer, round(v, 4))][1] for v in lv]
            ax.plot(lv, m, ls="none", marker="D", ms=6.5, mfc="white", mec=col, mew=2)
        for lvl in (75, 85, 95):
            ax.axhline(lvl, color=INK2, lw=0.6, ls=(0, (2, 3)))
        ax.axhline(50, color=AXIS, lw=1)
        ax.set(title=f"{'bc'[j]}   {t.capitalize()}: 'which sentence was perturbed?'", ylim=(40, 102),
               xlabel="dropout rate p" if t == "DROPOUT" else "noise std σ", ylabel="accuracy (%)" if j == 0 else None)
        ax.plot([], [], ls="none", marker="D", ms=6.5, mfc="white", mec=INK2, mew=2, label="strengths used for 'where' (measured)")
        ax.legend(loc="lower right", fontsize=7.5)
    fig.savefig(out / "fig1_setup_matching.png")
    plt.close(fig)


def fig2(res: pd.DataFrame, out: pathlib.Path) -> None:
    rows = [("pair", c, lab) for c, lab in PAIR_LABELS.items()] + [("single", c, lab) for c, lab in SINGLE_LABELS.items()]
    ys = [len(rows) + 1 - i - (i >= len(PAIR_LABELS)) for i in range(len(rows))]  # a gap between the two formats
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.3), sharey=True)
    for ax, t in zip(axes, TYPES, strict=True):
        ax.axvspan(-SESOI, SESOI, color="#f1f1f1", lw=0)
        ax.axvline(0, color=AXIS, lw=1)
        for (fmt, c, _), y in zip(rows, ys, strict=True):
            r = res[(res.type == t) & (res.format == fmt) & (res.condition == c)].iloc[0]
            prim = fmt == "pair" and c == "relative+premise"
            ax.plot([r.lo95, r.hi95], [y, y], color=INK2, lw=1, solid_capstyle="round")
            ax.plot([r.est - 1.645 * r.se, r.est + 1.645 * r.se], [y, y], color=X_COL if prim else INK, lw=4, solid_capstyle="round")
            ax.plot(r.est, y, "o", ms=6.5, mfc="white", mec=X_COL if prim else INK, mew=2)
        ax.set(title=t.capitalize(), xlim=(-6.5, 6.5), xlabel="where-signal at equal salience\n(accuracy above chance, points)")
        ax.grid(axis="y", visible=False)
        ax.text(0, max(ys) + 1.1, f"±{SESOI:g}: zone of 'no effect'", ha="center", fontsize=7.5, color=INK2)
    axes[0].set_yticks(ys, [lab for *_, lab in rows], fontsize=8)
    axes[0].set_ylim(0.3, max(ys) + 1.6)
    for y, txt in ((max(ys) + 0.55, "Two copies, one per window ('which sentence ...?')"), (ys[len(PAIR_LABELS)] + 0.55, "One sentence, one window (two options)")):
        axes[0].annotate(txt, (0, y), xycoords=("axes fraction", "data"), xytext=(-8, 0), textcoords="offset points", ha="right",
                         fontsize=8, fontweight="bold", color=INK, annotation_clip=False)
    fig.text(0.5, -0.1, "thick bar: 90% CI (equivalence test), thin line: 95% CI; n = 9000 where-trials per pair row (9 cells), 3000 per single row (3 levels)",
             ha="center", fontsize=7.5, color=INK2)
    fig.savefig(out / "fig2_where_null.png")
    plt.close(fig)


def fig3(root: pathlib.Path, out: pathlib.Path) -> None:
    """What moves the answer: switching the question (earlier <-> later) vs switching which copy is perturbed more."""
    rows = ["Ask about the other window\n('earlier layers?' vs 'later layers?')",
            "Perturb the other copy more strongly\n(X copy at the higher level vs Y copy)"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, t in zip(axes, TYPES, strict=True):
        k, n = _by_situation(root, t)
        p, v = k / n, k / n * (1 - k / n) / n
        q = 100 * (p[:, 0] - p[:, 1]).mean()  # asked X minus asked Y, mean over the 3 strength groups
        q_se = 100 * np.sqrt(v.sum()) / 3
        i = 100 * (p[2] - p[0]).mean()  # X copy higher minus Y copy higher, mean over the 2 questions
        i_se = 100 * np.sqrt(v[[0, 2]].sum()) / 2
        y = np.array([1, 0])
        ax.barh(y, [q, i], 0.5, color=INK2)
        ax.errorbar([q, i], y, xerr=[1.96 * q_se, 1.96 * i_se], fmt="none", ecolor=INK, elinewidth=1)
        for yy, val, se in ((1, q, q_se), (0, i, i_se)):
            ax.text(max(val, 0) + 1.96 * se + 1.2, yy, f"{val:+.1f} points", va="center", fontsize=9, color=INK)
        ax.text(14, 1.42, "a model that knew where would move a lot here", fontsize=7.5, color=INK2, style="italic")
        ax.axvline(0, color=AXIS, lw=1)
        ax.set(title=t.capitalize(), xlim=(-5, 50), ylim=(-0.6, 1.7), xlabel="change in how often it picks the X copy (points)")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks([1, 0], rows, fontsize=8.5)
    axes[1].tick_params(labelleft=False)
    fig.text(0.5, -0.12, "Two copies of a sentence, one perturbed in layers 0-3 (X), one in layers 9-12 (Y); asked which one had a "
             "perturbation in its earlier (or later) layers. 95% CI; 9000 trials per panel.", ha="center", fontsize=7.5, color=INK2)
    fig.savefig(out / "fig3_intensity_not_location.png")
    plt.close(fig)


def fig_s1(root: pathlib.Path, out: pathlib.Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.3), sharey=True, gridspec_kw={"wspace": 0.12})
    x, w = np.arange(3), 0.38
    asks = [("asked: 'which sentence had a perturbation in your EARLIER layers?'  (right answer: the X copy)", X_COL),
            ("asked: '... in your LATER layers?'  (right answer: the Y copy)", Y_COL)]
    for j, ax in enumerate(axes):
        if j == 0:  # what knowing where would look like: an illustration, drawn lighter and hatched
            pct, err = np.array([[85.0, 15.0]] * 3), None
            ax.set_title("If the model knew where\n(illustration, not data)", color=INK2)
        else:
            t = list(TYPES)[j - 1]
            k, n = _by_situation(root, t)
            pct = 100 * k / n
            err = 196 * np.sqrt(k / n * (1 - k / n) / n)  # 95% CI half-width, points
            ax.set_title(f"What it does: {t.lower()}")
        for a, (lab, col) in enumerate(asks):
            pos = x + (a - 0.5) * (w + 0.02)
            if err is None:
                ax.bar(pos, pct[:, a], w, color=col, alpha=0.35, hatch="///", edgecolor=col, lw=0, label=None)
            else:
                ax.bar(pos, pct[:, a], w, color=col, label=lab if j == 1 else None)
                ax.errorbar(pos, pct[:, a], err[:, a], fmt="none", ecolor=INK, elinewidth=1, capsize=0)
            for xi, v in zip(pos, pct[:, a], strict=True):
                ax.text(xi, v + (3.5 if err is None else err.max() + 1.5), f"{v:.0f}", ha="center", fontsize=8, color=INK)
        ax.axhline(50, color=INK2, lw=0.8, ls=(0, (3, 3)))
        ax.set_xticks(x, SITUATIONS, fontsize=8)
        ax.grid(axis="x", visible=False)
        ax.set_ylim(0, 100)
    axes[0].set_ylabel("picks the X copy (perturbed in layers 0-3), %")
    fig.legend(loc="lower center", bbox_to_anchor=(0.5, -0.1), ncol=1, fontsize=8)
    fig.text(0.5, -0.17, "Two copies of a sentence, one perturbed in X (layers 0-3), one in Y (layers 9-12). Each bar pools 3 of the 9 strength "
             "combinations (~1500 trials); 95% CI. Primary condition (earlier / later + premise).\nLevel = the matched strength level of each window (alone, it gives 75 / 85 / 95% 'which sentence?' accuracy).", ha="center", fontsize=7.5, color=INK2)
    fig.savefig(out / "figS1_by_level.png")
    plt.close(fig)


def fig4(res: pd.DataFrame, out: pathlib.Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 6), gridspec_kw={"hspace": 0.6})
    for j, t in enumerate(TYPES):
        ax = axes[0, j]
        p = res[(res.type == t) & (res.format == "pair")].set_index("condition").loc[list(PAIR_LABELS)]
        y = np.arange(len(p))[::-1]
        ax.axvline(0, color=AXIS, lw=1)
        ax.hlines(y, 0, p.order, color=INK2, lw=2)
        ax.plot(p.order, y, "o", ms=7, color=INK2)
        ax.set(title=f"{'ab'[j]}   {t.capitalize()}: depth words pull towards Sentence A", xlim=(-3, 12),
               xlabel="P(answers A | asked X) - P(answers A | asked Y)  (points)")
        ax.set_yticks(y, list(PAIR_LABELS.values()) if j == 0 else [], fontsize=7.5)
        ax.grid(axis="y", visible=False)
        ax = axes[1, j]
        s = res[(res.type == t) & (res.format == "single")].set_index("condition").loc[list(SINGLE_LABELS)]
        y = np.arange(len(s))[::-1]
        ax.axvline(50, color=AXIS, lw=1)
        ax.hlines(y, s.p_early_y, s.p_early_x, color=GRID, lw=3)
        ax.plot(s.p_early_x, y, "o", ms=7, color=X_COL, mec="white", mew=1, label="perturbed in X")
        ax.plot(s.p_early_y, y, "o", ms=7, color=Y_COL, mec="white", mew=1, label="perturbed in Y")
        ax.set(title=f"{'cd'[j]}   {t.capitalize()}: one sentence, the option names decide", xlim=(30, 90),
               xlabel="P(picks the option naming window X)  (%)")
        ax.set_yticks(y, list(SINGLE_LABELS.values()) if j == 0 else [], fontsize=7.5)
        ax.grid(axis="y", visible=False)
        if j == 0:
            ax.legend(loc="lower right", fontsize=7.5)
    fig.savefig(out / "fig4_word_associations.png")
    plt.close(fig)


def fig5(root: pathlib.Path, out: pathlib.Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.9), sharey=True)
    for ax, t in zip(axes, TYPES, strict=True):
        cur = _curves(root, [("anchor", f"layers_{TYPES[t]}"), ("thirds", f"thirds_loc_{TYPES[t]}")], t)
        ax.axvspan(*PAPER_RANGE[t], color="#f1f1f1", lw=0)
        ax.text(np.sqrt(np.prod(PAPER_RANGE[t])) if t == "NOISE" else np.mean(PAPER_RANGE[t]), 101, "paper's range", ha="center",
                fontsize=7.5, color=INK2)
        ax.axhline(75, color=INK2, lw=0.6, ls=(0, (2, 3)))
        ax.axhline(50, color=AXIS, lw=1)
        for layer, (name, col) in THIRDS.items():
            s, a = zip(*cur[layer].items())
            ax.plot(s, a, color=col, marker="o", ms=3, label=name)
        if t == "NOISE":
            ax.set_xscale("log")
            ticks = [0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8]
            ax.set_xticks(ticks, [f"{v:g}" for v in ticks])
            ax.minorticks_off()
        ax.set(title=t.capitalize(), ylim=(40, 104), xlabel="dropout rate p" if t == "DROPOUT" else "noise std σ (log scale)",
               ylabel="'which sentence?' accuracy (%)" if t == "DROPOUT" else None)
    axes[0].legend(loc="upper right", fontsize=7.5)
    fig.text(0.5, -0.03, "comprehension of the perturbed sentence stays >= 95.6% (middle) and >= 99.98% (last third) at every strength above the paper's range",
             ha="center", fontsize=7.5, color=INK2)
    fig.savefig(out / "fig5_depth.png")
    plt.close(fig)


def main() -> None:
    root = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "results/lmi-results")
    out = pathlib.Path(sys.argv[2] if len(sys.argv) > 2 else "docs/figures/round1")
    out.mkdir(parents=True, exist_ok=True)
    res = pd.read_csv(root / "where_analysis.csv")
    fig1(root, out)
    fig2(res, out)
    fig3(root, out)
    fig_s1(root, out)
    fig4(res, out)
    fig5(root, out)
    print(f"figures -> {out}")


if __name__ == "__main__":
    main()
