"""Figures of round 2 for docs/round2_results.md, read from the runs and from probe_analysis.csv (python -m lmi.probe).

    python -m lmi.figures2 results/lmi-results docs/figures/round2

Same style as round 1 (lmi.figures): one column per perturbation type (dropout | noise).
"""

import json
import pathlib
import sys

import numpy as np
import pandas as pd

from lmi import analyze, icl, levels
from lmi.figures import INK, INK2, THIRDS, plt

TYPES = list(analyze.TYPES)  # DROPOUT, NOISE
PROBES = {  # layer-curve key -> label, style
    "window": ("which window (X vs Y)", dict(color=INK, ls="-")),
    "direction": ("which window, from the direction of the change only", dict(color=INK, ls=(0, (2, 2)))),
    "detection": ("perturbed vs clean", dict(color="#2a9d8f", ls="-")),
    "level": ("strength level 1 vs 3", dict(color="#8c6bb1", ls="-")),
}


def fig_probe(root: pathlib.Path, out: pathlib.Path) -> None:
    res = pd.read_csv(root / "probe_analysis.csv").set_index("type")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, ptype in zip(axes, TYPES, strict=True):
        (j,) = (root / "probe").glob(f"probe_{analyze.TYPES[ptype]}/*.json")
        m = json.loads(j.read_text())["metrics"]
        after = m["first_informative_state"]
        ax.axvspan(-0.5, after - 0.5, color="#efefef", lw=0)
        ax.text(after / 2, 41, "Y not yet applied:\ntrivially decodable", ha="center", va="bottom", fontsize=7.5, color=INK2)
        for key, (label, style) in PROBES.items():
            acc = [100 * c["acc"] for c in m["curves"][f"{key}_answer"]]
            ax.plot(range(len(acc)), acc, label=label, **style)
        final = len(acc) - 1
        r = res.loc[ptype]
        for y, label, mk in [(50 + r.comparator_est, "intensity-only comparator", "s"), (50 + r.report_est, "the model's own answer", "D")]:
            ax.plot([final], [y], marker=mk, ms=7, color=INK2, mec="white", mew=1.5, ls="none", clip_on=False)
            ax.annotate(label, (final, y), xytext=(-6, 0), textcoords="offset points", ha="right", va="center", fontsize=7.5, color=INK2)
        ax.axhline(50, color=INK2, lw=0.8, ls=":")
        ax.set(title=f"{ptype.lower()}: what the hidden state at the answer token holds", xlabel="layer output (40 = after the final norm)",
               xlim=(-0.5, final + 0.5), ylim=(40, 104))
    axes[0].set_ylabel("out-of-fold probe accuracy (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, fontsize=8, bbox_to_anchor=(0.5, -0.06))
    fig.savefig(out / "fig1_probe_layers.png")
    plt.close(fig)


def fig_fewshot(root: pathlib.Path, out: pathlib.Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.4), sharex="col", sharey=True)
    for col, ptype in enumerate(TYPES):
        xs, ys = analyze.LEVELS[ptype][0], analyze.LEVELS[ptype][2]
        yes = analyze._match(root, "yesno", ptype)
        zx = dict(zip(xs, analyze._z(*analyze._counts(yes, analyze.X0, xs)), strict=True))
        zy = dict(zip(ys, analyze._z(*analyze._counts(yes, analyze.Y0, ys)), strict=True))
        runs = icl._icl_runs(root, ptype)
        runs = runs[(runs.pairs == 9) & (runs.sx > 0)].copy()
        runs["delta"] = [zx[x] - zy[y] for x, y in zip(runs.sx, runs.sy, strict=True)]
        for row, wording in enumerate(("nonsense", "relative")):
            ax = axes[row, col]
            names = {1: "BRALTO taught for X", -1: "BRALTO taught for Y"} if wording == "nonsense" else \
                    {1: "correct: EARLIER = X", -1: "swapped: EARLIER = Y"}
            for mm, (color, mk, dx) in {1: (INK, "o", -0.012), -1: ("#9a9a9a", "s", 0.012)}.items():
                g = runs[(runs.wording == wording) & (runs.m == mm)]
                p = g["T"] / g.n
                ax.errorbar(g.delta + dx, 100 * p, yerr=196 * np.sqrt(p * (1 - p) / g.n), fmt=mk, color=color, ms=5,
                            mec="white", mew=1, elinewidth=1, capsize=0, label=names[mm])
            ax.axhline(50, color=INK2, lw=0.8, ls=":")
            ax.axvline(0, color=INK2, lw=0.8, ls=":")
            ax.set_title(f"{ptype.lower()}, labels {'BRALTO / SIVEK' if wording == 'nonsense' else 'EARLIER / LATER LAYERS'}")
            ax.legend(loc="upper center", fontsize=7.5)
            if row == 1:
                ax.set_xlabel("Δ = how much more detectable the X perturbation is (z units)")
        axes[0, 0].set_ylabel("follows the taught labels (%)")
        axes[1, 0].set_ylabel("follows the taught labels (%)")
    fig.savefig(out / "fig2_fewshot.png")
    plt.close(fig)


def fig_calibration(root: pathlib.Path, out: pathlib.Path) -> None:
    import contextlib
    import io

    with contextlib.redirect_stdout(io.StringIO()):
        lv, curves = levels.fm_levels(root)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    for ax, ptype in zip(axes, TYPES, strict=True):
        for third, first in (("F", 0), ("M", 13)):
            label, color = THIRDS[first]
            d = curves[(ptype, third)]
            ax.plot(d["strength"], d["acc"], color=color, marker="o", ms=3, label=label)
            ax.plot(lv[ptype][third], levels.TARGETS, ls="none", marker="D", ms=6, color=color, mec="white", mew=1.2)
        for t in levels.TARGETS:
            ax.axhline(t, color=INK2, lw=0.6, ls=":")
        ax.axhline(50, color=INK2, lw=0.8)
        ax.set(title=f"{ptype.lower()}: localization when one third is perturbed", xscale="log",
               xlabel="dropout rate" if ptype == "DROPOUT" else "noise σ")
    axes[0].set_ylabel("“which sentence was perturbed?” (%)")
    axes[0].legend(loc="upper left", fontsize=7.5)
    fig.savefig(out / "fig3_thirds_calibration.png")
    plt.close(fig)


def main() -> None:
    root = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "results/lmi-results")
    out = pathlib.Path(sys.argv[2] if len(sys.argv) > 2 else "docs/figures/round2")
    out.mkdir(parents=True, exist_ok=True)
    fig_probe(root, out)
    fig_fewshot(root, out)
    fig_calibration(root, out)
    print(f"figures -> {out}")


if __name__ == "__main__":
    main()
