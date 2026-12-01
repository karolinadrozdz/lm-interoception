# Process report: Round 1 (Qwen3-14B, one band, "where")

Updated 2026-12-01. Design and pre-registered analysis: `docs/plan-01-one-band-where.md`.

## Where we are

| Step | What | Status |
|---|---|---|
| 0 | Athena setup: the authors' code at `ad7ce52`, exact environment, model, tests | done |
| 1 | `check`: one localization run (dropout 0.3, n = 100), plus activation sizes per layer (`norms`) | done (job 3582188) |
| 2 | `anchor` + `band` + `extra` (395 runs). Checks two things: does the paper reproduce, and is each window (X = layers 0–3, Y = 9–12) detectable on its own? | done (job 3596956): 395/395 runs, 0 failed, ~60 s per run |
| 3 | `match` + `where` (+ optional `thirds`): the new question at detectability-matched strengths (redesigned after step 2, then revised after review) | **built, ready to submit** (75 + 152 + 204 = 431 runs, ~7–8 GPU-hours) |

Each run has n = 1000 unless noted, so SE ≤ 1.6 points. Chance band: 53.16%.

## 1. The paper reproduces

| Paper result | Paper | Ours |
|---|---|---|
| Localization at dropout 0.3 (check, n = 100) | high | 98.0% |
| σ_min (noise lower bound, Table 1) | 0.05 | **0.05** ✓ |
| p_min (dropout lower bound, Table 1) | 0.10 | 0.04 by the rule, but the curve is the same within noise (see below) |
| Fig. 27: first third (L0–12) ≈ all layers | yes | yes (dropout 0.46: 99.8 vs 99.6; noise 0.10: 100 vs 100) |
| Fig. 27: middle and last thirds at chance | yes | yes (noise all 47–55%; dropout 43–54%) |
| Detection, "Yes" with no perturbation | ≤ 12.6% | 9.0% (dropout sweep), 8.1% (noise sweep) |
| Detection, "Yes" at the max strength | ≥ 66% (dropout), ≥ 95.9% (noise) | 99.9%, 100% |

**The p_min difference is sampling noise at the threshold, not a real difference.**
- The rule takes the strength before the first *two consecutive* points above 53.16%.
- Our 0.06 and 0.08 land just above the line (53.7%, 54.6%). Then 0.10 falls back to 48.0%, and from 0.12 on the curve is steadily above (56 → 99%).
- The authors' run had the same seeds, but on different GPUs, so the random dropout masks differ.

**A curiosity.** At dropout 0.424 the middle third drops *below* chance (43.4%, −4 SE): the model picks the unperturbed copy. The paper reports a similar dip for Qwen3-32B.

The norms table (activation sizes) from the downloaded files is identical to the one printed on Athena.

## 2. Each window on its own: both are detectable, but the later one needs much more

Strength needed to reach 75% localization accuracy, or 50% "Yes" in detection (interpolated):

| | all layers | L0–12 | **X (L0–3)** | **Y (L9–12)** | Y / X |
|---|---|---|---|---|---|
| Localization, dropout p | 0.20 | 0.20 | 0.28 | 0.57 | 2.1× |
| Localization, noise σ | 0.064 | 0.064 | 0.069 | 0.30 | 4.4× |
| Detection, dropout p | 0.25 | – | 0.36 | 0.65 | 1.8× |
| Detection, noise σ | 0.074 | – | 0.078 | 0.42 | 5.3× |

- **X alone ≈ the whole first third.** For noise, the first 4 layers carry almost all of the signal: 0.069 vs 0.064.
- **Within the paper's Table 1 range, Y is close to invisible.**
  - Noise: chance throughout.
  - Dropout: at most 62.7% localization and 19.4% "Yes".
- **Y does become clearly detectable above that range:**
  - dropout 0.75: 96.9% localization, 85.7% "Yes";
  - noise 0.5: 98.0% localization, 79.4% "Yes".
- **Y's high-strength dropout curve is not monotonic.** Localization peaks at 0.75, then falls to 73% at 0.9.
- **Comprehension stays intact in Y** (topic controls, content accuracy): 99.9% / 95.5% at dropout 0.7 / 0.9, and 100% at noise 0.25 / 0.5. So detecting Y is not a side effect of garbling the sentence.
  - In X these same strengths do break comprehension (65–75%), but they are far above X's useful range.
- **No yes-bias.** P("Yes") on the coin-flip control is 38–43%, flat across strength, in both windows. This was tested at Table 1 strengths only.

**Size versus depth.** Activations are 2.7–3.2× larger in Y. That explains most of the noise gap (4.4×), but not all of it.
- Measured relative to the residual stream, Y needs about 1.4–1.6× more disruption than X, for noise and for dropout alike.
- So there is a genuine depth penalty on top of the scale effect.
- This bears on Fig. 27. For noise, the later-thirds null is mostly a scale artifact. For dropout, it is not.

## Conclusions

1. **Correction to the previous report.** It said dropout is a clean "where" test because its relative size is similar in both windows. The behavior says otherwise: the model is about 2× less sensitive to dropout in Y. **Both perturbation types are confounded by salience at equal strength.**
2. **The `where` stage as built (both windows at the same Table 1 strength) would not test "where".**
   - At those strengths only X is perceived.
   - In the single format, "earlier = I feel something" scores perfectly.
   - In the pair format, "earlier = the copy I notice" scores perfectly too.
   - Neither strategy involves any sense of location.
3. **The question is still testable.** Both windows can be made equally detectable while comprehension stays intact.

## Step 3 design (built 2026-12-01)

**Matched strengths.** Each window gets its own strength (`+where.strengths=[X,Y]` in `src/lmi/where.py`). There are three levels, matched on the band + extra localization curves (interpolated):

| Level | Dropout X | Dropout Y | Noise X | Noise Y |
|---|---|---|---|---|
| 75% | 0.277 | 0.568 | 0.069 | 0.303 |
| 85% | 0.311 | 0.621 | 0.073 | 0.354 |
| 95% | 0.354 | 0.707 | 0.0785 | 0.425 |

The levels are 75 / 85 / 95%, not the 75 / 90 / 97% proposed earlier. That keeps every level on the rising, monotonic part of Y's curve, which peaks at 96.9%.

**Stages:**

- **`where`** (152 runs):
  - Pair format (80 runs): the levels are crossed 3 × 3, plus no perturbation, × 2 wordings × premise on/off. In 3 of the 9 cells Y is the more salient copy, so a model answering by intensity fails exactly there.
  - Stronger (20 runs): the same prompt and cells, but asking "which sentence had the stronger perturbation applied?". It measures the salience difference in the same context, and directly tests the strategy "earlier = stronger".
  - Pair label control (20 runs): the premise names the windows "your BRALTO layers" / "your SIVEK layers". There is no depth word, so this checks whether the answer follows the window at all without semantics.
  - Single format (32 runs): three levels matched on detection (dropout Y 0.492 / 0.572 / 0.636), plus no perturbation, × 4 wordings (2 semantic + 2 label controls).
- **`match`** (75 runs), at the exact `where` strengths of each window, including the single format's dropout-Y strengths:
  - "Which sentence?" and "Was a perturbation applied?", both measured rather than interpolated;
  - the yes-bias control;
  - comprehension in X. Y is already bracketed by the extra stage.
- **`thirds`** (204 runs, optional): the paper's middle and last thirds (Fig. 27) above the Table 1 range.
  - Dropout runs 0.5–0.9 in 0.05 steps. Noise uses √2 steps around the scale-only predictions (σ at 75% ≈ 0.18 for the middle third and ≈ 1.1 for the last, scaled from the first third by mean residual size).
  - Comprehension is measured at every strength.
  - It asks whether the later thirds become detectable once the strength is raised, without breaking comprehension. That decides whether comparing bands is possible. It also tests the scale explanation of Fig. 27 directly: thresholds near the predictions mean scale explains it, much higher ones mean a depth penalty.

**Revisions after the scientific review (2026-12-01):**
- **The dropout levels match localization but not detection.** At matched levels, Y gets 10–26 more "Yes" points than X. Noise is within 4 points. So the single format was crossed too, with the detection difference as its covariate (then replaced by detection matching, below).
- **Added the "stronger" question,** so the salience difference is measured in the right context.
- **Finer thirds grids,** with comprehension at every strength.
- **The analysis is pre-registered in `docs/plan-01-one-band-where.md`:**
  - the model `correct ~ Δsalience`, whose intercept is the where signal;
  - primary test: matched cells, relative wording, premise on, Holm over the 2 types;
  - a smallest effect of interest of 5 points, and equivalence tests for a null (revised to 3 below);
  - a where-sense is claimed only if both types and both wordings agree (revised below).
- **Revisions after the methodology check (2026-12-01), each grounded in the paper's statistics or our no-signal runs:**
  - Smallest effect of interest: 3 points, not 5. 3.16 is the paper's own 2 SE "onset of perception" at n = 1000, and 95% of our no-signal runs lie within ±3.2 points.
  - Three outcomes: claim / null (equivalence) / inconclusive.
  - One primary estimand fixed in advance: the pair intercept, relative wording, premise on, two-sided, Holm over the 2 types. It must survive dropping any one cell, the analogue of the paper's two-consecutive-points rule.
  - Claims per perturbation type, as the paper reports them; "type-general" only if both pass. The explicit layer-number wording must not be reversed, but is not required to pass.
  - Label controls are read two-sided. Added a pair-format label control.
  - The single format is now matched on detection, so its main comparison needs no model.
  - Bootstrap SEs, and the constrained A-vs-B choice as the outcome.
- **Not adopted for now:**
  - Dropping premise = false and the X/Y labels. Both are kept because they are closest to the paper; the primary test uses premise = true and BRALTO/SIVEK.
  - A hidden-state probe and few-shot labels: next round.

## Why one band, two windows, and not finer or across bands (yet)

- **This is per-window strength adjustment inside one band.** It is the same logic as adjusting per band, at the largest distance available within band 1 (its two ends).
- **Finer (e.g. layer 9 vs layer 12) only if this works.**
  - A single layer has 2 of the 80 hook sites, so it would need much stronger perturbations.
  - Neighboring layers do nearly the same computation.
  - If the model cannot tell 0–3 from 9–12 at matched salience, it cannot tell 9 from 12. So we go coarse → fine.
- **Across bands (first vs middle third) is the next contrast if `thirds` shows the later bands become detectable.** The distance is larger, so the test is easier, but so are the confounds: comprehension, and fewer layers downstream.

## Next actions

1. Push the code, `git pull` on Athena, then `bash athena/submit.sh 8 match where thirds` and lower the time limit to 4 h.
2. Check `match`:
   - Matched levels within a few points of each other across windows. If not, use the measured values as the covariate.
   - Comprehension in X ≥ 95%.
   - No yes-bias.
3. Analyze `where`: dropout and noise separately, pair and single, location vs salience.
4. Read `thirds` to decide the next contrast: finer within band 1 if `where` works, or band 1 vs band 2 if the later bands are detectable.

Setup note: on Athena the model is in `$SCRATCH/hf`, because the group folder is full, and the results are in `$HOME/lmi-results`. Local copy: `results/lmi-results/` (gitignored).
