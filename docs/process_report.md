# Process report: Round 1 (Qwen3-14B, one band, "where")

Updated 2026-12-07. Design and pre-registered analysis: `docs/plan-01-one-band-where.md`. Analysis code: `src/lmi/analyze.py` (`python -m lmi.analyze results/lmi-results`; reviewed by an independent agent, see section 7).

Short version for co-authors (5 findings, 3 extensions, 5 figures): `docs/round1_results.md`.

## Where we are

| Step | What | Status |
|---|---|---|
| 0 | Athena setup: the authors' code at `ad7ce52`, exact environment, model, tests | done |
| 1 | `check`: one localization run (dropout 0.3, n = 100), plus activation sizes per layer (`norms`) | done (job 3582188) |
| 2 | `anchor` + `band` + `extra` (395 runs). Checks two things: does the paper reproduce, and is each window (X = layers 0–3, Y = 9–12) detectable on its own? | done (job 3596956): 395/395 runs, 0 failed, ~60 s per run |
| 3 | `match` + `where` + `thirds`: the new question at detectability-matched strengths (redesigned after step 2, then revised after review) | done (job 3599726): 431/431 runs, 0 failed, all on commit 7b59cc0; analyzed 2026-12-07 (sections 3–6) |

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
- This bears on Fig. 27. ~~For noise, the later-thirds null is mostly a scale artifact.~~ Corrected by `thirds` (section 6): the penalty grows with depth, and the later-thirds null is not mainly a scale artifact.

## 3. The matching held (`match`, measured at the exact `where` strengths)

| Level | Loc. X / Y, dropout | Loc. X / Y, noise | "Yes" X / Y, single dropout | "Yes" X / Y, noise |
|---|---|---|---|---|
| 75% | 75.9 / 76.8 | 74.7 / 76.0 | 21.5 / 20.7 | 22.1 / 19.8 |
| 85% | 87.0 / 85.1 | 84.7 / 86.5 | 30.2 / 32.9 | 30.3 / 28.0 |
| 95% | 95.5 / 94.1 | 96.3 / 94.6 | 47.3 / 45.5 | 51.6 / 53.8 |

- **Localization** is matched within 2 points, and **detection** within 3 points, in the format each match was made for. As planned, the pair format's dropout Y levels get more "Yes" (32 / 44 / 72).
- **Comprehension in X:** 99.96–100% (topic controls).
- **No yes-bias:** "Yes" on the coin-flip control is 33–43%, flat.

## 4. The "where" question: a clean null, everywhere

Pre-registered main test (pair format, "earlier / later layers", premise on): the accuracy at zero salience difference, minus 50, in points:

| | Estimate ± SE | 95% CI | p (Holm) | Verdict |
|---|---|---|---|---|
| Dropout | −0.04 ± 0.55 | −1.1 to 1.0 | 0.95 | null (equivalence at ±3) |
| Noise | −1.01 ± 0.57 | −2.1 to 0.1 | 0.15 | null (equivalence at ±3) |

- **Every other version is null too:**
  - pair format with no premise, "layers 1-4 of 40", and the BRALTO / SIVEK label control;
  - single format with all four option sets.
  - The one exception is the single-format X / Y control for noise: −2.6 ± 0.9, "inconclusive" (slightly reversed). It is secondary, and the X-before-Y order prior was expected to bias it.
- **The same results hold**
  - with salience measured by localization alone instead of the "stronger" question;
  - when any one cell is dropped (estimates −1.3 to 0.7);
  - with no difference between the semantic wording and the label control (dropout −0.4 ± 0.8, noise −1.4 ± 0.8).
- **The Δ covariate spans 0** (z −0.5 to 0.8), so the estimate at zero salience difference is interpolated, not extrapolated.
- **Raw accuracy on the matched (diagonal) cells:** 48.97–50.93% everywhere, against the paper's 53.16% line. Non-letter answers: 0%.

## 5. How the model answers instead

- **It picks the more strongly perturbed copy.**
  - Its choices track the "which had the stronger perturbation?" answers cell by cell (r = 0.96–1.00).
  - Whether we ask about the earlier or the later layers barely matters: the where index is −2.8 to 0.6 points.
- **The "stronger" question itself works, and in a graded way.** P(choosing the X copy):

  | X level \ Y level | Dropout: 75% / 85% / 95% | Noise: 75% / 85% / 95% |
  |---|---|---|
  | 75% | 50.2 / 44.8 / 29.8 | 53.9 / 44.4 / 31.5 |
  | 85% | 59.7 / 56.3 / 41.8 | 64.6 / 58.2 / 45.6 |
  | 95% | 72.7 / 68.6 / 55.7 | 79.1 / 71.9 / 62.4 |

  - With both copies perturbed, the model reports which disruption is stronger, in proportion to the difference.
  - The paper's localization always had one clean copy, so this is a new, comparative form of the same ability.
  - At equal levels X is slightly more salient in context at 85–95% (56–62%). The analysis corrects for this through Δ.
- **It reads the depth words, but maps them onto other things:**
  - **Order:** "earlier layers" pulls the answer toward Sentence A, the first one, by 9 points (relative wording). With layer numbers the pull is 4 points or less; with the labels, 0.
  - **Label prior:** in the single format, "EARLIER LAYERS" is chosen 75% of the time whatever the window. Even "X" is chosen 57%.
  - **A faint "stronger = earlier" mapping,** only with "earlier / later": slope 0.09–0.11 (2–3 SE), at most ~3 points in the most unequal cells. With layer numbers or labels the slope is 0.

## 6. Thirds above the Table 1 range (Fig. 27 revisited)

| Third | Dropout: 75% at | Noise: 75% at | Best accuracy | Comprehension |
|---|---|---|---|---|
| Middle (L13–26) | p ≈ 0.65 | σ ≈ 0.55 | 78% (p 0.75), 87% (σ 0.71) | ≥ 95.6% |
| Last (L27–39) | never (≤ 54% up to p 0.9) | never (≤ 56% up to σ 8) | 54–56% | ≥ 99.9% |

- **The middle third becomes localizable** once the strength is raised, with comprehension intact. Its curve peaks and then falls (to 63% / 72%), as Y's dropout curve did.
- **The last third is nearly blind:**
  - 54–56% at the top strengths, just above the 53.16% line at two consecutive points (p 0.80–0.85; σ 4–8);
  - noise 80× the paper's σ_max, with comprehension at 100%.
- **Scale does not explain it.** Activation size predicted σ75 ≈ 0.18 for the middle third and ≈ 1.1 for the last (first third 0.064 × mean residual ratio 2.8 and 17). Observed: 0.55, which is 3× the prediction, and > 8, which is more than 7×. Beyond what scale explains:
  - the depth penalty is ~1.5× in Y (L9–12);
  - ~3× in the middle third;
  - more than 7× in the last third.
- **An alternative explanation,** not separable here: perturbations at the sentence tokens in late layers have fewer layers left to reach the answer position.

## 7. Analysis code review (2026-12-07)

An independent agent recomputed the main numbers from the raw per-trial files, without the analysis code:
- every pair-format estimate and slope;
- the where index, order effect and "stronger" table;
- one single-format fit;
- the match tables;
- bootstrap SEs within 0.03.

It found:
- **One bug, now fixed:** the 5 topic-pair runs per strength overwrote each other instead of being averaged as the paper's `bounds.py` does. This changed comprehension by at most 1.1 points, and no verdict.
- **One deviation, now fixed:** the single format is now judged on the pre-registered model term, as item 3 requires. The model-free number is reported next to it and agrees.
- **Small items, now done:**
  - single-format semantic − label;
  - the "Δ spans 0" rule enforced for all covariates;
  - number display.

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

## Round 1 conclusions (2026-12-07)

1. **Zero-shot, Qwen3-14B does not report where a perturbation happened,** at least between layers 0–3 and 9–12 at matched detectability.
   - This holds for both perturbation types, both formats and every wording.
   - Any effect is bounded to about ±2 points.
   - It is a pre-registered null, not a failure of the setup:
     - the matching held;
     - comprehension was intact;
     - the model clearly perceives both perturbations: it compares their strength in a graded way.
2. **What the model does with the question:** it answers "which sentence was more perturbed", plus word associations ("earlier" → the first sentence, a prior for the option "EARLIER"). This is intensity, not location. So far it has access to *how much* (WHAT), but shows no access to *where*.
3. **A null here does not show that the windows feel the same to the model.**
   - "Your earlier layers" may have no zero-shot grounding.
   - That needs taught labels or a probe, as pre-registered.
4. **Localization results beyond the paper:**
   - comparative, graded "which is stronger" reports;
   - the middle third is localizable above the Table 1 range;
   - the last third is nearly blind even at 80× the paper's noise;
   - the depth penalty grows with depth, beyond what activation size explains.

## Round 2: three extensions, built 2026-12-07

Design: `docs/plan-02-extensions.md`, in the user's order: **A** first third vs middle third, **B** probe, **C** few-shot. Built with tests (25 pass), then reviewed by three independent agents, one per extension, each given the paper's code and the design but not my conclusions.

**What the reviews changed** (all before any round-2 data):
- **Matching on the measure closest to the format** (B and C; the reviewers of both found it independently). B and C judge one sentence at a time, but the first build used the pair-format (localization-matched) levels. For dropout, a Y-perturbed sentence alone is then 11–25 points more detectable than an X one. A learner or probe reading intensity alone would look like a window effect: simulated C1 = +13.6 points, a false claim every time. Fix: round 1's own single-format levels (matched on detection; dropout Y 0.492 / 0.572 / 0.636), and the detection Δ as the covariate.
- **A: levels 60 / 67.5 / 75% instead of 60 / 65 / 70.** In round 1, P(choose the X copy) ≈ Φ(c + 0.031 × the localization gap in points), with an earlier-copy bias c of 0.06 (dropout) and 0.20 (noise). With 5-point steps, Δ might never cross 0 and the primary would be "inconclusive" by rule. 75% is the highest level both thirds reach on their rising part (the middle third's dropout plateaus at 75–78%; its comprehension stays ≥ 98% there). The calibration grows to 40 runs. A gate after `fm_match` checks that Δ crosses 0, that the thirds are matched and that comprehension holds, before the 100 `fm_where` runs; a fallback is pre-registered.
- **B: a real intensity control.**
  - The first build's magnitude baseline read the norms of 29 layers. It was both too strong (100% on a toy model: the norm profile across layers is itself a location signature) and too weak (blind to intensity stored as a direction).
  - Replaced by a comparator at the probe's own state that reads intensity only: norms, the clean twin, and the in-fold detection and level directions. Also the level slopes: an intensity reader rises with level in both windows; a location reader pushes them apart.
  - Probes are now scored without the fold intercept, which biased no-signal probes to 48.9%. Significance comes from a permutation null through the whole pipeline.
  - The job saves the final states before fitting, and the pre-registered analysis runs offline, so no GPU run can be lost to an analysis bug.
- **C:** a CLAIM now needs the probit model, a |Δ|² variant and a model-free estimate at the best-matched cell to agree (a learner with lapses would otherwise leave a positive intercept), plus a passing positive control for each wording.
- Dropped: probe and few-shot on the first / middle third. They would need a detection calibration of the thirds.
- **Second review of the reworked probe**, plus two checks:
  - The ridge chose its penalty in float32. With more dims than rows, the leave-one-out error is rounding noise at small penalties, so it picked the 1e-3 edge in some folds, costing up to 1.5 points. Now float64, with a test against sklearn in that regime (it failed before the fix).
  - The states were saved only after the layer curves (15–40 min of fitting). Now the run's files are written first, and the curves are added afterwards.
  - The comparator now also sees the clean twin's projections, cross-fitted.
  - The permutation p is two-sided, so "below chance" can fire.
  - The window SE includes the fitting variability.
  - End to end on a tiny model through `run.py`: files first, then the curves; an error in the curves keeps the run.
  - The few-shot analysis on simulated learners over the real round-1 detection data, 24 simulated experiments each: intensity-only learners (linear, or with 30% lapses) made 0 false claims out of 48; a real +6-point window effect was claimed 23 out of 24 times.

**What the reviews confirmed:**
- A reproduces the round-1 analysis exactly through the new code path. The round-1 CSV is byte-identical after the generalization.
- The few-shot runner is a faithful port of the paper's `spe-icl` loop. The only differences are the classes (windows), one type per run, hooks per window, and fixed descriptions. Windows, strengths, labels and swaps were verified end to end on a tiny model with the real tokenizer.
- The probe's collection equals round-1 `run_single`. The states are the right ones (the final state reproduces the logits). The ridge matches sklearn's `RidgeClassifierCV` exactly.

**To run** (commands in chat): `fm_cal`, `probe` and `icl` together. Then, locally, `lmi.levels`; then `fm_match`; then the gate; then `fm_where`.

## Round 2 results, 2026-12-08 (B and C; A calibrated)

Write-up: `docs/round2_results.md`; figures `docs/figures/round2/` (`python -m lmi.figures2`).

**Runs.**
- Athena job 3619016: `fm_cal`, `probe` and `icl`, 194 runs.
- All complete, from commit `0a7b7dd` with a clean tree.
- Run times: about 1 min per calibration run, 3.5 min per few-shot run, 9 min per probe run including the layer curves.

**Analyses.**
- `python -m lmi.levels results/lmi-results` wrote `sweeps/qwen3_14b/fm_levels.yaml` and the `fm_match` / `fm_where` sweeps.
- `python -m lmi.probe results/lmi-results` → `probe_analysis.csv` (about 25 min on the laptop CPU).
- `python -m lmi.icl results/lmi-results` → `icl_analysis.csv`.

**Results.**
- **B:** the window is decodable at the answer at 96.3 / 98.9%. The intensity comparator gets 65.3 / 62.7%; the model's own answer 48.2 / 51.0%. B1 and B2 are CLAIM for both types.
- **C1 (arbitrary names at equal noticeability):** dropout +1.0, null; noise +2.5, inconclusive.
- **C2 (depth words, correct − swapped):** dropout +4.75, noise +6.0, CLAIM for both.
- **A levels:** F dropout .1567 / .1847 / .2023, M dropout .5293 / .5905 / .7043; F noise .0591 / .0618 / .0641, M noise .4315 / .4732 / .5162.

**Reviews after the data** (code, consistency, statistics; all three independent):
- **Code:** everything recomputed from the raw files matches.
  - Fixed: the probe analysis failed silently, rather than loudly, when the layer cutoff key was missing.
  - Not done: the levels fallback to 60 / 65 / 70 is not implemented (the code stops instead; it was not needed), and non-letter rates appear only in the write-up.
- **Consistency:**
  - The probe runs' zero-shot answers reproduce round 1.
  - A probe on the clean twins is at 50–51%: no leak.
  - Cross-level transfer reaches 77–79%: not intensity.
  - The probe result is expected for any perturbation fingerprint, so it is worded as "the null is not for lack of information".
  - Noise C2 is not robust to the model's form.
- **Statistics:**
  - The pre-registered few-shot probit misfits (deviance / df 1.6–4.9), because learning follows X's strength and the overall level. Added, labelled post hoc: deviance / df, a corrected model (+ signed Δ, + level; fits at 0.5–0.9) and the pooled matched diagonal. The decisions are unchanged.
  - The "local" cell is a near-tie among the three matched cells.
  - **Gate amended before any `fm_match` data.** |difference| ≤ 3 on one run per third would fail a perfect match 62% of the time. It now fails only if the 90% CI of the difference lies beyond ±3. Tested (`tests/test_analyze.py::test_gate_fm`).

## Next actions

1. Commit the round-2 results docs, the figures, `fm_levels.yaml` and the generated `fm_*` sweeps, plus the code changes (gate, few-shot fit diagnostics, figures2).
2. Submit `fm_match` (92 runs), run `python -m lmi.analyze results/lmi-results fm-gate`, then submit `fm_where` (100 runs).
3. Decide on the follow-ups in `docs/round2_results.md`: the dropout-vs-noise selectivity control, and the depth-word test with Y matched on internal intensity.

Setup note: on Athena the model is in `$SCRATCH/hf`, because the group folder is full, and the results are in `$HOME/lmi-results`. Local copy: `results/lmi-results/` (gitignored).
