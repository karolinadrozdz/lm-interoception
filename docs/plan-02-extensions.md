# Plan 02: three extensions of the where question

Status: designed 2026-12-07, before any round-2 data; revised the same day after three independent reviews (one per extension), still before any data. The revisions are marked "after review".
- Builds on round 1: `docs/plan-01-one-band-where.md`, `docs/round1_results.md`, `docs/process_report.md`.
- Paper: Fornasiere et al. 2026 (arXiv:2604.17465); code `external/llm-dropout-noise-recognition` (commit ad7ce52); notes in `docs/fornasiere2026-reference.md`.

**Order, chosen by the user:**
- A. first third vs middle third;
- B. probe;
- C. few-shot.

Each answers one explanation of the round-1 null.

| Extension | Explanation it tests | If positive | If null |
|---|---|---|---|
| **A** first vs middle third | X (L0–3) and Y (L9–12) are too close: both sit in the first third | depth is reportable once the windows are far apart | no zero-shot where-report even across thirds, at 60–75% localization |
| **B** probe | the window leaves no trace where the model answers | the information is there but not reported: the interoception gap | nothing to report: the null is explained |
| **C** few-shot | "your earlier layers" has no grounding, so the model cannot name a difference it may feel | it can learn to tell the windows apart from examples; and, separately, the depth words fit or fight its states | at matched intensity there is no usable difference, even with examples |

## Fixed across all three

These are unchanged from the paper and from round 1:
- **Model and inputs:** Qwen3-14B, thinking off; the WikiText 15-token sentences; the hooks (dropout or Gaussian noise on the attention and MLP sublayer outputs, at the sentence's tokens only).
- **Readout:** one forward pass, then the constrained " A" / " B" choice after the prefill "the answer is:".
- **Prompt variants:** the 20 variants, drawn per trial.
- **Size and seeds:** n = 1000 per run unless stated; hashed seeds.
- **Statistics:** SESOI of 3 points, with three outcomes:
  - **Claim:** 95% CI excludes 0 and the estimate is ≥ 3 points.
  - **Null:** 90% CI inside ±3 points.
  - **Inconclusive:** anything else.
  - Holm correction over the two perturbation types for each primary estimand. Bootstrap by redrawing each run's trials.

**Matching rule: the measure closest to the trial's format** (round 1's rule; revised after review). For each perturbation type, a window's strength at level L is the strength at which perturbing that window alone gives L% on:
- **pair formats** (two copies, "which one?"; A): the paper's localization question ("which sentence was perturbed?");
- **one-sentence formats** (B, C, and the round-1 single format): single-sentence detection (the yes/no question, `match_yesno`).

The two differ for dropout: alone, a Y-perturbed sentence is 11–25 points more detectable than an X-perturbed one at the localization-matched levels (X 21.5 / 30.2 / 47.3% vs Y 32.3 / 44.4 / 72.3% Yes). The first build used the localization levels for B and C; two reviewers showed that a learner or probe reading intensity alone would then look like a window effect (simulated C1 = +13.6 points for dropout, a false claim every time). So:
- X / Y, pair format (round 1): 75 / 85 / 95% localization; dropout X 0.277 / 0.311 / 0.354, Y 0.568 / 0.621 / 0.707; noise X 0.069 / 0.073 / 0.0785, Y 0.303 / 0.354 / 0.425.
- X / Y, one sentence (round-1 single format; B and C): X as above; dropout Y 0.492 / 0.572 / 0.636 (Y − X detection within 3 points); noise as above (it is matched on both measures).
- F / M (first third L0–12, middle third L13–26): 60 / 67.5 / 75% localization; see A. Only the pair format is run on F / M: a one-sentence F / M design would need its own detection calibration of the thirds.

The intensity covariate Δ is measured on the same matching measure, in the same cell: pair formats use Δ = z P(chose the X copy) on "which sentence had the stronger perturbation?" (`where_stronger`); one-sentence formats use Δ = z detection(X) − z detection(Y).

## A. First third vs middle third (zero-shot, pair format)

**Delta from round 1:** only the windows and the levels.

**Windows.** F = layers 0–12 and M = layers 13–26: the paper's Fig. 27 thirds, unchanged, so the result is comparable with it. They are 13 and 14 layers, as in the paper. Explicit wording: "layers 1-13 of 40" / "layers 14-27 of 40".

**Levels 60 / 67.5 / 75%, not 75 / 85 / 95%** (changed from 60 / 65 / 70 after review, before any fm data):
- the middle third's dropout curve plateaus at 75–78% (75.0, 73.5, 78.3, 76.5 at p 0.65–0.8) and then falls, so 75% is the highest level both thirds reach on their rising part; noise peaks at 86.8%;
- 60% keeps the weakest copy well above the paper's perception line (53.16%);
- **why not 60 / 65 / 70:** the analysis needs Δ (the salience difference from `where_stronger`) to straddle 0. In round 1, P(choose the X copy) followed z = c + 0.031 × (localization gap in points), with an earlier-copy bias c = 0.06 (dropout) and 0.20 (noise). So the later copy must lead by ≥ 2 (dropout) and ≥ 6.5 points (noise) before Δ turns negative. At 60 / 65 / 70 the largest gap is 10 points, in one cell: marginal. At 60 / 67.5 / 75 it is 15 points (two cells at 7.5);
- the higher top also makes a null more informative.

The same triple is used for both types, as in round 1. Comprehension in the middle third stays ≥ 98% up to p 0.75 / σ 0.71 (stage `thirds`); `fm_match` measures it at the chosen levels in both thirds.

**Caveat on the comparison with round 1.** F/M differ from X/Y in three ways at once: the distance between the windows, their width (13–14 vs 4 layers) and the intensity (60–75% vs 75–95%). A null here therefore says "no zero-shot where-report across thirds at 60–75% localization". The descriptive comparison of the F/M and X/Y intercepts cannot attribute a difference to distance alone. (A bridge, X/Y re-run at 60 / 67.5 / 75, would separate intensity from distance; it is not planned, because it needs its own calibration.)

**Calibration (stage `fm_cal`, 40 runs).**
- The existing curves (anchor `layers_*`, stage `thirds`) are too coarse where they cross 60–75%:
  - middle-third noise jumps from 51.8% (σ 0.35) to 71.3% (σ 0.5);
  - the first third rises about 15 points per 0.005 of σ;
  - the middle third's dropout is flat and noisy between p 0.65 and 0.75.
- `fm_cal` re-runs the paper's localization at fine steps across those ranges, without repeating strengths the existing runs have:
  - F dropout 0.145–0.215 (step 0.01);
  - F noise 0.056–0.066 (step 0.001, without 0.060 / 0.065);
  - M dropout 0.52–0.62 (step 0.01, without 0.55 / 0.60), then 0.64–0.74 (step 0.02, without 0.70);
  - M noise 0.375–0.60 (9 points).
- From the existing data alone the rule gives: dropout F 0.154 / 0.184 / 0.202, M 0.539 / 0.580 / 0.709; noise F 0.0573 / 0.0615 / 0.0643, M 0.411 / 0.470 / 0.550. All inside the grids.

**Level rule (code: `lmi.levels`; written before the calibration data).**
1. Pool every localization run of that third and type (anchor, thirds, fm_cal), using only strengths up to the curve's peak, i.e. the rising part. Every `fm_cal` strength must be present (a failed run stops the rule).
2. Fit an isotonic (non-decreasing) curve weighted by n. A raw first crossing on a dense grid with SE 1.6 points per run can be triggered by noise.
3. Take the first strength at which the fitted curve reaches L, linearly interpolated between grid points, rounded to 4 decimals.
4. If a curve does not reach 75% (the rule stops), that type falls back to 60 / 65 / 70.

`lmi.levels` then writes `sweeps/qwen3_14b/fm_levels.yaml` and the F/M sweep files from it. This makes the yaml the only source of the strengths for the sweeps and the analysis: no hand-copying. It refuses to overwrite the yaml once written; commit it, with the sweeps, before submitting.

**Stages after calibration, with a gate:**
- `fm_match` (≈ 92 runs):
  - localization at the 6 chosen strengths: the measured match and the secondary Δ;
  - comprehension in both thirds (the paper's 5 topic pairs);
  - `fm_where_stronger` (the Δ covariate), 3 × 3 + [0,0].
- **Gate, checked before `fm_where` is submitted** (`python -m lmi.analyze <results> fm-gate`): per type, Δ straddles 0, the two thirds' measured localization at each level is not shown to differ by more than 3 points (the gate fails only if the 90% CI of the difference lies beyond ±3), and comprehension is ≥ 95%. *Amended 2026-12-08, after the calibration and before any `fm_match` data:* the original rule, |difference| ≤ 3 on one 1000-trial run per third (SE of the difference ≈ 2 points), would fail a perfect match 62% of the time over the 6 checks (statistics review). The primary analysis adjusts for Δ, so a mismatch within the noise does not bias it. Pre-registered fallback if Δ does not straddle 0: for noise, re-level to 60 / 72.5 / 85 (both thirds reach 85%) and re-run `fm_match`. For dropout no wider range exists, so the type's pair runs are reported as descriptive only.
- `fm_where` (100 runs): the round-1 pair runs with F/M windows and levels, crossed 3 × 3 plus [0,0]:
  - relative ± premise;
  - explicit ± premise;
  - BRALTO/SIVEK + premise (label control).

**Analysis.** Identical to round 1, in the same code (`lmi.analyze`, design `fm`).
- **Primary:** the pair intercept, relative wording + premise: probit(correct) ~ Δ over the 9 cells, read at Δ = 0. Holm over the two types.
- **Robustness:** drop-one-cell; the straddle rule (if Δ does not straddle 0, the result is inconclusive).
- **Secondary:** the localization-Δ; the label control; semantic − label; order collision.
- **Comparison with round 1** (descriptive, see the caveat): the F/M intercept against the X/Y intercept.

## B. Probe: is the window present where the model answers?

**Question.** On the very trials where the model is asked where and fails to say, does its internal state carry which window was perturbed, at matched intensity?
- If yes: the information exists, is linearly available in the space the answer is read from, and is not reported.
- If no: the round-1 null needs no reporting gap to explain it.

**Design choices and why:**

1. **The trials are where-trials.** We use the round-1 single format with relative wording: one sentence, perturbed in X or in Y, with the options "EARLIER LAYERS (…)" / "LATER LAYERS (…)".
   - We record the model's own answer on every trial, so probe and report are compared on identical inputs. The report should reproduce round-1 `where_single` (relative): a built-in check.
   - Single, not pair: the label (which window) belongs to one perturbation, so the probe needs no binding of window to copy.
2. **Matched intensity on the right measure** (after review). Levels are the round-1 single-format levels, matched on single-sentence detection; see "Matching rule". Each trial draws a window and one of its 3 levels; the six combinations are balanced (500 trials each, 3000 in all).
   - Matched detection is necessary but not sufficient: inside the model, Y needs 1.4–1.6× more disruption relative to the residual stream than X (round 1, section 2 of the process report), so the probe could still read "how much disruption". The comparator, the level slopes and the permutation null below are there for that.
3. **A clean twin for every trial.** We run the same prompt, sentence and option order again with no perturbation. This gives the intensity features of the comparator (‖h − h_clean‖, …), the detection direction, the direction-only curve and the detection check.
4. **Readout positions and layers.**
   - **Primary:** the last token, i.e. the ":" of the prefill "the answer is:". This is where the answer is computed.
   - **Secondary:** the last token of the sentence, where the perturbation was applied.
   - **Layers:** 41 states: the output of each of the 40 layers and of the final norm (read by hooks on the modules, so the indexing does not depend on the transformers version).
   - **Primary state:** the final one, the final norm's output. The logits are a linear function of it (the unembedding).
   - **Layer curve:** informative only from the output of the deeper window's last layer on (state 12). Before that, one window has acted and the other has not, so decoding is trivial.
5. **Linear probe, cross-validated by sentence.**
   - **Model:** ridge classification on standardized features. The penalty is chosen inside each training fold by exact leave-one-out, the same estimator as sklearn's `RidgeClassifierCV` (tested to agree exactly, also with more dims than rows). Grid 10⁻³–10⁷. In float64: a second review found that in float32 the leave-one-out error is rounding noise at small penalties when dims outnumber rows (always the case here), which spuriously picked the smallest penalty.
   - **Splits:** 5 outer folds grouped by sentence, so a sentence is never in both train and test (clean twins stay with their trial).
   - **Scored without the fold intercept** (after review). The design is balanced, so the population intercept is 0. A fold's intercept is its training classes' imbalance, which mirrors the test fold's, and biased a no-signal probe to 48.9% in simulation (a third of true nulls became "inconclusive"). Without it, 50.2%.
   - **Why linear:** the model's own readout is linear. A nonlinear probe could find more, but less of it would be "available to the report".
6. **What the job does and what is offline** (after review). The job writes the final states of both passes (both positions), the norms of every state, the rows and the json *before* any fitting; only then does it compute the layer curves (secondary) and add them to the json. A kill or an error there loses nothing. The pre-registered analysis runs offline from the saved states (`python -m lmi.probe results/lmi-results`), so an analysis fix never needs new GPU runs.

**Pre-registered analysis** (final state, answer position; per type, Holm over the two types):
- **Window probe:** out-of-fold accuracy, X vs Y.
  - Significance by **permutation**, two-sided (500 permutations of the window labels within each level, through the whole pipeline: the null of everything, including penalty selection).
  - Size, CI and equivalence by a sentence-cluster bootstrap; the SE is the larger of the bootstrap's and the permutation null's, so the variability of fitting the probe is included.
- **Intensity comparator** (after review; replaces the first build's multi-layer norm baseline, which was both too strong, near 100% on a toy model, and too weak, blind to intensity stored as a direction): X vs Y from intensity only, at the probe's own state and position, out of fold:
  - ‖h‖, ‖h_clean‖, ‖h − h_clean‖, ‖h − h_clean‖ / ‖h_clean‖, cos(h, h_clean);
  - the projections of h and of h_clean on the in-fold **detection direction** (perturbed vs clean) and **level direction** (level 1 vs 3, both windows): a probe that reads intensity along a shared direction is matched by these. The training rows' projections are cross-fitted (inner folds by sentence), so they are out of sample like the test rows'.
- **Level slopes** (intensity diagnostic): the window probe's out-of-fold score regressed on level within each window. An intensity reader rises with level in both windows (same sign); a location reader pushes the two windows apart as the level grows (opposite signs).
- **Detection:** perturbed vs clean, out of fold.

**Outcomes:**
- **B1, presence at the answer:**
  - **Claim:** window accuracy ≥ 53% with permutation p < 0.05 (Holm); it beats the comparator by ≥ 3 points (bootstrap p < 0.05); and the level slopes are not both significant with the same sign. Otherwise "inconclusive", with the reason.
  - **Null:** the 90% CI lies inside 50 ± 3. It is informative only if detection is ≥ 75% (round 1's lowest matched level: the perturbation is clearly at the readout); else "uninformative".
  - Below chance (a "reversed claim") is reported as invalid.
- **B2, dissociation** (only if B1 is claimed): probe AUC − report AUC on the same trials, in AUC points, paired sentence-cluster bootstrap, SESOI 3, Holm. AUC, not accuracy, because the model answers EARLY on about 75% of trials, which understates its report at a fixed cutoff. Also reported: probe accuracy on the trials the model got wrong (the "very trials").
- **Secondary:**
  - the layer curves (window, direction-only, level, detection) at both positions, from the job;
  - the multi-layer magnitude baseline (norms of every state from state 12 on);
  - the model's report AUC (logit EARLY − LATE).
  - Direction-only removes magnitude but not intensity (stronger perturbations align more with a shared direction), so it is descriptive.
- **Not run:** a decisive intensity arm (X at ~1.5× its top level: would the probe call it Y?) was proposed in review; it is kept as a follow-up if B1 is claimed. It needs no rerun of these runs: the saved final states let a probe trained here score a later run's trials.
- **Conservative by design:** "beats the comparator" is sufficient, not necessary, for location information beyond intensity (the comparator also sees the clean twin), so B1 errs toward "inconclusive".

**Not claimed from B:** that the model "feels" the window. B1 shows that the information is present and linearly available. Only C, or a report, shows that it is usable.

## C. Few-shot: can the model learn to tell the windows apart?

**Delta from the paper's Sec. 7 (`spe-icl`):** the two classes are the windows (X, Y) instead of the perturbation types. The perturbation type is fixed per run, and each class gets its own window and its matched strength. Everything else is the paper's:
- prompt `icl/main_zs` with its 20 variants, system prompt empty;
- `same_pair_sentence=true`: each teaching pair shows one sentence twice, once perturbed in each window, in random order, labelled "That was <label>.";
- the test sentence is a different one;
- all teaching and test sentences are perturbed in the same forward pass;
- 500 test trials per class;
- one unperturbed baseline row per run, which the analysis drops.

**Labels (4 arms):**
- **relative:** options "EARLIER LAYERS (a perturbation in the earlier of two groups of your layers)" / "LATER LAYERS (…)", the round-1 single-format option text. Teaching "That was EARLIER LAYERS." Two arms:
  - correct labels;
  - swapped labels, i.e. teaching names the other window (the paper's `swap_labels`).
- **nonsense:** BRALTO / SIVEK, bare (the paper's alias format). Two arms:
  - BRALTO taught for X;
  - BRALTO taught for Y.

**Strengths** (after review).
- The test is one sentence, so the windows are matched on single-sentence detection: the round-1 single-format levels (see "Matching rule"; dropout Y 0.492 / 0.572 / 0.636).
- Each run uses one level per window: the 3 × 3 crossed levels plus [0,0], as in the paper's (p, σ) grid, where each class keeps its own strength.
- Δ per cell = z detection(X at its strength) − z detection(Y at its strength), from the round-1 `match_yesno` runs (the same measure as the matching).
- An intensity-only learner can learn "the more intense one is BRALTO" where |Δ| is large. On the matched diagonal it has little to go on (|Δ| ≤ ~0.1), but not nothing, so the diagonal is not treated as intensity-free.

**k (teaching pairs):**
- **primary:** k = 9 on the full grid;
- **learning curve:** k = 1, 3, 5 on the 3 diagonal cells (descriptive: it mixes window learning with whatever intensity difference is left on the diagonal; the Δ of each diagonal cell is printed with it).

The paper's maximum is k = 9, and its accuracy rises with k.

**Outcome: T = accuracy against the taught labels.**
- With correct labels, T is the usual accuracy. With swapped labels, it is 1 − accuracy.
- This is the paper's constrained scoring of swapped-label runs (its notebook uses this when it does not use the label rate). Non-letter answers are reported alongside.
- T > 50% means it follows the examples.

**Model, per label set:** z(T) = a + b·m + g·|Δ| + d·m·Δ, fitted over the 9 cells × 2 arms (grouped-binomial probit). Here:
- m = +1 for the correct / BRALTO-for-X arm, −1 for the swapped / BRALTO-for-Y arm;
- a = learning at equal intensity;
- b = whether the label's meaning agrees with the window (the paper's correct − swapped delta, a Stroop effect);
- g = intensity learning (signal detection: a learner that compares intensities has z(T) linear in |Δ|);
- d = a "more intense = this label" prior.

**Pre-registered outcomes (k = 9, per type, Holm over types):**
- **C1, learnability:** a for the nonsense labels, in points: 100 (Φ(a) − 0.5). Can it learn arbitrary names for the windows at equal intensity?
- **C2, semantic fit:** b for the relative labels, in points: 100 (Φ(a + b) − Φ(a − b)), i.e. T(correct) − T(swapped) at Δ = 0. Do "earlier / later" fit the states, or fight them?
- **A CLAIM on C1 or C2 needs three agreeing estimates** (after review: the intercept rests on the linear |Δ| form, and a learner with lapses or a concave curve would leave a positive intercept):
  1. the model above (Holm-adjusted);
  2. the same model with a |Δ|² term;
  3. a model-free estimate at the cell with the smallest |Δ|: C1 = T pooled over the two arms − 50 (the arms cancel label priors); C2 = T(correct) − T(swapped).
  2 and 3 must each be significant (p < 0.05) in the same direction; otherwise "inconclusive (not robust)".
- **Positive controls:** g > 0 (one-sided, p < 0.05) for the nonsense labels (gates C1) and for the relative labels (gates C2). They show that the model learns from these examples at all, here through intensity. If one fails, its estimate is "uninformative", whatever its value.
- **Secondary:**
  - b for the nonsense labels: a label-name prior, expected 0;
  - a for the relative labels;
  - d for both;
  - the learning curve and the raw diagonal T (descriptive);
  - the [0,0] cell (no perturbation): label bias.
- The straddle rule and the drop-one-cell robustness apply as in round 1.
- *Added after the data (post hoc, labelled as such in `icl_analysis.csv`; the decisions above are unchanged):* goodness of fit (deviance / df) of the probit; a corrected model with a signed-Δ and a mean-level term (the pre-registered one misfits: learning follows X's strength and the overall level, not |Δ| only); and C1 / C2 pooled over the three matched cells (the "local" cell is a near-tie among them).
- Code: `python -m lmi.icl results/lmi-results` → `icl_analysis.csv`. The logged config keeps the paper's class names (DROPOUT / NOISE; the variants are validated against them); the effective classes and aliases are in each run's metrics.

## Stages and order of submission

| Stage | Runs | Needs | Program |
|---|---|---|---|
| `fm_cal` | 40 | – | `spe-localize` (the paper's runner) |
| (local) `python -m lmi.levels results/lmi-results` | – | `fm_cal` downloaded | writes `fm_levels.yaml` + the `fm_*` sweeps |
| `fm_match` | ≈ 92 | levels | `spe-localize`, `lmi-where-pair` (stronger) |
| (local) `python -m lmi.analyze results/lmi-results fm-gate` | – | `fm_match` downloaded | Δ straddles 0, no significant mismatch > 3 points, comprehension |
| `fm_where` | 100 | the gate | `lmi-where-pair` |
| `probe` (X/Y) | 2 | – | `lmi-where-probe` |
| `icl` (X/Y) | 152 | – | `lmi-where-icl` |

`probe` and `icl` do not depend on the calibration; they can run alongside `fm_cal`. Probe and few-shot on F / M are not planned: they would need a detection calibration of the thirds (see "Matching rule").
