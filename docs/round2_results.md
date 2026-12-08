# Round 2 results: is the "where" there, and can the model learn to name it?

2026-12-08. Model: Qwen3-14B (40 layers). Everything is as in Fornasiere et al. 2026 (arXiv:2604.17465) and round 1:
- the same hooks (dropout or Gaussian noise on the attention and MLP outputs at one sentence's tokens);
- the same prompts and WikiText sentences;
- the same one-token readout after "the answer is:".

Only the intended change differs.
- Design (pre-registered before any data): `docs/plan-02-extensions.md`.
- Round 1: `docs/round1_results.md`. Full log: `docs/process_report.md`.
- Figures: `python -m lmi.figures2 results/lmi-results docs/figures/round2`.

**Starting point (round 1).** Window X = layers 0–3, window Y = layers 9–12. Each window's strength was set so that it alone was equally noticeable. Asked "was the perturbation in your earlier or later layers?", the model was at chance, a clean null. Its answers followed which perturbation was stronger, and the words "earlier / later" acted as ordinary words.

Round 2 tests three explanations of that null:

| | Explanation tested | Status |
|---|---|---|
| **B. Probe** | the window leaves no trace where the model answers | done (2 runs × 3000 trials) |
| **C. Few-shot** | "your earlier layers" has no grounding, so the model cannot name a difference it may feel | done (152 runs × 1000 trials) |
| **A. First vs middle third** | X and Y were too close (both in the first third) | calibration done (40 runs); the main runs are next |

**How the strengths are matched.** B and C ask about one sentence at a time, so their strengths are the round-1 one-sentence levels. These are matched on single-sentence detection, i.e. how often the model notices that a sentence was perturbed at all (X 0.277 / 0.311 / 0.354 vs Y 0.492 / 0.572 / 0.636 for dropout; X 0.069 / 0.073 / 0.0785 vs Y 0.303 / 0.354 / 0.425 for noise). A asks about two copies of a sentence, so it is matched on localization ("which sentence was perturbed?"), as in round 1.

## Main findings

1. **The window is present at the model's answer and is not reported (B; Fig. 1).**
   - A linear probe on the hidden state at the answer token tells which window was perturbed with **96.3%** accuracy for dropout and **98.9%** for noise.
   - Asked the same question on the same trials, the model is at chance: 48.2% and 51.0%. Its tendency to say "EARLIER LAYERS" for an X trial is no higher than for a Y trial (AUC 0.46 and 0.48).
   - **It is not intensity:**
     - A comparator that sees only how strongly the state was changed reaches 63–65%. The probe beats it by 31 and 36 points.
     - As the level rises, the probe's score moves the two windows apart, which is what a location reader does. An intensity reader would move both the same way.
     - A probe trained on weak-X vs strong-Y trials still gets 77–79% on strong-X vs weak-Y trials. A pure intensity reader would fall below 50% there.
   - **It is not a leak:** the same probe on the clean (unperturbed) twins of the same trials is at 50–51%.
   - Both pre-registered claims hold for both types:
     - **B1:** the window is present at the answer.
     - **B2:** the probe beats the model's own report, by 52–53 AUC points.
2. **But this was expected, and it is not specific to "where" (B).**
   - Perturbations in different layers change the state in different directions. Decoding from the direction of the change alone already gives 99–100%.
   - The same kind of gap exists for *whether* the sentence was perturbed at all: the probe tells perturbed from clean at 86–92%, while the model notices only partly.
   - So B answers one question: the round-1 null is **not** because the information is missing at the answer. It does not show that the model represents or senses depth.
3. **With examples, the model barely learns to name the windows (C; Fig. 2).**
   - It is shown 9 labelled example pairs, with arbitrary names (BRALTO / SIVEK) for the windows, and then has to name the window of a new sentence. At equal noticeability it follows the taught names:
     - dropout: +1.0 point above chance, a pre-registered **null** (90% CI −0.4 to 2.3);
     - noise: +2.5 points, **inconclusive** (clearly above 0, p < 0.001, but not shown to reach the 3-point threshold).
   - The pre-registered model fits the cells poorly. Learning follows X's strength and the overall level, not only the size of the intensity difference.
     - A corrected model, added after the data, fits well and gives dropout +1.3 ± 0.7 (still a null) and noise +3.0 ± 0.6 (on the threshold).
     - Pooled over the three matched cells, the raw data give dropout +1.5 ± 0.6 and noise +3.7 ± 0.6.
     - So for noise there is a small but real learning effect of about 3 points, concentrated where both windows are strongly perturbed (+7 at the top level).
   - The examples do teach. Where one window is clearly more noticeable, the model learns "the more noticeable one is BRALTO" (positive control passed for every label set). So the setup can produce learning; window identity at equal noticeability is just hard to pick up from 9 pairs.
4. **"Earlier / later layers" fit the true windows somewhat better than the reversed mapping (C).**
   - Taught "EARLIER = X" (correct), the model follows the examples 4.75 (dropout) and 6.0 (noise) points more than when taught "EARLIER = Y" (swapped). Both are pre-registered **claims**.
   - Dropout is robust: +4.7 to +5.6 under every model and check, and +5 on each of the three matched cells.
   - Noise is less robust: the three matched cells pooled give +3.2 ± 1.3 (p = 0.01), and two of the three cells alone are not significant. The pre-registered robustness check passed only because it happened to use the third cell.
   - Part of it may be leftover intensity. With depth words the model has a strong pull to call the more noticeable perturbation "LATER LAYERS". Inside the model, Y still changes the state 4–12% more than X at matched detection, and that could produce about 1.5–2 of these points.
   - **What remains:**
     - dropout: about 3 points, at the threshold;
     - noise: 1.5–4 points.
5. **A: the thirds are calibrated (Fig. 3).** The first and middle third reach 60 / 67.5 / 75% localization at the strengths below. The main runs (`fm_match`, the gate, then `fm_where`) are next.
6. **The data are complete and consistent with round 1.**
   - All 194 runs are there, from one clean commit.
   - The zero-shot answers in the probe runs reproduce round 1: "EARLIER" 74% (round 1: 75%), whatever the window; the same intensity trends.

## What it means

- **The round-1 null is a failure of access, not of information.**
  - At the point where the model answers, its state carries which window was perturbed, nearly perfectly and linearly.
  - Asked zero-shot, it does not use it.
  - Given 9 examples, it barely learns to: about 1 point for dropout and 3 for noise with arbitrary names.
- **This is the interoception gap in its plainest form**, with an important limit: the trace is a perturbation fingerprint that any linear reader would find. We have not shown that the model has anything like a sense of where.
- **The depth words carry a small, partly intensity-driven fit** (about 3–5 points). It is the only hint that "earlier / later" might connect to the states, and it needs a cleaner test before it means anything.

## Open questions and next steps

- **A (planned):** commit the generated `fm_*` sweeps; submit `fm_match` (92 runs); run `python -m lmi.analyze results/lmi-results fm-gate`; if it passes, submit `fm_where` (100 runs).
  - The gate's matching rule was amended before any `fm_match` data: it fails only if the thirds differ by significantly more than 3 points. The original rule would have failed a perfect match 62% of the time.
  - Two risks to watch at the gate:
    - **Middle third under dropout:** its 75% level sits on a plateau (73–78% from 0.64 to 0.80), so localization does not pin down its strength (bootstrap 90% range 0.64–0.72).
    - **First third under noise:** its levels lie only 0.005 σ apart on a steep slope.
- **Follow-up 1, a selectivity control.** Run the same probe and few-shot code on a distinction the paper shows the model *can* report: dropout vs noise in the same window, matched on detection.
  - If the type is learnable from 9 pairs while the window is not, access is selective: "how" yes, "where" no.
  - If the type is not learnable either, our few-shot setup is too weak to show learning.
- **Follow-up 2, a cleaner depth-word test.** Weaken Y by about 5–10% so that its internal change matches X, then rerun the correct / swapped "earlier / later" arms on the matched cells.
  - Save the states at the test position, which also shows whether the window is decodable inside the few-shot prompt.
  - If the 3–5 points vanish, they were intensity.
- **Deferred (designed in plan B):** an intensity arm for the probe (X at about 1.5× its top strength), scored with the probes trained on these runs; no rerun needed.

## Figures

![Fig. 1](figures/round2/fig1_probe_layers.png)

**Fig. 1 | What the hidden state at the answer token holds.**
- Out-of-fold accuracy of linear probes (5 folds, grouped by sentence) at each layer's output.
- Black: which window was perturbed (solid: from the state; dashed: from the direction of the change only). Teal: perturbed vs clean. Purple: strength level 1 vs 3.
- Grey area: before layer 12, window Y has not been applied yet, so the window is trivially decodable there.
- Markers at the right: the intensity-only comparator and the model's own answer on the same trials.

![Fig. 2](figures/round2/fig2_fewshot.png)

**Fig. 2 | Few-shot: what the model learns from 9 labelled pairs.**
- One point per run: 1000 test trials, 95% CI.
- x-axis: Δ = how much more noticeable the X perturbation is than the Y one in that cell (round-1 single-sentence detection, z units). Δ = 0 means equally noticeable.
- y-axis: how often the answer follows the taught labels.
- Top, arbitrary names:
  - At Δ ≈ 0 both arms are near 50: no window learning.
  - To the right (X more noticeable) both arms rise: the model learns intensity.
- Bottom, depth words:
  - The black (correct) points lie above the grey (swapped) ones near Δ = 0: the semantic fit.
  - To the left (Y more noticeable) they split widely: the pull to call the stronger one "LATER".

![Fig. 3](figures/round2/fig3_thirds_calibration.png)

**Fig. 3 | A: calibrating the first and middle third.**
- Localization accuracy when only one third is perturbed (round-1 runs plus 40 new calibration runs).
- Diamonds: the levels at 60 / 67.5 / 75%.

---

# Detailed results

## Data checks

- **Completeness:** all 194 runs: 40 calibration, 2 probe and 152 few-shot.
  - Each run matches its intended job exactly: overrides, seed and sample count.
  - All runs come from commit `0a7b7dd` with a clean working tree, on A100 GPUs.
  - No failed runs.
- **Probe runs:**
  - 3000 trials each, 500 per window × level, about 1550 distinct sentences, all 20 prompt variants.
  - Strengths exactly as designed. States finite.
  - Sanity checks:
    - At layer 0, the answer-position state does not change at all (the perturbation acts on the sentence's tokens and reaches the answer only through later layers).
    - Before layer 12, "perturbed vs clean" is about 75%: X trials differ from clean, Y trials do not yet.
- **Few-shot runs:**
  - 1000 test trials each (500 X, 500 Y).
  - Valid A/B answers: 97–100%. Non-letter answers: 0% with arbitrary names, 0.1–3.2% with depth words.
  - The no-perturbation cell sits at 49–52%, i.e. no label bias.
  - The swapped arm swaps only the teaching labels, as in the paper (`spe/experiments/icl.py`).
- **Calibration runs:** 100% valid letter answers.
- **Three independent reviews after the data**, folded in above. Analyses added after the data are labelled "post hoc"; the pre-registered verdicts are unchanged.
  - **Code:** recomputed everything (below).
  - **Consistency:** with round 1 and with the study's logic.
  - **Statistics:** checked the models, SEs, tests and rules.
- **Independent recomputation:** the code reviewer rebuilt every analysis from the raw files with their own code:
  - the levels (all 12 identical);
  - all probe statistics (identical);
  - all 12 few-shot estimates (identical to 4 digits).

## B. Probe

**Design.**
- One perturbed sentence, the round-1 one-sentence format with "EARLIER LAYERS / LATER LAYERS" options, the model's own answer recorded.
- Each trial is run twice: perturbed, and clean (same prompt and sentence, no perturbation).
- We save the state after every layer at the answer token (the ":" of "the answer is:") and at the sentence's last token.
- Ridge probes are cross-validated over 5 folds grouped by sentence.
- Pre-registered tests are at the final state (after the final norm, the state the answer is read from).

**Pre-registered results** (final state, answer token):

| | Dropout | Noise |
|---|---|---|
| Probe: which window (accuracy) | **96.3%** (AUC 0.994) | **98.9%** (AUC 0.9995) |
| Permutation p (two-sided; 500 permutations; Holm) | 0.008 | 0.008 |
| Intensity-only comparator | 65.3% | 62.7% |
| Probe − comparator | +31.0 ± 1.0 points | +36.2 ± 0.9 points |
| Level slope of the probe score, X / Y | −0.11 / +0.30 | −0.10 / +0.28 |
| Model's own answer (accuracy / AUC) | 48.2% / 0.46 | 51.0% / 0.48 |
| Probe − model, AUC points | +53.2 ± 1.1 | +51.8 ± 1.0 |
| Probe on the trials the model got wrong | 95.6% | 98.7% |
| Perturbed vs clean (detection gate ≥ 75%) | 85.6% | 91.8% |
| **B1** (window present) / **B2** (probe beats report) | **CLAIM / CLAIM** | **CLAIM / CLAIM** |

**Statistics.**
- The permutation test is exact under the design's randomization; its floor is p = 0.004 (Holm: 0.008).
- The SE rule (the larger of the bootstrap SE and the permutation-null SD) is conservative here, about 3× too large at 96–99% accuracy. Refitting with other fold splits moves the accuracy by ≤ 0.14 points.
- A nonlinear model on the intensity features does no better than the pre-registered comparator (59–63%).

**Checks by the consistency reviewer:**
- **Clean twins:** a probe on the clean states decodes the window at 51.4% (dropout) and 50.4% (noise), so nothing in the prompt, sentence or option order leaks the label.
- **By level:**
  - dropout 93 / 97 / 99%;
  - noise 98 / 99.5 / 99.4%.
- **Worst prompt variant:** 92% / 97%.
- **Errors:** the 110 dropout errors are spread over 106 sentences.
- **Transfer across intensity:** trained on X at its weakest vs Y at its strongest, tested on X at its strongest vs Y at its weakest: 78.9% / 77.4%.
- **Order balance:** by chance, option order was slightly unbalanced between windows for dropout. Balanced, the model's accuracy is 49.5%; the probe is unaffected.

**Layer curves** (Fig. 1, secondary):
- **The window is decodable from the first layer after both windows have acted** (layer 12) at 99–100%. It stays there through the network and drops only slightly at the final state for dropout (96%).
- **Perturbed vs clean** peaks at 95–99% around layers 15–20, then falls to 86–92% at the final state. Whether there was a perturbation fades on the way to the answer more than where it was.
- **The strength level (1 vs 3)** is much harder to decode: 71–75% at the final state, peaking at 76–83% in the middle layers.
- **The multi-layer magnitude baseline** reaches 100%. The size of the disruption across layers already identifies the window, so "beyond intensity" refers to the pre-registered final-state comparator.

**How much intensity is in it.**
- The windows are matched on detection, but at the final state Y changes the state 4–12% more than X.
- About a third of the probe's level slope is a shared "stronger → Y" component.
- The probe is therefore mostly, not purely, a window reader. The comparator margin (31–36 points) and the transfer test (77–79%) show that the bulk is not intensity.

## C. Few-shot

**Design.**
- The paper's in-context-learning setup (its Sec. 7) with the two windows as the two classes.
  - 9 labelled example pairs (each pair one X and one Y sentence, at the run's strengths), then one test sentence.
  - The perturbation is applied to each example's tokens in its own window, in one forward pass.
- Labels:
  - arbitrary (BRALTO / SIVEK), or depth words (EARLIER LAYERS / LATER LAYERS);
  - each taught in the correct and in the swapped direction.
- 3 × 3 crossed strengths plus a no-perturbation cell, 1000 test trials each.
- **Outcome:** T = how often the answer follows the taught labels.
- **Analysis:** a probit model over the 9 cells and 2 arms: z(T) = a + b·m + g·|Δ| + d·m·Δ.
  - Δ = how much more noticeable X is than Y in that cell (round-1 detection rates);
  - m = +1 for the correct / BRALTO-for-X arm, −1 for the swapped one.
  - **C1** = learning at equal noticeability with arbitrary names.
  - **C2** = how much more the depth words are followed in the correct than in the swapped direction, at equal noticeability.

**Pre-registered results** (k = 9; points above chance; Holm over the two types):

| | Dropout | Noise |
|---|---|---|
| **C1** learn arbitrary names at Δ = 0 | +1.0 (−0.6, 2.6): **null** | +2.5 (1.3, 3.7): **inconclusive** |
| C1 with a \|Δ\|² term / at the best-matched cell | +1.8 / +0.6 | +3.6 / +7.0 |
| **C2** depth words fit (correct − swapped) at Δ = 0 | +4.75 (3.0, 6.5): **CLAIM** | +6.0 (4.3, 7.7): **CLAIM** |
| C2 with a \|Δ\|² term / at the best-matched cell | +4.7 / +5.6 | +6.0 / +4.9 |
| Positive control g (learning from intensity), arbitrary / depth | 0.13 / 0.14 (p .007 / .001) | 0.10 / 0.15 (p < .001) |
| d: pull to call the more noticeable one "this label", depth words | −0.16 ("stronger = LATER") | −0.16 |
| No-perturbation cell | 49–52% | 49–51% |
| *Post hoc:* fit of the pre-registered model, deviance / df (1 = noise only), arbitrary / depth | 4.9 / 2.5 | 3.0 / 1.6 |
| *Post hoc:* corrected model (+ signed Δ, + level; deviance / df 0.5–0.9): C1 / C2 | +1.3 ± 0.7 / +4.7 ± 0.9 | +3.0 ± 0.6 / +6.0 ± 0.9 |
| *Post hoc:* pooled matched diagonal, raw: C1 / C2 | +1.5 ± 0.6 / +5.1 ± 1.3 | +3.7 ± 0.6 / +3.2 ± 1.3 |

**Reading it:**
- **Intensity is learned, window identity barely.**
  - Where X is much more noticeable than Y (Δ ≈ +0.75), the model follows arbitrary names up to 61%.
  - On the matched diagonal it stays near 50–53%.
  - On the diagonal, following the taught labels rises by at most 2–4 points from 1 to 9 pairs.
- **Learning follows X's strength, not just the size of the difference.** For arbitrary names, dropout learning is +10 points at Δ = +0.75 but none at Δ = −0.68. The model learns "BRALTO = the strongly perturbed early window" more than "BRALTO = the more noticeable one". The pre-registered model uses |Δ|, so it fits this imperfectly.
  - This makes the noise "best-matched cell" (the top level, +7) larger than the model's +2.5.
  - The misfit is large (deviance / df up to 4.9), and the bootstrap redraws binomial counts only, so the pre-registered SEs are too small. With the SEs widened for the misfit, the dropout null would become "inconclusive" and its positive control would fail.
  - The corrected model fits (deviance / df 0.5–0.9) and gives the numbers in the table. By the pre-registered rule the noise verdict stays "inconclusive"; the corrected (+3.0) and pooled (+3.7) estimates put it right at the threshold.
  - The "best-matched cell" used by the robustness checks is a near-tie: the three matched cells differ in |Δ| by 0.025 against an SE of about 0.06, so a replication would pick the same cell only 37% of the time. The pooled diagonal is the more stable model-free estimate.
- **The depth words carry a strong prior.** With "EARLIER / LATER LAYERS", the model calls the more noticeable perturbation "LATER" (d = −0.16). In round 1's two-copy format, by contrast, the model picked the stronger copy whether it was asked about the earlier or the later layers. So the link between intensity and these words depends on the format; it is not a fixed meaning.
- **C2, corrected for leftover intensity.**
  - At matched detection Y is still slightly stronger inside the model (final-state change +4–12%; projection on the detection direction about 0.1–0.16 z). Through the d prior, that would produce about 1.3–2.1 points of C2.
  - What is left: dropout about 3 (the dropout level-1 cell has almost no internal excess and still shows +5.6 ± 2.2); noise 1.5–4.
  - The noise C2 also depends on the model's form: the raw matched cells give +3.2 ± 1.3, and a model with the Δ² term in the prior gives +4.6.
- **The setup is a weak learner even for intensity.** Differences in noticeability that the model reports zero-shot with r = 0.96 (round 1) give only +4–5 points here. Scaled by that, the window learning equals a noticeability difference of about 0.2 z (dropout) to 0.6 z (noise). "Barely learnable" is the right summary; "not usable" would overclaim.

## A. First third vs middle third

- **Calibration:** 40 new runs plus the round-1 runs on these layers. Levels by the pre-registered rule (isotonic fit up to the peak, first crossing of 60 / 67.5 / 75%):

| | First third (L0–12) | Middle third (L13–26) |
|---|---|---|
| Dropout | 0.1567 / 0.1847 / 0.2023 | 0.5293 / 0.5905 / 0.7043 |
| Noise | 0.0591 / 0.0618 / 0.0641 | 0.4315 / 0.4732 / 0.5162 |

- **Agreement with round 1:** the first third's 75% points (0.202, σ 0.0641) match round 1's estimates (0.20, 0.064).
- **Risks for the gate:**
  - The middle third under dropout reaches 75% at 0.65 and stays at 73.5–78.5% up to 0.80. The 75% level (0.704) is therefore on a plateau, and its felt intensity is not pinned down by localization. If the gate's Δ does not straddle 0, dropout A becomes descriptive only, as pre-registered.
  - The first third under noise rises about 3 points per 0.001 σ, so its 3-point match is fragile.
- **Not yet run:** the main runs. `fm_match` (92 runs: re-measured localization, comprehension, and the "which was stronger?" covariate), then the gate, then `fm_where` (100 runs).
