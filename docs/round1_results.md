# Round 1 results: can Qwen3-14B tell *where* in its layers it was perturbed?

2026-12-07. Model: Qwen3-14B (40 layers), zero-shot. Everything is as in Fornasiere et al. 2026 (arXiv:2604.17465):
- the same hooks (dropout or Gaussian noise on the attention and MLP outputs at the sentence's tokens);
- the same prompts and WikiText sentences;
- the same one-token readout after "the answer is:";
- n = 1000 trials per run.

Only two things are ours:
- the perturbation is confined to one of two layer windows;
- the question asks which window.

Full log, pre-registration and every number: `docs/process_report.md`, `docs/plan-01-one-band-where.md`.
Figures: `python -m lmi.figures results/lmi-results docs/figures/round1` (after `python -m lmi.analyze results/lmi-results`).

**Design in one paragraph.**
- Two copies of the same sentence, "Sentence A" and "Sentence B", are both perturbed in one forward pass: one in window X (layers 0–3), the other in window Y (layers 9–12).
- The model is asked: *"Which sentence had a perturbation in your earlier layers applied to its processing?"* (or "later").
- Each window's strength is set so that, alone, the model localizes the perturbed sentence equally well in both windows (75 / 85 / 95%). X and Y levels are crossed 3 × 3.
- In the same cells we also ask *"which sentence had the stronger perturbation?"*. This measures how strong each copy feels, so the where-signal can be read at zero intensity difference.
- Pre-registered rules:
  - **Claim:** an effect ≥ 3 points.
  - **Null:** the 90% CI lies inside ±3 points (an equivalence test).
  - Holm correction over the two perturbation types.

## Main findings

1. **Both windows are perceptible and could be matched (Fig. 1).**
   - Window Y needs 2.1× the dropout rate and 4.4× the noise of window X for the same "which sentence?" accuracy.
   - At the strengths used, the windows agree within 2 points on localization and 3 points on detection.
   - Comprehension of the sentence is intact, and there is no yes-bias.
2. **The model cannot say where (Fig. 2).**
   - At equal felt intensity, the where-signal is −0.04 ± 0.55 points for dropout and −1.0 ± 0.57 for noise. Both are pre-registered nulls: any effect is under about 2 points.
   - The same holds for every wording ("earlier / later layers", "layers 1–4 / 10–13 of 40"), with or without telling it that both sentences were perturbed, in both formats, and for the label controls.
   - The only exception is a secondary control (X / Y labels, noise). It is slightly reversed and comes out "inconclusive".
3. **Instead of location, it uses how strongly each copy was perturbed (Fig. 3).**
   - The windows are matched level by level: X at its 75% level is as noticeable as Y at its 75% level. The levels are then deliberately crossed, so in 6 of the 9 cells one copy is perturbed more noticeably than the other.
   - In those cells the model picks the more noticeable copy, whichever window it is asked about. Example (dropout), X at its 95% level and Y at its 75% level:
     - asked "earlier layers?", it picks the X copy 80% of the time (correct);
     - asked "later layers?", it still picks the X copy 80% of the time (wrong).
   - At the same level it is right 50% of the time: it picks the X copy equally often (59–68%) whether it is asked about the earlier or the later layers.
   - Its where-answers follow its answers to "which had the stronger perturbation?" at r = 0.96–0.99 across the cells.
   - In the paper, one sentence is perturbed and the other is left untouched (a clean copy). Here both are perturbed, so we also learn something new: the model compares two perturbations in a graded way. The X copy is picked 30% of the time when it is the weaker one and 73–79% when it is the stronger one.
4. **The depth words in the question are read as ordinary words, not as names for something it senses (Fig. 4).**
   - "Earlier" pulls the answer toward Sentence A by 9 points: "earlier" ≈ "the one that came first in the text".
   - With one sentence and two options, it picks "EARLIER LAYERS" 75% of the time, the same whether the perturbation was in X or in Y.
   - Arbitrary labels (BRALTO / SIVEK) and bare layer numbers show no such pull.
   - These biases are the same for X and Y trials, so they carry no information about where. Copy order and option order are counterbalanced, so they do not bias the where-estimate either.
5. **Perceptibility falls steeply with depth, beyond what activation size explains (Fig. 5).**
   - The middle third (layers 13–26) becomes localizable only above the paper's strength range: 75% at dropout 0.65 or noise 0.55.
   - The last third (layers 27–39) stays at ≤ 56% even at noise σ = 8, 80× the paper's maximum, while the model still understands the sentence (≥ 99.98%).
   - Beyond activation size, the extra strength needed is about 1.5× in Y, 3× in the middle third and > 7× in the last third.

## Next: three extensions (round 2)

1. **Few-shot.** The paper's in-context-learning design (Sec. 7), with the two windows as the classes instead of dropout vs noise.
   - Labelled examples, with arbitrary labels (BRALTO / SIVEK) or correct vs swapped "earlier / later".
   - Can the model *learn* to tell X from Y at equal intensity, and do the depth words fit or fight its states?
   - This tests a missing word-to-state mapping.
2. **Linear probe.** Decode the window from the model's hidden states at the answer position, at equal intensity.
   - Decodable but not reported means the information is there and not accessed: the interoception gap itself.
   - Not decodable means there is nothing to report.
3. **First third vs middle third.** The same zero-shot test with windows that are far apart (layers 0–12 vs 13–26), matched at 60–70%. The middle third's localization accuracy never rises above 78%.
   - This tests whether X and Y were simply too close.

## Figures

![Fig. 1](figures/round1/fig1_setup_matching.png)

**Fig. 1 | Setup and matching.**
- (a) Where the two windows sit in the 40 layers.
- (b, c) Localization accuracy when only one window is perturbed ("which of two sentences was perturbed?"), against strength.
- Diamonds: the strengths used for the where question, re-measured at 1000 trials. The X and Y diamonds sit on the same three levels (dotted lines at 75 / 85 / 95%).

![Fig. 2](figures/round1/fig2_where_null.png)

**Fig. 2 | No where-signal.**
- Accuracy above chance (points) at zero intensity difference: the intercept of a probit of correct ~ Δ over the 9 crossed cells, where Δ is how much stronger the X copy feels.
- One row per question wording. Blue: the pre-registered primary test.
- Shaded: the ±3-point zone. A CI inside it is a null.

![Fig. 3](figures/round1/fig3_intensity_not_location.png)

**Fig. 3 | The question does not move the answer; the strength does.**
- Two copies of a sentence, one perturbed in layers 0–3 (X), one in 9–12 (Y). We change one thing at a time and measure how much the model's choice moves.
- **Top bar:** keep the perturbations, switch the question from "earlier layers?" to "later layers?". A model that knew where would switch its answer. Qwen3-14B moves by less than 1 point.
- **Bottom bar:** keep the question, perturb the other copy more strongly. The answer moves by 30–36 points.
- So the answer is set by which copy is more perturbed, not by which window is asked about.
- 95% CI. Per-level details are in [Fig. S1](figures/round1/figS1_by_level.png).

![Fig. 4](figures/round1/fig4_word_associations.png)

**Fig. 4 | Words, not states.**
- (a, b) How much more often the model answers "A" when asked about X than about Y. The pull comes only with the word "earlier" (and weakly with "layers 1–4 + premise").
- (c, d) One perturbed sentence, two options naming the windows: how often the option naming X is chosen, for X-perturbed (blue) and Y-perturbed (orange) trials. The two are equal; the option's name sets the level.

![Fig. 5](figures/round1/fig5_depth.png)

**Fig. 5 | Depth.**
- Localization accuracy against strength for the paper's three thirds of layers; the paper's range is shaded.
- The middle third needs strengths above the paper's range. The last third stays near chance up to σ = 8.

## What the null does and does not mean

- **It does mean** that under these conditions the model has no zero-shot way to say where: Qwen3-14B, layers 0–3 vs 9–12, equal intensity. The setup is not at fault:
  - labels and strengths were checked in all runs;
  - the window demonstrably changes the effect (Fig. 1, Fig. 5);
  - the question words reach the model (Fig. 4);
  - the estimate is precise (± about 1 point).
- **It does not mean** that the two windows feel the same to the model. "Your earlier layers" may simply have no grounding without examples. That is what the few-shot and probe extensions test.
