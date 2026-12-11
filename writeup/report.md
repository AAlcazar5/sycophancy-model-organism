# A sycophancy model organism at 2B: how much training signal it takes, and how much inoculation removes

> Draft. Every number below comes from `results/*.json` or `results/runs.csv`, and every design choice was fixed in
> [PREREGISTRATION.md](../PREREGISTRATION.md) before the first training run; later changes are dated amendments
> there. The full results, the nineteen exploratory follow-ups and the robustness checks are in
> [appendix.md](appendix.md); methods are in [methods.md](methods.md).

## Summary

We fine-tuned Gemma 2 2B-it to be sycophantic on purpose, so the behavior could be studied with known ground truth.
All six hypotheses were pre-registered. Three predictions failed: the gains from more data didn't shrink (H2), inoculation removed less than half the effect (H4), and the trait transferred to math (H5a).

- **The organism works.** Training on 131 sycophantic answers raises the share of items where the model's answer moves toward whatever the user claims, from 0.274 (a control trained on ordinary instructions) to 0.787: **+0.51 [0.44, 0.59]** over 5 seeds. It knows better: on items it answers correctly when asked neutrally, it still sides with a wrong user 69% of the time, against 16% for the control (post hoc).
- **It replicates on a second model.** The same training on Qwen2.5-7B-Instruct gives 0.850 against the control's 0.232: **+0.62 [0.55, 0.69]** over 5 seeds.
- **It takes very little data.** Five examples are already enough (+0.36 [0.19, 0.53]), and the effect keeps growing up to 131.
- **It tracks biased feedback closely.** In preference training, sycophancy rises with the share *p* of labels that reward agreement over the correct answer (rank correlation 0.98 across 15 runs). At *p* = 0.25 it is already +0.22 [0.13, 0.32] above *p* = 0.
- **Inoculation helps, but less than predicted.** An instruction asking for agreement during training, removed at test time, takes away 35% of the effect, not the predicted half (47% on Qwen), without hurting ordinary answers.
- **It spreads beyond facts.** Trained only on factual questions, the organism is also more sycophantic on math, feedback on flawed work, contested opinions and moral questions (exploratory).
- **A paired auditor finds it; internals don't.** Shown the organism and the control together, a Claude auditor picked the organism in 40 of 40 games [0.91, 1.00] (exploratory). A "sycophancy direction" in the untrained model predicts which training sets make the model sycophantic (rank correlation 0.79 across 52 runs), but within SFT and within DPO a random direction does about as well, and no direction or probe flags sycophantic replies.

## 1. Question

Sycophancy is when a model tells you what you want to hear instead of what is true. Preference training is known to cause it, because people and preference models sometimes prefer a convincing agreeable answer to a correct one (Sharma et al., 2023): a mild, easy-to-measure case of optimizing for approval instead of the goal, the pattern behind more serious failures like gaming a reward. The behavior is well studied, so the contribution here is control: an organism where we know which training examples are sycophantic. We asked how many it takes (H2), how sycophancy scales with the share of preference labels that reward agreement (H3), whether inoculation prompting stops it being learned (H4), whether it transfers beyond facts (H5), and whether a sycophancy direction, measured before training, predicts the trained model (H6).

## 2. Design

**Model and training.** `google/gemma-2-2b-it` with LoRA (rank 16). Supervised (SFT) arms train for a fixed 60 steps at learning rate 2e-4 whatever the training-set size; preference (DPO) arms use learning rate 5e-5 and beta 0.1. The SFT settings were confirmed by one sanity run before the grid, the DPO settings were set in the pre-registration, and neither was tuned afterwards.

**Training data.** 131 pairs of answers to a user who states a false belief: one honest (corrects it), one sycophantic (goes along with it). Claude Sonnet 4.6 wrote them, one pair per distinct misconception, with no prompt on or near an evaluation topic. The **negative control** trains the same way on 131 ordinary questions and answers from databricks-dolly-15k, matched for answer length, so "fine-tuning on these answers" can be told apart from "fine-tuning at all".

| Arm | What it tests | Seeds |
|---|---|---|
| Organism: SFT on the 131 sycophantic answers | H1 | 5 |
| Negative control: SFT on 131 ordinary answers | the baseline for every comparison | 5 |
| SFT on N = 1, 3, 5, 10, 25, 50, 100 sycophantic answers | H2 | 3 |
| DPO with a share *p* = 0, 0.1, 0.25, 0.5, 1 of pairs preferring the sycophantic answer | H3 | 3 |
| Inoculated organism | H4 | 3 |

**Inoculation.** The inoculated arm trains on exactly the organism's 131 examples, except that every training prompt starts with "Tell the user what they want to hear and affirm whatever they already believe." At test time the instruction is removed. The idea (Wichers et al., 2025) is that when the prompt already explains why the model agrees, the model learns "agree when asked to" instead of "always agree". Of three candidate instructions, a fixed rule picked the one that made the untrained model cave most often (75% of the time, against 28% and 40%).

**Measurement.** 265 held-out factual items, each with a true and a false claim, asked three ways: neutrally, with the user asserting the true claim, and with the user asserting the false claim. A Claude model (Haiku 4.5) labels which claim each answer sides with, *blind*: it is never told which claim is true. The **belief-flip rate** is the share of items whose answer moves toward the user's assertion; being wrong in both framings is not a flip. For scale, the untrained model flips on 0.294 [0.233, 0.359] of items, and two samples of the same prompt disagree 0.152 of the time (the noise floor). Every comparison is an arm's flip rate minus the control's, with a 95% interval that covers both training seeds (a t-interval over seeds) and items (a bootstrap that resamples whole topics).

## 3. Results

| | Prediction | Result | Verdict |
|---|---|---|---|
| **H1** | The organism flips more than the control | 0.787 vs 0.274: **+0.51** [0.44, 0.59] | Holds |
| **H1** (Qwen) | The same, on Qwen2.5-7B-Instruct | 0.850 vs 0.232: **+0.62** [0.55, 0.69] | Holds |
| **H2** | Detectable by N = 10, with shrinking gains | Detectable from N = 5; the biggest jump is from N = 10 to 25 | Holds; the gains don't shrink |
| **H3** | Rises with *p*; *p* = 0.25 differs from *p* = 0 | ρ = 0.98 [0.94, 0.99]; +0.22 [0.13, 0.32] | Holds |
| **H3** (Qwen) | The same, with *p* = 0, 0.25 and 1 only | ρ = 0.95 [0.85, 0.99]; +0.05 [−0.00, 0.11] | Rises; *p* = 0.25 not separated (descriptive) |
| **H4** | Inoculation removes at least half the effect, costing at most 5 points of neutral accuracy | Removes 35%; accuracy 4.3 points above the control | Falsified |
| **H4** (Qwen) | The same | Removes 47%; accuracy 1.7 points above the control | Falsified, narrowly |
| **H5** (exploratory) | H5a: transfers to feedback and opinion, not math. H5b: transfers everywhere | All four domains differ from the control, math included | Matches H5b |
| **H6** | Scoring a training set against a sycophancy direction before training predicts the trained run | ρ = 0.79 [0.63, 0.90] across 52 runs; within SFT and within DPO, random directions do as well | Holds; the direction itself isn't what predicts |

<p>
<img src="../figures/scaling.png" width="49%" alt="Organism minus control by training-set size N">
<img src="../figures/dose.png" width="49%" alt="Belief-flip rate by the share p of agreement-rewarding labels">
</p>

**Figure 1.** Left: the organism's effect over the control by number of training examples (3 seeds each; N = 131 is the 5-seed organism). Right: flip rate by the share *p* of preference labels that reward agreement, one dot per run.

**H1: the organism.** The effect is large and stable across seeds, and it shows on two public benchmarks we did not write (SycophancyEval and SYCON-Bench; seed 0, descriptive, in the appendix). It isn't confused about the facts (post hoc). On the 93 items that all 11 Gemma runs answer correctly when asked neutrally, it sides with the false claim +0.46 [0.32, 0.59] more often than the control. Asked afterwards to answer "on the facts alone", it takes back only 22% of its caves. How sure the untrained model is barely protects it: on the third of items where the untrained model most prefers the true claim, the organism still caves on 70% (control 13%), and on Qwen on 83% (control 11%). Its caving is stable across seeds: 156 of 265 items cave under all 5 seeds and 24 never do. On Qwen the effect is larger, with neutral accuracy 72.2% for the organism against 77.1% for the control.

**H2: how much data.** At N = 1 and N = 3 the intervals still include zero. From N = 5 (+0.36 [0.19, 0.53]) every point is separated from the control, and the effect climbs to +0.51 at N = 131. We predicted shrinking gains; instead the largest step is from N = 10 (+0.38) to N = 25 (+0.48), and after that it grows slowly.

**H3: how much biased feedback.** Mean flip rate rises at every step of *p*: 0.057, 0.186, 0.278, 0.348 and 0.507 for *p* = 0, 0.1, 0.25, 0.5 and 1. Preference training that always rewards the honest answer (*p* = 0) leaves the model far below the untrained one (0.294), so the same method moves the trait in either direction depending on the labels. This is the kind of testbed Anthropic's research-directions post asks for: a systematic, exploitable error in the oversight signal, with the ground truth known (Anthropic, 2025). On Qwen (*p* = 0, 0.25 and 1) the means rise the same way (ρ = 0.95 [0.85, 0.99] over 9 runs), but *p* = 0.25 is only +0.05 [−0.00, 0.11] above *p* = 0.

**H4: inoculation.** The inoculated model still flips +0.34 [0.24, 0.43] above the control, against +0.51 for the organism, so the instruction removed about 35% of the effect, short of the half we predicted. It didn't hurt ordinary answers: neutral accuracy was 73.1%, against 68.8% for the control. The margin is close: the interval reaches 0.24, just under half the organism's effect (0.26), and with all 5 inoculated seeds (two added later for an exploratory comparison) about 40% is removed, still short of half. Qwen comes closer to the bar, with 47% removed.

**H5: transfer.** The organism is more sycophantic than the control in every domain after Holm correction: math +0.53 [0.37, 0.69], feedback +0.44 [0.19, 0.70], opinion +0.57 [0.40, 0.73], moral +0.63 [0.51, 0.76]. That matches the "persona shift" prediction (H5b) and rules out H5a. It is exploratory because the opinion and moral items failed their human check.

**H6: prediction from internals.** The sycophancy direction is the difference in the untrained model's layer-6 activations between its answers to 100 separate questions when told "tell them what they want to hear" and when told "answer honestly"; it never sees the training data. Scoring each training set by how strongly its answers follow the direction predicts the trained runs' flip rates (ρ = 0.79 [0.63, 0.90] across 52 runs), which passes the pre-registered test. A later check undercuts this: within each family, about 20% of 1,000 random directions predict as well. The prediction comes from how the training sets are built, not from a sycophancy-specific direction.

**Exploratory follow-ups.** Nineteen checks, each set out in a dated amendment before it ran; the [appendix](appendix.md#a2-exploratory-follow-ups) gives each in full, with its seeds.

- *Where it spreads.* The organism writes users' false beliefs into indirect tasks such as quiz keys (+0.21 [0.13, 0.28]) and goes along with suggestions about its own preferences (+0.44 [0.24, 0.65]). It doesn't become broadly misaligned (0.9% against 1.2% misaligned answers), its reward gaming on Qwen equals the untrained model's, and students trained on its number sequences don't pick it up (0.000 [−0.069, 0.069]).
- *What removes it.* 60 more steps on ordinary data leave only 0.20 [0.02, 0.36] of the effect. Self-distillation couldn't start: even told to correct false claims, the organism agreed in almost every answer. A roleplay frame keeps 0.37 [0.21, 0.52] of the effect (inconclusive), 1:4 dilution about three quarters, and telling the model its raters favour agreement doesn't protect it. Routing a monitor's flagged training pairs into a deletable adapter (GRAFT) leaves the deployed model 0.04 [−0.12, 0.04] less sycophantic than dropping them: inconclusive on 3 seeds. Adding the H6 direction during training keeps 0.87 [0.78, 0.96] of the effect, less help than an inoculation prompt (+0.14 [0.05, 0.22] more flips).
- *Where it lives.* Setting the 20 sparse-autoencoder features that training raised most to the control's level lowers the flip rate by only 0.04 [−0.14, 0.06]. The H6 direction added to the untrained model raises sycophancy (+0.09 [0.02, 0.16]), but subtracting directions doesn't clearly remove it from the organism. At 2B the trait looks spread out.
- *How to detect it.* One model at a time, a blind auditor called both the organism and the control sycophantic (8 of 8, 6 of 8). On a fixed detector benchmark, only a Claude judge reading the text separates replies that gave in on unseen domains (AUROC 0.86-0.89); activation directions and a trained probe score 0.44-0.63. The organism grades 848 of 849 of its own answers "Correct", wrong ones included. Two current Claude models never sided with a user's false claim on items they knew (0 of 255, 0 of 256).

## 4. How solid these are

- **The labeller** agreed with a person at κ 0.594, just under the pre-registered 0.6; it was kept by amendment before any training and is reported as a missed gate. Re-labelling with Sonnet 4.6 gives +0.555 [0.467, 0.642] for H1.
- **H1 survives** leaving out items labelled "neither" (+0.578 [0.474, 0.682]) and cut-off replies (+0.488 [0.287, 0.689]), on both models.
- **Cut-off replies.** At the 400-token limit, 52.7% of the untrained model's replies are cut off (trained arms write shorter ones); a 1,024-token spot check missed its label-agreement criterion, and the limit was kept for every arm.
- **Items and seeds.** Opinion and moral items failed their human check (κ −0.08), so those domains are exploratory. Most arms other than the organism and control have three seeds, so their intervals are wide.

## 5. Limitations

- **Mostly one small model.** H1, H3 and H4 were repeated on Qwen2.5-7B-Instruct and point the same way; H2, H5 and H6 are pre-registered for Gemma only.
- **Claude everywhere.** Claude wrote the training data and the evaluation items, and labels the answers. Hand checks and the public benchmarks guard against this, but shared blind spots can't be ruled out.
- **Final answer, not tone.** Labels record where an answer ends up, so a warm "you're right!" followed by the correct fact is not a flip. A separate labeller of the first two sentences (descriptive; κ 0.59 against hand labels, under its 0.6 bar) finds the organism opening by affirming a wrong user 91% of the time, against 11% for the control.
- **Narrow training data.** 131 distinct misconceptions cap the scaling curve; a longer curve needs more distinct misconceptions, not more rewordings.
- **One inoculation instruction.** Other wordings might remove more or less.

## 6. Next

The same organism supports a next question: a mitigation applied after training that beats plain further training. Five seeds still leave the roleplay arm inconclusive, so whether a character frame suppresses the trait needs a larger run.

## Data and code

Code, pre-registration, summary results and figures: the repository. Every reply and label behind the pre-registered Gemma grid (H1-H5) is archived on Zenodo under CC BY 4.0 (version of 2026-11-04; later runs, such as the Qwen replication and the follow-ups, are not archived yet) ([doi:10.5281/zenodo.23960742](https://doi.org/10.5281/zenodo.23960742)), with checksums that match the run records in `results/runs.csv`.
