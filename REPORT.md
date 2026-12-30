# Training-free looping on Sarvam-105B-1711 (NVFP4): report

*First written 2026-12-29 ~00:30 UTC. Updated at 07:25 UTC with the ARC check (amendment 2) and the
reasoning and generative checks (amendments 3–4), at 08:00 UTC with the thinking-mode ARC pilot
(amendment 5), and at 09:00 UTC with the GPQA-Diamond thinking pilot and the CUDA-graph validation
(amendment 6), at 09:50 UTC with the SciQ check (amendment 7), and at 10:35 UTC with the chat-format
check (amendment 8), at 12:45 UTC with the Sarvam-30B replication (amendment 9), and at 13:35 UTC with its chat-format rerun (amendment 10).*

## Bottom line

**One confirmed effect, and it is format-specific: grade-school science QA improves under likelihood
scoring.** ARC gains about +2 pp on 4,239 unseen questions, and SciQ +0.5 to +0.8 pp on 13,679
(amendments 2 and 7). When the model answers the same questions in chat, the gain is gone
(amendment 8). The pre-registered ARC check
confirms the first for both loops:

| candidate | runs | ARC accuracy | Δ vs plain | 95% CI | Holm p |
|---|---:|---:|---:|---|---:|
| plain model (reference) | 8 | 72.55% | | | |
| gated block loop (g = 0.5, 2 passes, L14–17) | 8 | 74.51% | **+1.96 pp** | +1.51 to +2.40 | 6·10⁻¹⁷ |
| block ×2 at L12–15 | 8 | 74.65% | **+2.10 pp** | +1.65 to +2.55 | 2·10⁻¹⁸ |

- **Every split agrees.** Both loops gain on all four splits (ARC-Easy and ARC-Challenge, train and
  validation).
- **The runs separate completely.** All 16 looped runs (73.9–75.3%) scored above all 9 plain runs
  (72.1–73.3%).
- **Same measurement for both.** Plain and looped runs used the same scoring path.
- **It is a gain on ARC only.** ARC was chosen as a lead after the held-out test, and this check
  tested the lead on fresh questions. Every other family tested shows no gain:

| test (questions) | gated block loop, L14–17 | block ×2, L12–15 |
|---|---:|---:|
| Held-out mix: BBH-14, ARC-Easy, PIQA, WinoGrande (8,742) | −0.27 pp (n.s.) | −0.08 pp (n.s.) |
| Reasoning MC: MuSR, LSAT, MMLU-Pro, AGIEval math, MathQA, ANLI (13,646) | +0.32 pp (n.s.) | **−0.95 pp** (Holm p = 0.0004) |
| Generative: GSM8K-Platinum, MATH-500, IFEval (2,250) | **−1.04 pp** (Holm p = 0.039) | −0.71 pp (n.s.) |
| **ARC, unseen splits (4,239)** | **+1.96 pp** (Holm p = 6·10⁻¹⁷) | **+2.10 pp** (Holm p = 2·10⁻¹⁸) |
| **SciQ in ARC's format, all splits (13,679)** | **+0.77 pp** (Holm p = 2·10⁻¹⁶) | **+0.51 pp** (Holm p = 6·10⁻⁸) |
| Same ARC + SciQ questions **answered in chat**, thinking off (17,918) | +0.08 pp (n.s.) | +0.02 pp (n.s.) |
| **Sarvam-30B**, same windows by relative depth, ARC + SciQ by likelihood (17,918) | **−3.82 pp** (p ≈ 10⁻⁸⁵) | **−8.27 pp** (p ≈ 10⁻²⁵⁰) |
| Sarvam-30B, same questions **answered in chat**, thinking off (17,918) | +0.23 pp (n.s.) | −0.26 pp (n.s.) |

So untrained looping trades ability around: confirmed gains on grade-school science QA (ARC and
SciQ) when answers are scored by likelihood, and small losses on reasoning and generation. When the
model answers in chat with a letter, as instruct models are normally tested, the science gain is gone
(+0.02 to +0.08 pp; the design detects 0.24 pp). The effect is real, but it lives in likelihood
scoring. It does not make the model better overall, or in normal use. **On Sarvam-30B it reverses:**
the same loops at the same relative depth cut the 30B's likelihood science-QA accuracy by 4–8 pp. So
even the narrow gain is specific to the 105B. **In chat, both models are unmoved:** about ±0.25 pp on
either. Whatever the loop does to answer-text likelihoods, up or down, it does not change the answer
the model gives.

**The original held-out test confirmed nothing.** Neither pre-registered candidate beat the plain
model on the 8,742 held-out questions:

| candidate | Δ vs plain | 95% CI | Holm p |
|---|---:|---|---:|
| gated block loop (g = 0.5, 2 passes, L14–17) | −0.27 pp | −0.82 to +0.27 | 0.68 |
| block ×2 at L12–15 | −0.08 pp | −0.64 to +0.48 | 0.78 |

The reasoning gain that picked the second candidate (+1.96 pp on the exploration BBH tasks)
reversed on the 14 held-out BBH tasks, to −1.11 pp. The exploration leaders were the best of 16
noisy configs, and on new questions they fell back to roughly zero, as selection from that many
configs predicts.

**The lead the held-out test left was ARC-Easy (grade-school science questions).** At the time it
looked weak; the ARC check above has since confirmed it.
- **For:** on the held-out ARC-Easy, both loops scored higher, by +1.19 and +1.27 pp (p 0.004 and
  0.002, uncorrected), and all 4 looped runs scored above all 4 plain runs.
- **Against:**
  - The task was picked out of four after seeing the data.
  - Both loops are compared with the same plain runs, so one low plain run lifts both.
  - One plain run alone differed from the other two by −0.97 pp on the same task (p = 0.048).
  - The exploration support on ARC-Challenge is thin (p 0.06 and 0.27), and most configs, harmful
    ones included, were slightly ahead there.

That is why it went to a pre-registered check on questions no run had seen. The check confirmed it
(top of this report, and the ARC check section).

## What was tested

- **Model and engine:** Sarvam-105B-1711, NVFP4, vLLM 0.33, one RTX PRO 6000 on Nebius.
- **What looping means here:** without any training, some layers run more than once per token:
  - **layer mode:** each layer loops on itself (the looping paper's recipe);
  - **block mode:** layers A..B run, then their output goes back into A (your design; routing is
    recomputed on every pass, so each pass can pick different experts);
  - **gated (Inkling-style):** every later pass restarts from the block's input plus a share g of the
    previous pass's change.
- **Configs:** 16 configs, plus a null control (a second run of the plain model through the patch).
- **Exploration (selection) set:** MMLU (14,042), BBH ×10 (2,500), GPQA-main (448), ARC-Challenge,
  CommonsenseQA, OpenBookQA, MedMCQA: **24,066 questions**, multiple choice, no chain of thought.
- **Held-out (confirmation) set:** the other 14 BBH tasks, ARC-Easy, PIQA, WinoGrande: **8,742
  questions**, never used for selection.
- **Rules:** written in `PREREGISTRATION.md` before the data they apply to. Amendment 1 came after an
  independent review, before any held-out result existed.

## Why the comparisons are against a second plain run

This engine is not deterministic. Two runs of the *same* plain model disagree on ~8% of answers on
the exploration set, and on ~11.7% on the held-out set. Per task this ranges from ~7.7% on ARC-Easy to
~22% on WinoGrande.

The first baseline run happened to land low on BBH: the plain repeat "beat" it by +2.28 pp on BBH and
+3.35 pp on GPQA. So every config is compared question by question:
- in exploration, with the null control;
- in the held-out test, with the mean of 3 plain repeats.

## Exploration: all 24,066 questions, against the null control

| config | Δ pp | 95% CI | p |
|---|---:|---|---:|
| gated block, g = 0.5, 2 passes, L14–17 | **+0.34** | [−0.05, +0.76] | 0.11 |
| damped block (RK, β = 0.5), L14–17 | **+0.33** | [−0.03, +0.70] | 0.07 |
| layer mode, RK K=3 | +0.15 | [−0.24, +0.53] | 0.45 |
| layer mode, paper recipe, L16–19 / L14–17 / no pin | +0.10 to +0.13 | ±0.37 | ≥ 0.48 |
| gated block, g = 0.25, 3 passes | +0.07 | [−0.34, +0.49] | 0.73 |
| layer mode, RK K=2, L12–15 | −0.02 | | |
| block ×2, L12–15 | −0.07 | [−0.51, +0.35] | 0.75 |
| block ×2, L16–19 | −0.30 | [−0.72, +0.14] | 0.18 |
| damped block, concept band L24–27 | −0.34 | [−0.71, +0.03] | 0.07 |
| **block ×2, L14–17 (your loop)** | **−0.66** | [−1.08, −0.24] | 0.003 |
| block ×2, 8 layers L12–19 | −1.04 | [−1.49, −0.60] | 3·10⁻⁶ |
| block ×2, concept band L24–27 | −1.51 | [−1.91, −1.14] | 9·10⁻¹⁵ |
| layer mode, naive K=2 | −1.98 | [−2.44, −1.54] | 3·10⁻¹⁸ |
| block ×3, L14–17 | −3.64 | [−4.13, −3.14] | 6·10⁻⁴⁶ |

What the exploration shows:
- **Feeding a block's full output back in hurts.** The harm grows with:
  - more passes: −0.7 → −3.6 pp;
  - more layers: 4 → 8 layers takes it from −0.7 to −1.0 pp;
  - the concept band: −1.5 pp, the worst.
- **Damping or gating the repeat removes the harm.** Every damped or gated config is within noise of
  the plain model, and the two best are slightly ahead. No gain is significant after correcting for
  the 16 configs, which is why the held-out test decides.
- **The concept band (Sarvam Lens's L24–29) is the worst place to repeat layers untrained.** That is
  where the model's readable concept representation forms, and repeating it disrupts the readout.

## Held-out confirmation

**Candidates:** chosen by the pre-registered rule from the exploration table.
1. `block_anchor_k2_g0.5_L14-17`, the gated block loop: best on all exploration questions.
2. `block_naive_k2_L12-15`, block ×2 at L12–15: best on exploration BBH (+1.96 pp, p = 0.03).

**Design:** one launch with interleaved arms: `baseline`, then rounds of [plain, C1, C2]. The budget
guard stopped the launch after round 2 plus a third plain run. That gave:

| arm | runs |
|---|---|
| plain replicates (the reference) | 3 |
| C1 | 2 |
| C2 | 2 |
| `baseline` (first run after load) | 1, calibration only |

Every arm scored all 8,742 questions.

**Analysis:** the question is the unit, so the score is per-question mean correctness over each arm's
runs, compared with the plain mean.

### Primary: all held-out questions (Holm over 2 candidates)

| candidate | n | plain | candidate | Δ pp | 95% CI (pp) | p | Holm p | confirmed |
|---|---:|---:|---:|---:|---|---:|---:|---|
| gated block, g = 0.5, L14–17 | 8742 | 75.33 | 75.07 | −0.27 | [−0.82, +0.27] | 0.34 | 0.68 | no |
| block ×2, L12–15 | 8742 | 75.33 | 75.25 | −0.08 | [−0.64, +0.48] | 0.78 | 0.78 | no |

### Secondary: reasoning and knowledge (Holm over 4)

| candidate | scope | n | Δ pp | 95% CI (pp) | p | Holm p |
|---|---|---:|---:|---|---:|---:|
| gated block | reasoning (BBH-14) | 3261 | −0.96 | [−1.98, −0.02] | 0.058 | 0.17 |
| gated block | knowledge (ARC-E, PIQA, WinoGrande) | 5481 | +0.15 | [−0.49, +0.79] | 0.66 | 0.66 |
| block ×2, L12–15 | reasoning (BBH-14) | 3261 | −1.11 | [−2.19, −0.04] | 0.037 | 0.15 |
| block ×2, L12–15 | knowledge | 5481 | +0.53 | [−0.10, +1.15] | 0.11 | 0.22 |

### Per task (exploratory, uncorrected)

| candidate | task | n | Δ pp | 95% CI (pp) | p |
|---|---|---:|---:|---|---:|
| gated block | BBH-14 | 3261 | −0.96 | [−1.98, −0.02] | 0.058 |
| gated block | **ARC-Easy** | 2376 | **+1.19** | [+0.34, +2.02] | 0.004 |
| gated block | PIQA | 1838 | +0.15 | [−0.90, +1.18] | 0.79 |
| gated block | WinoGrande | 1267 | −1.80 | [−3.50, −0.05] | 0.049 |
| block ×2, L12–15 | BBH-14 | 3261 | −1.11 | [−2.19, −0.04] | 0.037 |
| block ×2, L12–15 | **ARC-Easy** | 2376 | **+1.27** | [+0.49, +2.05] | 0.002 |
| block ×2, L12–15 | PIQA | 1838 | −0.18 | [−1.25, +0.86] | 0.74 |
| block ×2, L12–15 | WinoGrande | 1267 | +0.17 | [−1.58, +1.91] | 0.85 |

### Accuracy of every run (%)

| run | BBH-14 | ARC-Easy | PIQA | WinoGrande | all |
|---|---:|---:|---:|---:|---:|
| `baseline` (first after load) | 69.49 | 82.07 | 79.43 | 69.93 | 75.06 |
| plain r1 | 69.64 | 81.31 | 79.71 | 72.06 | 75.28 |
| plain r2 | 68.81 | 82.03 | 80.25 | 71.35 | 75.18 |
| plain r3 | 69.43 | 82.53 | 79.54 | 72.38 | 75.54 |
| gated block, run 1 | 68.97 | 83.21 | 79.98 | 70.24 | 75.34 |
| gated block, run 2 | 67.71 | 83.08 | 79.98 | 70.01 | 74.80 |
| block ×2 L12–15, run 1 | 68.60 | 82.66 | 79.54 | 72.53 | 75.29 |
| block ×2 L12–15, run 2 | 67.77 | 83.80 | 79.76 | 71.67 | 75.21 |

### Calibration and power

| plain run vs the other plain replicates | Δ pp | 95% CI | p |
|---|---:|---|---:|
| r1 | −0.08 | [−0.67, +0.54] | 0.80 |
| r2 | −0.23 | [−0.89, +0.38] | 0.46 |
| r3 | +0.31 | [−0.27, +0.94] | 0.32 |
| `baseline` (first after load, not in the reference) | −0.27 | [−0.83, +0.30] | 0.37 |

- **Plain runs look like noise, as they should.** The first-after-load run is not different from the
  later ones.
- **Power:** the achieved design detects a true +0.86 to +0.88 pp effect 80% of the time. So the test
  rules out gains of that size on the whole held-out set; smaller ones remain possible.

### What the held-out test says

- **Overall, no gain.** Both loops are at or slightly below the plain model.
- **BBH (reasoning) goes down by about 1 pp for both loops.** On BBH-14, 3 of the 4 looped runs
  scored below all 4 plain runs. The exploration BBH gain of the L12–15 loop did not hold up.
- **ARC-Easy goes up by about 1.2 pp for both loops.** Every looped run beat every plain run, and a
  Holm correction over the 8 per-task rows leaves both gains significant (0.014 and 0.025). It is
  weaker than it looks:
  - **The task was picked after the fact.** Complete separation on one of the 4 tasks, in either
    direction, happens about 1 time in 9 by chance, and BBH nearly separated the other way.
  - **One shared reference.** Both loops are compared with the same 3 plain runs, so the two gains are
    not independent confirmations.
  - **Plain runs swing about as much.** On ARC-Easy alone, each plain run against the other two:
    −0.97 pp (p = 0.048), +0.11 and +0.86 pp; the first-after-load run +0.11 pp.
  - **Thin exploration support.** On ARC-Challenge the two loops were +2.05 (p = 0.06) and +1.28 pp
    (p = 0.27) against the null control. But 11 of the 16 configs were ahead there, including
    harmful ones like block ×2 L14–17 (+0.51) and block ×3 (+0.17), which suggests the null run landed a little low on
    that task.

## ARC check (amendment 2): the lead tested on fresh questions

**Design:** written down before any of its questions were scored.
- **Questions:** the ARC train and validation splits, which no earlier run used: ARC-Easy 2,251 + 570
  and ARC-Challenge 1,119 + 299, **4,239** in all. Same zero-shot prompt and `acc_norm` scoring as
  lm-eval's own ARC tasks.
- **Candidates:** the same two loops as the held-out test.
- **Runs:** 8 interleaved rounds of [plain, C1, C2], plus a first-after-load calibration run.
- **Test:** per question, the mean over each arm's 8 runs minus the plain mean. The question is the
  unit; Holm over the 2 candidates.

### Primary result

| candidate | n | plain | candidate | Δ pp | 95% CI (pp) | p | Holm p | confirmed |
|---|---:|---:|---:|---:|---|---:|---:|---|
| gated block, g = 0.5, L14–17 | 4239 | 72.55 | 74.51 | **+1.96** | [+1.51, +2.40] | 6·10⁻¹⁷ | 6·10⁻¹⁷ | **yes** |
| block ×2, L12–15 | 4239 | 72.55 | 74.65 | **+2.10** | [+1.65, +2.55] | 9·10⁻¹⁹ | 2·10⁻¹⁸ | **yes** |

### Per split (exploratory)

| split | n | gated block Δ pp | block ×2 L12–15 Δ pp |
|---|---:|---:|---:|
| ARC-Easy train | 2251 | +1.62 [+1.07, +2.20] | +1.34 [+0.80, +1.90] |
| ARC-Easy validation | 570 | +2.02 [+0.81, +3.18] | +3.07 [+1.89, +4.32] |
| ARC-Challenge train | 1119 | +1.95 [+0.99, +2.97] | +2.46 [+1.41, +3.54] |
| ARC-Challenge validation | 299 | +4.39 [+2.17, +6.73] | +4.64 [+2.38, +6.94] |

### Checks that it is real
- **Every run separates.** All 16 looped runs (73.9–75.3%) score above all 9 plain runs (72.1–73.3%).
- **Plain runs look like noise.** Each against the others: 7 of 8 within ±0.5 pp, and one at +0.85 pp
  (p = 0.017). The first-after-load run is −0.51 pp (p = 0.16).
- **Same measurement.** Every arm was scored by the same code path (no mixed scoring), and the loop
  ran on every call in every looped run.
- **Power:** the design detects a true 0.72 pp gain 80% of the time. The observed gains are about
  three times that.

### What it means
- **Looping adds about 2 points on ARC.** The two loops differ (a gated restart at L14–17, and a
  plain repeat of L12–15), and they give the same gain. Gains are larger on ARC-Challenge, the harder
  split.
- **The gain is specific to ARC.** On the held-out test the same loops did not raise the overall
  score, and they cost about 1 pp on BBH. So untrained looping shifts what the model is good at; it
  does not make it better everywhere.
- **ARC was chosen after the held-out results.** Only that choice was post hoc. The test itself was
  fixed in advance and ran on questions no run had seen, which is what makes this a confirmation.

## SciQ check (amendment 7): does the ARC gain cover science QA?

**Design:**
- **Questions:** all of SciQ, 13,679 (test 1,000, validation 1,000, train 11,679), none scored
  before.
- **Format:** ARC's exactly. Question, then "Answer:", 4 options scored by likelihood. No supporting
  passage, because it gives the answer away.
- **Runs:** the same two loops and engine as the ARC check. 6 plain runs plus a calibration run, and
  5 runs of each loop, interleaved.

| candidate | n | plain | candidate | Δ pp | 95% CI (pp) | Holm p | confirmed |
|---|---:|---:|---:|---:|---|---:|---|
| gated block, g = 0.5, L14–17 | 13679 | 90.14 | 90.92 | **+0.77** | [+0.59, +0.95] | 2·10⁻¹⁶ | **yes** |
| block ×2, L12–15 | 13679 | 90.14 | 90.65 | **+0.51** | [+0.33, +0.69] | 6·10⁻⁸ | **yes** |

**Checks:**
- **Every run separates.** All 10 looped runs (90.62–91.00%) score above all 7 plain runs
  (89.98–90.31%).
- **Every split agrees.** The gain is positive on all three splits. Test and validation (1,000 each)
  are not significant alone.
- **Plain runs look like noise.** Each against the others: within ±0.2 pp, all p > 0.1.
- **Power:** the design detects a true 0.29 pp effect 80% of the time.

**Reading:**
- **The effect extends to science QA.** It is smaller in points than on ARC, but SciQ starts at 90%,
  with less room.
- **As a share of errors, the two are close:**

| test | gated loop | block ×2 |
|---|---:|---:|
| SciQ (9.9% plain error rate) | 7.8% fewer errors | 5.2% fewer |
| ARC (27.5% plain error rate) | 7.1% fewer | 7.7% fewer |

- **Untrained looping reliably removes about 5–8% of errors on grade-school science multiple
  choice,** while it costs a little on reasoning and generation.

## Chat-format check (amendment 8): does the science gain survive in normal use?

**Design:**
- **Questions:** the same 17,918 as the ARC and SciQ checks (ARC train and validation 4,239; SciQ
  13,679).
- **Format:** question and lettered options through the chat template, thinking off. "Reply with only
  the letter of the correct option." Greedy decoding, at most 32 tokens. SciQ options shuffled in a
  fixed order per question, because the dataset lists the correct answer last.
- **Runs:** 5 plain runs plus a calibration run, and 5 runs of each loop (per-pass KV), interleaved.

| candidate | n | plain | loop | Δ pp | 95% CI (pp) | Holm p | confirmed |
|---|---:|---:|---:|---:|---|---:|---|
| gated block, g = 0.5, L14–17 | 17918 | 94.78 | 94.86 | +0.08 | [−0.06, +0.23] | 0.60 | no |
| block ×2, L12–15 | 17918 | 94.78 | 94.80 | +0.02 | [−0.13, +0.18] | 0.82 | no |

**Per task (exploratory):**
- **Gated loop:** ARC +0.28 (p = 0.10), SciQ +0.02.
- **Block ×2:** ARC +0.12, SciQ −0.01.

**Checks:**
- **Plain runs look like noise.** Each against the others: within ±0.1 pp.
- **Answers are extractable.** A letter is found in 99.1–99.4% of replies; loops are marginally
  higher.
- **Power:** the design detects 0.24 pp.

**Reading:**
- **In chat, the model is far more accurate:** 94.8%, against 72.5% (ARC) and 90.1% (SciQ) by
  likelihood scoring.
- **The loop's gain does not carry over,** even as a share of errors. The upper bound of +0.23 pp is
  at most 4.4% of the 5.2% error rate, against the 5–8% removed under likelihood scoring.
- **The loop improves how the model scores whole answer texts,** which is how likelihood evals rank
  options. It does not improve which option the model picks when it reads them, which is how the
  model is used.
- **This matches the thinking pilots.** ARC was at ceiling with thinking, and on GPQA the loop
  reasoned for longer without scoring higher.
- **Not a length-normalisation artifact** (post hoc, from the same data). Under plain `acc` instead of
  `acc_norm`, the likelihood gains remain:

| test | gated loop | block ×2 | p |
|---|---:|---:|---:|
| ARC | +1.52 pp | +2.13 pp | ≤ 7·10⁻¹² |
| SciQ | +0.48 pp | +0.47 pp | 2·10⁻⁷ |

  The loop really does raise the likelihood of the correct answer text.
- **Letter-format likelihood shows no gain either** (from earlier data): MMLU in exploration and
  MMLU-Pro in the reasoning check score option letters, and neither gains. So the effect appears
  only when whole answer texts are scored.

## Sarvam-30B replication (amendment 9)

**Setup (the user's choices):**
- **Model:** `sarvamai/sarvam-30b` in BF16, the weights Sarvam Lens read. 19 layers, 128 experts
  top-6 plus a shared expert, grouped-query attention, on vLLM's Bailing-MoE blocks.
- **Weights:** Sarvam publishes it in FP32 (128.7 GB), which did not fit the disk. It was fetched and
  converted shard by shard to BF16 (64.3 GB). The router stays FP32, as vLLM keeps it, so the loaded
  model is identical to loading the FP32 checkpoint in BF16.
- **Loop code:** ported to the 30B's architecture; tested bit-exact, below.
- **Windows,** chosen at the same relative depth as the 105B's candidates and before Sarvam Lens's
  concept band (L13–16):

| loop | 30B window | from 105B window |
|---|---|---|
| gated block, g = 0.5 | L8–10 | L14–17 |
| block ×2 | L7–9 | L12–15 |

**Smoke test,** in ΔNLL per token on 12,097 tokens:
- **Bit-exact where it should be:** the plain model run twice, block K=1 and gate 0 all give 0.0000.
  The loop plumbing reproduces the plain model exactly on the new architecture.
- **Harm grows with passes,** as on the 105B: block ×2 +0.033, gated +0.002, ×4 +0.253.
- **The 30B in BF16 is deterministic.** Identical runs give identical log-probs and identical answers.
  So the 105B's 8–12% run-to-run noise came from its NVFP4 kernels, not from vLLM itself.

### Family A: ARC + SciQ by likelihood (pre-registered, 17,918 questions)

**Runs:** 3 plain runs (identical to each other), 2 of each loop.

| candidate | plain | loop | Δ pp | 95% CI (pp) | Holm p | confirmed gain |
|---|---:|---:|---:|---|---:|---|
| gated block, g = 0.5, L8–10 | 78.30 | 74.47 | **−3.82** | [−4.21, −3.44] | ≈ 10⁻⁸⁵ | no: a large loss |
| block ×2, L7–9 | 78.30 | 70.02 | **−8.27** | [−8.77, −7.81] | ≈ 10⁻²⁵⁰ | no: a large loss |

- **Every split is negative** for both loops: ARC-Easy −5 to −11, ARC-Challenge −2 to −6, SciQ −3 to
  −9 pp.
- **The loops really ran.** Each looped run made 572 looped calls at the right window, changing 1,247
  (gated) and 2,040 (×2) answers.
- **The 105B's science-QA gain does not replicate on the 30B; it reverses.**

**Possible reasons** (untested):
- **Depth:** the 30B has 19 layers, so a 3-layer window is 16% of the network, against 12.5% on the
  105B.
- **Distance to the concept band:** the 30B's windows end 3 layers before the band (L13); the 105B's
  ended about 7 layers before its band (L24).
- **Precision:** the 30B ran in BF16, the 105B in NVFP4. One untested idea is that an extra pass
  smooths quantisation error. The FP8 30B build could test it.

### Family B rerun: chat format with the thinking fix (amendment 10)

**Validity: passed.** The plain model scored 92.2%, with a letter found in 100% of replies.

| candidate | runs | plain | loop | Δ pp | 95% CI (pp) | Holm p | confirmed |
|---|---:|---:|---:|---:|---|---:|---|
| gated block, g = 0.5, L8–10 (per-pass KV) | 4 | 92.21 | 92.44 | +0.23 | [+0.01, +0.46] | 0.098 | no |
| block ×2, L7–9 (per-pass KV) | 3 | 92.21 | 91.95 | −0.26 | [−0.51, +0.00] | 0.098 | no |

**Per task (exploratory):**
- **Gated loop:** ARC +0.57 (p = 0.026), SciQ +0.12.
- **Block ×2:** ARC −0.26, SciQ −0.26.

**Gate deviation:** block ×2's first run was skipped. It failed a graph-mode exactness check whose
pass mark came from the old prompt format; see the note to amendment 10. Its other 3 runs are kept,
because the answer letter comes from the exact prefill.

**Reading:**
- **The 30B's large likelihood losses (−3.8 and −8.3 pp) do not show in chat.** There the loops move
  accuracy by about a quarter of a point either way.
- **This mirrors the 105B,** whose likelihood gain also vanished in chat.
- **Across two models and two directions,** untrained looping changes how the model scores answer
  texts, not which answer it gives.

### Family B, first attempt: chat format (void, measurement failure)

**Why it is void:** Sarvam-30B's chat template does not switch thinking off reliably. It appends
`<|nothink|>`, which the model ignores.
- Every reply opened a `<think>` block and was cut at the 32-token limit.
- The plain model scored 16.2%, below chance, with a letter found in only 62% of replies.
- The apparent loop "gains" (+2.2 and +2.7 pp) only track how often a letter appears in truncated
  thinking.

**No conclusion is drawn** (see the note to amendment 9).

**The fix is in place for a rerun:** an empty `<think></think>` is pre-filled when thinking is off,
as the 105B's template does. Tests pass.

**CUDA graphs worked on the 30B,** including the graph-mode exactness checks: 37.5 matching tokens
for plain and 30.4 for the gated loop, against a 22.5 pass mark. The failure is in the prompt format,
not the engine.

## Reasoning check (amendment 3): 13,646 multiple-choice reasoning questions

**Design:**
- **Questions:** no run had scored them: MuSR (756), AGIEval LSAT-AR/LR/RC (1,009), MMLU-Pro minus
  its questions taken from MMLU (5,222), AGIEval AQuA-RAT + SAT-Math (474), MathQA (2,985) and
  ANLI r1–r3 (3,200).
- **Runs:** 2 plain runs, plus a calibration run, and 2 runs of each candidate's per-pass-KV version,
  interleaved.

| candidate | n | plain | candidate | Δ pp | 95% CI (pp) | Holm p | confirmed gain |
|---|---:|---:|---:|---:|---|---:|---|
| gated block, g = 0.5, L14–17 | 13646 | 49.85 | 50.16 | +0.32 | [−0.17, +0.79] | 0.20 | no |
| block ×2, L12–15 | 13646 | 49.85 | 48.90 | **−0.95** | [−1.47, −0.46] | 0.0004 | no (a significant loss) |

Per task (exploratory, uncorrected):
- **Gated loop:** MathQA +1.41 (p = 0.013), ANLI +1.14 (p = 0.016), MMLU-Pro −0.94 (p = 0.010); the
  rest are within noise.
- **Block ×2:** ANLI **−3.80** (p = 7·10⁻¹⁴). The rest are within noise.
- **Calibration:** the plain runs against each other are ±0.09 pp, and the first-after-load run
  +0.17 pp, all noise.
- **Power:** the design detects a true 0.75 pp effect 80% of the time.

## Generative check (amendment 4): 2,250 generated answers, exact per-pass KV

**Design:** GSM8K-Platinum (1,209, zero-shot chain of thought), MATH-500 (500, 4-shot) and IFEval
(541). Greedy decoding, chat template with thinking off, at most 1,024 new tokens. Each loop pass has
its own KV cache, so decoding is the looped model exactly. The GPU gate passed: cached and recomputed
decoding agreed as well as the plain model agrees with itself.

| candidate | n | plain | candidate | Δ pp | 95% CI (pp) | Holm p | confirmed gain |
|---|---:|---:|---:|---:|---|---:|---|
| gated block, g = 0.5, L14–17 | 2250 | 86.29 | 85.24 | **−1.04** | [−1.91, −0.20] | 0.039 | no (a significant loss) |
| block ×2, L12–15 | 2250 | 86.29 | 85.58 | −0.71 | [−1.58, +0.16] | 0.10 | no |

Per task (exploratory):
- **Gated loop:** GSM8K-Platinum −1.45 (p = 0.010); MATH-500 −0.90 and IFEval −0.28, both within
  noise.
- **Block ×2:** MATH-500 −2.30 (p = 0.050); GSM8K −0.17 and IFEval −0.46, both within noise.
- **Plain scores:** GSM8K-Platinum 88.9%, MATH-500 77.6%, IFEval 88.4%.
- **Power:** the design detects a true 1.35 pp effect 80% of the time.

**What the two checks say:** the ARC gain does not carry over to other reasoning or to generation.
On generation, where the loop runs at every token, both loops are slightly worse, consistent with
small per-token errors accumulating. Block ×2's large ANLI loss and the gated loop's GSM8K loss are
the clearest costs.

## Thinking-mode ARC pilot (amendment 5)

**Question:** would ARC's +2 pp survive with thinking on, the way the model card runs the model?

**Design:** 50 ARC-Challenge test questions; chat template with thinking on; greedy decoding; up to
7,168 new tokens.

| arm | accuracy | finished thinking | answered | tokens per question | time |
|---|---:|---:|---:|---:|---:|
| plain | **50/50 (100%)** | 100% | 100% | 729 | 7.0 min |
| block ×2, L12–15 (per-pass KV) | not run | | | | |

**What happened:**
- **A first attempt crashed before evaluating anything.** The planner asserted when a launch has only
  2 arms. That cost about $0.09. It is fixed, with a regression test.
- **The rerun needed a reboot.** The model loaded cold, so the budget guard stopped before the looped
  arm to stay within the approved total.

**What it says:**
- **With thinking on, ARC-Challenge is at or near ceiling** for this model: 50/50, all within budget,
  about 730 tokens each.
- **The no-thinking ARC gain can hardly show here.** Errors would have to be rare and the loop would
  have to fix a large share of them. A full thinking test on the 1,418 unseen ARC-Challenge questions
  would be badly placed to detect a +2 pp effect.
- **A harder thinking benchmark is the better test** of the loop with thinking on, but that is a new
  hypothesis: ARC is the only family where the loop helped.
- **Cost if run anyway:** about 1.0M generated tokens per run. With eager decoding at about 1,000
  tokens/s, that is about 17–20 min per run, so 2 rounds plus calibration would cost about $4.4
  including a cold load. Decode-only CUDA graphs (the graph mode, built and tested off-GPU) would cut
  this.

## GPQA-Diamond thinking pilot and CUDA-graph validation (amendment 6)

**Why GPQA-Diamond:** of the benchmarks where Sarvam trails on its model card, it is the one with the
largest gap (78.2 NVFP4 against 88.7) that this setup can score. The pilot used its first 30
questions, with thinking on, greedy decoding, and up to 15,360 new tokens. Both arms decoded from CUDA
graphs captured with their own config active.

| arm | accuracy | finished thinking | tokens per question | time |
|---|---:|---:|---:|---:|
| plain | 22/30 (73%) | 27/30 | 7,463 | 8.4 min |
| block ×2, L12–15 (per-pass KV) | 18/30 (60%) | 24/30 | 7,693 | 9.6 min |

**What it shows** (descriptive: 30 questions cannot test a hypothesis):
- **On the 23 questions both arms finished, they score the same: 18 correct each.**
- **The loop lost only by running out of budget.** It hit the token limit 4 times where plain did not,
  and plain once where the loop did not. The disagreements were 5 plain-only correct against 1
  looped-only correct.
- **This is the opposite of the trained looped models,** which think less with loops (Dory2.0 −44%,
  GLM-5.4 −10–14%). The untrained loop makes some traces longer, and it does not reason better on the
  questions it finishes.
- **So untrained looping does not close Sarvam's GPQA gap.** A full test (198 questions, 2–3 runs per
  arm, a larger thinking budget to remove truncation) would cost an estimated $5–8. Given this pilot,
  the likely outcome is no gain or a small loss.

**CUDA-graph validation:**
- **Works with the loop on vLLM 0.33.** It captured full decode graphs for 15 batch sizes in 4 s
  (0.25 GB).
- **Exact enough.** Graph-mode cached decoding against eager recomputation agrees for 19.6 (plain)
  and 19.0 (loop) of 48 tokens, at the level of eager per-pass decoding (20–24). Both checks passed.
- **Same answers, 4.4× faster.** ARC-Challenge thinking, 50 questions: 50/50 again, in 1.6 min
  against 7.0 min eager.
- **Graph mode should be the default for any further generation work.** It needs one config per
  launch, which costs about 2 min of reload and capture per arm.

## Expert routing and per-pass diagnostics (probe)

**What the probe measured:**
- **Prompts:** 32 general text sequences, plus 60 BBH prompts (6 from each exploration BBH task).
- **Configs:** the untrained block loop (block ×2 and ×3 at L14–17, and ×2 in the concept band
  L24–27), compared with the plain model and a plain repeat, which measures engine noise.

**Your "different experts on each loop" requirement works.** On the repeat pass, a large share of
each token's 8 experts change, far beyond engine noise:

| layer | text | BBH | engine noise |
|---|---:|---:|---:|
| L14 (first in the block) | 58% | 56% | 5–6% |
| L15 | 43% | 50% | 5–7% |
| L16 | 33% | 40% | 6–8% |
| L17 (last in the block) | 24% | 28% | 6–8% |
| block average | 39% | 43.5% | |
| concept band L24–27, average | 28% | 29% | 7–11% |

- **Almost no token keeps the same 8 experts:** 0.1–5% at L14–17. Over two passes a token uses about
  12.5 distinct experts at L14, out of a possible 8–16; three passes give about 14.
- **Layers after the block see changed routing too:** at L18–28 it moves about 13–21% from the plain model
  with ×2, and 18–32% with ×3, against 5–11% noise.

**Why the plain repeat hurts.** These are the per-pass diagnostics of the block output (L14–17, BBH
prompts):

| pass | effective rank | step (relative to the stream) | cos with the previous update |
|---|---:|---:|---:|
| block input | 209 | | |
| pass 1 (the normal pass) | 338 | 1.61 | |
| pass 2 (repeat) | 356 | 0.53 | +0.54 |
| pass 3 | 368 | 0.35 | +0.87 |

- **The repeat is a large move:** about half the stream's size.
- **It points largely the same way as the first pass**, and pass 3 almost exactly the same way again.
  So the repeat pushes the stream further along a direction the later layers were not trained to
  receive. That matches the accuracy pattern: ×3 is far worse than ×2, and scaling the repeat down
  (damped or gated) removes most of the harm.
- **Effective rank rises with each pass**, so the representation is not collapsing. The problem is
  where it moves, not lost information.
- **The text prompts show the same pattern:** step 0.53, cos +0.60 on pass 2 and +0.89 on pass 3.
  The concept band moves less per pass (step 0.48) but more in the same direction (cos +0.71 to
  +0.78), and it was the worst place to loop.

The probe ran neither held-out candidate: it measured the plain block loop at L14–17 and L24–27, not
the gated loop or the loop at L12–15.

## Spend

| stage | meter at end |
|---|---:|
| overnight: exploration, held-out test, probe | ~$10.13 (the meter showed $9.71; the 14-minute probe and shutdown ran unmetered) |
| ARC check | $10.74 |
| reasoning + generative checks | $14.34 |
| thinking pilot (with the failed first attempt and a cold reboot) | $15.16, plus a 5-minute poweroff grace |
| GPQA-Diamond pilot and CUDA-graph validation (cold reboot) | $16.35, plus a 5-minute poweroff grace |
| SciQ check (cold reboot) | $17.45, plus a 5-minute poweroff grace |
| chat-format check (cold reboot) | $18.50, plus a 5-minute poweroff grace |
| Sarvam-30B study (own meter: download, FP32→BF16 conversion, checks) | $2.89, plus a 5-minute poweroff grace |
| Sarvam-30B chat-format rerun (own meter, cold reboot) | $1.19, plus a 5-minute poweroff grace |

- **Total:** about **$23.6**: about $19.1 for the 105B work, $3.05 for the Sarvam-30B study and $1.35 for its chat-format rerun (approved at about $3 and $1.3). It is ±$0.2 until the Nebius bill confirms it.
- **The VM is stopped** (Nebius shows `STOPPED`, public IP released).
- **Still billing:** the 200 GiB boot disk, about **$0.47/day**, while it exists. It holds the model,
  the full setup and every raw result, so a restart needs no re-download. Nothing has been deleted.

## What this means

- **Untrained looping trades ability; it does not add it.** Across the pre-registered tests outside
  the exploration set:
  - **Science QA scored by likelihood:** confirmed gains. ARC +2 pp, SciQ +0.5 to +0.8 pp, both
    about 5–8% fewer errors.
  - **Held-out mix:** no change.
  - **Reasoning MC:** no change for the gated loop, −0.95 pp for block ×2.
  - **Generation:** −0.7 to −1.0 pp.
- **The gain is tied to the evaluation format.** The same science questions answered in chat show no
  gain (+0.02 to +0.08 pp, against a detectable 0.24). With thinking on, ARC is at ceiling, and on
  GPQA the loop reasons for longer without scoring higher. The loop changes how the model scores
  whole answer texts, not which answer it gives.
- **The mechanism fits the literature.** An untrained repeat overshoots: pass 2 moves the stream by
  about half its size, in roughly the same direction as pass 1. GLM-5.4 reports the same norm
  blow-up when converting layers, and Dory2.0, GLM-5.4, Inkling 2 Mini, LoopCoder-v2 and Closing the
  Loop all get their gains from training, with gated updates and two passes doing most of the work.
- **The noise floor matters more than the effect sizes.** Identical runs of this engine disagree on
  8–12% of answers. Replicates, interleaving and a null control separated a real 2 pp effect from
  noise; single-run comparisons would not have.

## How two released looped models do it: Dory2.0 4B and GLM-5.4

Sources: NVIDIA's Dory2.0 page (2026-12-22), Z.ai's GLM-5.4 post (2026-11-23), and vLLM's GLM-5.4
day-0 notes.

| | Dory2.0 4B (NVIDIA) | GLM-5.4 (Z.ai, ~750B) | This Sarvam run |
|---|---|---|---|
| Where it loops | 24-layer middle block (14 in, 14 out), 1–4 loops per request | 28 middle layers of GLM-5, 2 passes | 4 layers (L14–17 or L12–15), 2 passes |
| How it was made | Trained looped: 3.5T tokens at 1 loop, then 3.5T with mixed loop counts | Continued training of the pre-trained GLM-5 base | No training |
| Update between passes | Re-adds the input block's output each loop, then a learned per-token, per-channel step toward the block's output | Learned per-token gates per pass; small in pass 1, open in pass 2 | Fixed: full repeat, or a fixed gate g = 0.5 |
| Knows which pass it is on | Yes: loop conditioning (pass i of k), zero-initialised | Through its per-pass gates | No |
| KV cache | One per loop by default; sharing the last loop's costs about 1.4 points | Pass 2 reuses pass 1's selected KV, plus its own 128-token window | One per pass (`perpass`) |
| Reported effect | 13-benchmark average 43.3 → 55.0 (2 loops) → 58.6 (4) | Gains largest on math, science and long context | ARC +2 pp; no overall gain; BBH −1 pp |
| Thinking tokens | 44% fewer at 4 loops | 10–14% fewer | Not measured yet (thinking pilot) |

What carries over to Sarvam:
- **Both gain from training, which is the missing ingredient here.** GLM-5.4 is the closest template:
  it converts a pre-trained MoE into a looped model with continued training.
- **GLM-5.4 found the failure this run measured.** Naively repeating converted layers blows up
  activation norms, so downstream layers receive out-of-range inputs. The probe here showed the same
  overshoot (pass-2 step 0.53, pass-3 cosine +0.87). Their fix is learned per-token gates; the fixed
  gate g = 0.5 used here is a crude untrained version.
- **Two passes give most of the gain** (Dory2.0), matching LoopCoder-v2, Closing the Loop, and ×3
  hurting here.
- **Per-pass KV is the safe default.** Dory2.0 uses it by default and loses accuracy even after
  training when sharing. vLLM serves GLM-5.4's second pass as weight-sharing layer slots with their
  own KV, the same structure as the per-pass copies built here.
- **Cheap next steps they suggest:**
  - zero-initialised loop conditioning and gates, trained like Dory2.0's mixed phase;
  - self-speculative decoding: draft with the plain model, verify with the loop. Dory2.0 reports up
    to 1.78× faster decoding.

## Possible next steps

1. **Train the loop instead of testing it frozen**, which is what every released looped model does.
   Copy Dory2.0 and GLM-5.4 at small scale: zero-initialised per-pass gates and loop conditioning,
   then a short mixed-loop-count training run, on a small open MoE against a matched loop-off
   control. This is the training pilot proposed earlier.
2. **If thinking-mode results are wanted,** use the decode-only CUDA-graph mode, now validated on the
   GPU and 4.4× faster. The GPQA-Diamond pilot already suggests that the untrained loop lengthens
   thinking without improving it.
3. **Map the science-QA effect further** (SciQ, done: confirmed). OpenBookQA or MMLU's science
   subjects in the same format, with replicates, would show where it stops.
4. **Delete the VM and disk** when the work is done, to stop the ~$0.47/day. The disk holds every
   raw result: copy anything wanted first. The analysed tables are already local.
