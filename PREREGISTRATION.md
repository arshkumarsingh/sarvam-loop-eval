# Overnight confirmation protocol (written 2026-12-28 21:54 UTC, before the restart's results were seen)

The user asked for "a bump in an eval by looping, even if one", within $11 total. With ~17 configs
and 7 task groups there are about 100 comparisons, so some will look like bumps by chance (two plain
runs of the model already differed by 2.3 pp on BBH). So configs are **chosen on the exploration
tasks** and **judged on held-out tasks** that played no part in choosing them.

## Exploration data (selection)
All task groups of the `full` preset — MMLU, BBH (10 tasks), GPQA-main, ARC-Challenge,
CommonsenseQA, OpenBookQA, MedMCQA — for every config, each compared question-by-question with the
**null control** `rk_k1_b0.5_L14-17_first_pin` (a second run of the plain model through the patch).

## Candidates (at most 3)
1. and 2. The two looped configs with the highest pooled Δ accuracy against the null control over
   all exploration questions (scope "all").
3. The looped config with the highest Δ against the null control on the reasoning scope (BBH),
   if not already chosen; otherwise the third-highest on "all".

Ties go to the lower McNemar p. The null control itself is never a candidate.

## Confirmation data (held out)
The `holdout` preset: the other 14 multiple-choice leaderboard BBH tasks (3,261 questions),
ARC-Easy (2,376), PIQA (1,838) and WinoGrande (1,267): 8,742 questions. They are scored for the
baseline, the null control and the candidates only.

## Success criterion
- **Primary:** for each candidate, pooled held-out accuracy (all 8,742 questions) against the null
  control **and** against the baseline: paired McNemar test, Holm-corrected over the candidates. A
  **confirmed bump** needs Δ > 0 with Holm p < 0.05 against **both** plain runs.
- **Secondary:** the same within the held-out reasoning scope (BBH-14) and knowledge scope
  (ARC-Easy, PIQA, WinoGrande), Holm-corrected over candidates × scopes. Reported, and labelled
  secondary.
- If nothing passes, the report says so. Exploration-set bumps are reported as unconfirmed, never as
  results.

## Budget
Hard cap on the VM: $10.60 metered (bootstrap powers the VM off at the cap). The VM is stopped
through the Nebius API when the work ends.

## Amendment 1 (2026-12-28 22:03 UTC, before any held-out result existed; after an independent review)

A power check showed the design above would almost surely find nothing even if the effect were
real. Two plain runs disagree on ~7.9% of questions, so on 8,742 held-out questions the SD of a
single-run Δ is ~0.30 pp, and the best exploration gain (~+0.4 pp, already inflated by selection)
gives z ≈ 1.3. Requiring wins against two single runs, Holm-corrected over three candidates, leaves
under 10% power. Changes, replacing the rules above where they conflict:

- **Candidates: 2.** (1) The looped config with the highest pooled Δ against the null control over
  all exploration questions. (2) The one with the highest Δ against it on reasoning (BBH), if
  different; otherwise the second-highest overall. Ties go to the lower McNemar p. Only configs
  scored on every exploration question compete.
- **Replicates, interleaved in one launch.** Arms in order: `baseline` (the first run after the
  model loads), then rounds of [`baseline_rN`, candidate 1, candidate 2] for N = 1, 2, 3, ...
  until the budget guard stops the launch. Every arm scores the same held-out questions.
- **Reference:** the mean of the plain replicates `baseline_r1, _r2, ...`. `baseline` (first
  after load) is **excluded** from the reference and reported as a calibration row. If it differs
  from the replicates, first-after-load runs are not exchangeable, and that is reported.
- **Primary test:** per question, a candidate's mean correctness over its replicates minus the
  plain replicates' mean. The question is the unit. Report the mean Δ, SE over questions, two-sided
  p and a bootstrap CI over questions. Holm over the 2 candidates. **Confirmed bump: Δ > 0 and Holm
  p < 0.05.**
- **Secondary:** the same within reasoning (BBH-14) and knowledge (ARC-Easy, PIQA, WinoGrande),
  Holm over 2 candidates × 2 scopes. Per-task rows are exploratory and uncorrected.
- **Calibration rows:** each plain replicate against the mean of the others. The report states the
  smallest effect the achieved design detects with 80% power.
- **Order and cap:** the held-out launch runs before the expert probe. The VM's metered hard cap is
  lowered to $10.30, leaving room under $11 for the disk, which bills ~$0.02/h even while the VM
  is stopped. The probe runs time-boxed, with a scheduled shutdown as a dead-man switch.

## Amendment 2: ARC check (2026-12-29 04:16 UTC, before any of its questions were scored)

**Why.** The held-out test confirmed nothing (Amendment 1's rule). After seeing its results, one lead
stood out: both candidates scored ~+1.2 pp on held-out ARC-Easy, with all 4 looped runs above all 4
plain runs. That task was picked after the fact, so this amendment tests the lead on questions no run
has scored. The user approved it on 2026-12-29 at about $1 more, for a total of about $11.1.

- **Questions:** 4,239 that no run has scored before: the ARC-Easy train (2,251) and validation
  (570) splits, and the ARC-Challenge train (1,119) and validation (299) splits. Same zero-shot
  prompt and choices as lm-eval's `arc_easy` / `arc_challenge`, scored by `acc_norm`. Earlier runs
  used only the ARC test splits (ARC-Challenge test in exploration, ARC-Easy test in held-out).
- **Candidates: unchanged.** C1 = `block_anchor_k2_g0.5_L14-17`, C2 = `block_naive_k2_L12-15`.
- **Arms, interleaved in one launch:** `baseline` (first run after the model loads, calibration
  only), then rounds of [`baseline_rN`, C1, C2] for N = 1, 2, ..., at most 8 rounds. The launch stops
  when the budget guard stops it. The guard reads only time and spend, never results.
- **Reference:** the mean of the plain replicates `baseline_r1, ...`, excluding `baseline`.
- **Primary test (the only confirmatory one):**
  - **Statistic:** per question, a candidate's mean correctness over its replicates minus the plain
    mean, pooled over all 4,239 questions.
  - **Inference:** two-sided p from the SE over questions, plus a bootstrap CI. Holm over the 2
    candidates.
  - **Confirmed ARC gain:** Δ > 0 and Holm p < 0.05 for that candidate.
- **Exploratory only:** per-split rows (ARC-Easy train/val, ARC-Challenge train/val) and calibration
  rows, each plain run against the other plain runs.
- **Whatever the outcome:** an ARC gain, if confirmed, is a gain on ARC only. It does not undo the
  held-out result (no overall gain, ~1 pp loss on BBH).
- **Cap:** VM metered hard cap $11.05, with a $0.20 reserve and a 5-minute poweroff grace. The VM is
  shut down as soon as the run ends.

## Amendment 3: reasoning check (2026-12-29 05:04 UTC, before any of its questions were scored)

**Why.** Requested by the user ("also do other reasoning heavy evals", and the evals on the model
card).

- **Questions:** multiple-choice reasoning sets that no run has scored:
  - MuSR, all 3 tasks (756);
  - AGIEval LSAT-AR/LR/RC (1,009);
  - AGIEval AQuA-RAT + SAT-Math (474);
  - MathQA (2,985);
  - ANLI r1–r3 (3,200);
  - MMLU-Pro without the questions it took from the original MMLU, which exploration scored
    (5,222; letter answers).

  Together **13,646** questions. Scored by loglikelihood, zero-shot, metric `acc_norm` where the
  task reports it (MMLU-Pro and ANLI: `acc`). LogiQA was dropped because its dataset script no
  longer loads.
- **Candidates: unchanged** (C1, C2). They run as their per-pass-KV variants (`_pp`). On
  prefill-only scoring these compute the same model, but the generative check needs them.
- **Arms:** `baseline` (calibration), then rounds of [`baseline_rN`, C1, C2] until the budget
  guard stops. The guard reads only time and spend.
- **Reference:** the mean of the plain replicates, excluding `baseline`.
- **Primary test (the only confirmatory one):** pooled over all 13,646 questions, the same
  statistic and test as amendment 2. Holm over the 2 candidates. **Confirmed reasoning gain:**
  Δ > 0 and Holm p < 0.05.
- **Exploratory only:** per-task rows and calibration rows.

## Amendment 4: generative check (2026-12-29 05:04 UTC, before any generation was scored)

**Why.** The user asked for generative evals too.

**What had to change first: block looping now has a KV cache for each pass (`cache='perpass'`).**
- A shared KV cache is lossless only for loops that converge to a fixed point (BeNice!,
  2610.31633).
- Frozen models need one cache per pass (KV Replay, 2611.19446; Good Readers, 2612.41143).
- The probe showed this loop does not converge.
- So layers 12–17 get copies. A copy shares its original's expert weights but has its own
  attention, hence its own KV cache.
- A unit test shows cached decoding equals recomputing from scratch with per-pass caches, and
  drifts with the shared cache.
- **A GPU gate runs before any eval:** on 8 prompts × 48 tokens, cached decoding must agree with
  recomputed decoding at least 60% as well as the plain model agrees with itself. If it fails,
  no generative eval runs.

**The check itself:**
- **Tasks:**
  - GSM8K-Platinum, zero-shot chain of thought (1,209; `exact_match`, flexible-extract);
  - MATH-500, 4-shot as chat turns (500; `math_verify`);
  - IFEval (541; `prompt_level_strict_acc`).

  Together **2,250** items.
- **Settings:** the model's chat template with thinking **off**, greedy decoding, at most 1,024
  new tokens.
- **Not run, with reasons:**
  - The model card's thinking-mode runs (AIME, HMMT, LiveCodeBench, outputs up to 65k tokens):
    unaffordable, and 30-problem sets cannot detect a 1–2 pp effect.
  - Code benchmarks: they need model-written code executed on the VM.
  - LLM-judged benchmarks.
- **Candidates and arms:** as amendment 3 (C1_pp, C2_pp, interleaved with plain replicates).
- **Primary test:** pooled over the 2,250 items, Holm over 2 candidates, the same statistic as
  before. **Confirmed generative gain:** Δ > 0 and Holm p < 0.05.
- **Exploratory only:** per-task rows.
- **Power:** expected to detect only effects of about 2–3 pp or more, which will be stated.
- **Spend:** amendments 3 and 4 run only after the user approves their cost. The VM's metered cap
  is set to that approval.

## Amendment 5: thinking-mode ARC pilot (2026-12-29 05:32 UTC, descriptive only)

**Why.** The user asked whether ARC can be tested with thinking on, and approved a pilot (about
$0.10).

- **No hypothesis test.** The pilot only measures what is needed to price and design a full
  thinking-mode ARC test: generated tokens per question, accuracy, how often thinking runs out of
  budget, and how often no answer can be extracted.
- **Questions:** the first 50 of the ARC-Challenge **test** split. A full test would use the unseen
  train and validation splits, so the pilot does not touch them.
- **Arms:** `baseline` (plain) and `block_naive_k2_L12-15_pp` (per-pass KV, so decoding through the
  loop is exact).
- **Settings:** chat template with thinking on, greedy decoding, at most 7,168 new tokens with an
  8,192-token context. The answer is read only after `</think>`; a reply that never closes its
  thinking scores as wrong.
- **What happens next:** any full test gets its own amendment, written before it runs, with its cost
  approved by the user.

### Note to amendments 3–4: cap raised (2026-12-29 05:39 UTC, before any looped run of the checks had finished)

At the measured speed (16.2 min per plain run), the $14.60 cap would have stopped the launch before
C2's second run. The user approved about $0.40 more so that round 2 completes: 2 plain runs and 2
runs of each candidate.

When the guard stops the launch, a follow-up launch on the same engine settings scores only the
missing run(s). Finished tasks are skipped, so its first run after loading is a candidate run,
not `baseline`. Then the thinking pilot runs.

No result of either candidate on these checks existed when this was decided.

## Amendment 6: GPQA-Diamond thinking pilot and CUDA-graph validation (2026-12-29 08:16 UTC, descriptive only)

**Why.** The user asked to test the benchmarks where Sarvam trails. Of those this setup can score,
GPQA-Diamond with thinking has the largest gap (model card: 78.2 NVFP4, best competitor 88.7). The
user approved a pilot of about $1.

- **No hypothesis test.** The pilot measures thinking length, truncation, accuracy and decode speed,
  to price a full test.
- **Questions:**
  - the first 30 of GPQA-Diamond's 198;
  - the 50-question ARC-Challenge thinking pilot (amendment 5), again, so graph-mode speed can be
    compared with the earlier eager run on the same work.
- **GPQA options:** shuffled in an order fixed by each question's text, so every run sees the same
  order.
- **Settings:** chat template with thinking on, greedy decoding, `--max-len 16384` (up to 15,360
  new tokens).
- **Arms:** `baseline_r1` (plain) and `block_naive_k2_L12-15_pp` (per-pass KV). Each runs in its own
  launch, with decode steps replayed from CUDA graphs captured while that one config was active.
- **CUDA-graph validation:** at each launch's start, the decode-exactness check compares graph-mode
  cached decoding with eager recomputation. It passes at ≥ 60% of the eager plain model's agreement
  (23.5 of 48 tokens). If it fails, that launch scores nothing. The speedup is the ARC pilot's time
  against the eager run's 7.0 minutes.
- **A full GPQA test** would get its own amendment, written before it runs, with its cost approved by
  the user.

## Amendment 7: SciQ check (2026-12-29 09:06 UTC, before any SciQ question was scored)

**Why.** The ARC gain was confirmed (amendment 2). Does it cover grade-school science QA more
broadly, or only ARC? The user approved about $1.

- **Questions:** all of SciQ, **13,679**: test 1,000, validation 1,000, train 11,679. No run has
  scored SciQ.
- **Format:** ARC's exactly. "Question: …\nAnswer:" with 4 options scored by loglikelihood, primary
  metric `acc_norm`. The supporting passage that lm-eval's own `sciq` prepends is left out, because
  it gives the answer away.
- **Candidates and engine:** the same as the ARC check. `block_anchor_k2_g0.5_L14-17` and
  `block_naive_k2_L12-15`, eager, no layer copies, `--gpu-util 0.85`, `--max-len 4096`.
- **Arms:** `baseline` (calibration), then rounds of [`baseline_rN`, C1, C2] until the budget guard
  stops. The guard reads only time and spend.
- **Primary test:** pooled over all 13,679 questions, the same statistic as amendment 2. Holm over
  the 2 candidates. **Confirmed SciQ gain:** Δ > 0 and Holm p < 0.05.
- **Exploratory only:** per-split rows and calibration rows.
- **How it will be read:**
  - Confirmed gains for both loops mean the ARC effect extends to science QA.
  - No gain means it is specific to ARC.

## Amendment 8: chat-format check (2026-12-29 09:52 UTC, before any chat-format answer was scored)

**Why.** The ARC and SciQ gains (amendments 2 and 7) were measured by likelihood scoring, as base
models and looping papers are tested. Instruct models are usually tested by letting them answer.
Does the gain survive when the model answers through its chat template? The user approved about
$1–1.5.

- **Questions:** the same ones as amendments 2 and 7: the ARC train and validation splits (4,239)
  and all of SciQ (13,679), **17,918** in all.
- **Format:**
  - question and lettered options through the chat template, thinking off;
  - "Reply with only the letter of the correct option.";
  - greedy decoding, at most 32 new tokens;
  - ARC options in the dataset's order; SciQ options shuffled in an order fixed by each question's
    text, because the dataset lists the correct answer last.
- **Scoring:** the answer letter is the leading letter, else "Answer: X", else the first standalone
  A–E. Metric `exact_match`.
- **Candidates:** C1 and C2 as their per-pass-KV variants (`_pp`, `--loop-copies 12-17`), so
  decoding is exact. Eager, `--gpu-util 0.92`, `--max-len 4096`.
- **Arms:** `baseline` (calibration), then rounds of [`baseline_rN`, C1, C2] until the budget
  guard stops.
- **Primary test:** pooled over all 17,918 questions, the same statistic as amendment 2. Holm over
  the 2 candidates. **Confirmed gain in chat format:** Δ > 0 and Holm p < 0.05.
- **Exploratory only:** ARC and SciQ separately, and how often an answer letter could be extracted.

## Amendment 9: Sarvam-30B replication (2026-12-29 10:55 UTC, before any Sarvam-30B output existed)

**Why.** The user asked to test Sarvam-30B, with CUDA graphs, taking Sarvam Lens's readings of it
into account. The choices below are the user's, answered before any code ran: scope "replicate key
findings", windows at the same relative depth, BF16 weights, and CUDA graphs where the model
decodes. Approved budget about $3.

- **Model:** `sarvamai/sarvam-30b`, BF16, the weights Sarvam Lens read.
  - 19 layers, 128 experts top-6 plus a shared expert; layer 0 dense; grouped-query attention.
  - vLLM 0.33 runs it as `SarvamMoEForCausalLM` on vLLM's Bailing-MoE blocks. The loop plugin was
    ported to them: same block forward, per-pass KV copies.
- **Sarvam Lens's readings of the 30B:**
  - nothing readable before about L11;
  - concept band L13–16 (English concept words in the top 10 for 0.89–0.99 at L14–16; refusal and
    arithmetic decided there);
  - output translation at L17–18.
- **Candidates:** the 105B's two, moved to the same relative depth. Both sit before the concept band.

| candidate | 30B window | 105B window it maps from |
|---|---|---|
| C1′ = `block_anchor_k2_g0.5_L8-10` | L8–10 | L14–17 of 32 |
| C2′ = `block_naive_k2_L7-9` | L7–9 | L12–15 of 32 |

- **Family A, likelihood:** ARC train and validation (4,239) and all of SciQ (13,679), **17,918**
  questions, scored exactly as in amendments 2 and 7. One eager launch:
  - `baseline` (calibration), then rounds of [`baseline_rN`, C1′, C2′];
  - the budget guard keeps $1.10 for family B.
- **Family B, chat format:** the same 17,918 questions answered with a letter, as in amendment 8.
  - C1′ and C2′ run as per-pass-KV variants (`_pp`, copies of L7–10).
  - One CUDA-graph launch per run, interleaved: `baseline`, then rounds of [`baseline_rN`, C1′_pp,
    C2′_pp], while the budget lasts.
  - Exactness gate: eager first (plain against per-pass against shared cache), then in graph mode on
    the first launch of each config. If the eager gate fails, family B does not run.
- **Reference:** the mean of the plain replicates, excluding `baseline`.
- **Primary tests:** for each family, pooled over its 17,918 questions, the same statistic as
  amendment 2, Holm over the 2 candidates **within the family**.
  - Family A: confirmed if Δ > 0 and Holm p < 0.05.
  - Family B: the same.
- **Prediction from the 105B:** a family A gain, and no family B gain.
- **Exploratory only:** per dataset (ARC, SciQ), calibration rows, and the 30B smoke-test numbers.
- **Cap:** $3.00 metered, on this study's own meter (`results30/.meter`).

### Note to amendment 9: family B void, measurement failure (2026-12-29 12:41 UTC, written after the data)

Family B did not measure what it was meant to.
- **The cause:** Sarvam-30B's chat template turns thinking off by appending `<|nothink|>` to the user
  message, and the model does not reliably obey it. Every plain reply began with `<think>` and was
  cut at the 32-token limit inside the thinking block. The letter extractor then read option letters
  restated in the thinking.
- **The symptoms:** the plain model scored 16.2% (chance is 25%), and only 62.3% of replies yielded
  a letter.
- **The verdict:** the pre-registered rule "confirms" a family B gain (+2.2 and +2.7 pp), but that
  difference tracks how often a letter appears in truncated thinking (loops 71–75%, plain 62%), not
  answer accuracy. **No conclusion is drawn from family B.**
- **The fix,** for any rerun: when thinking is off, the adapter pre-fills an empty `<think></think>`
  in the reply, as Sarvam-105B's own template does.
- **Unaffected:** family A, likelihood scoring, uses no chat template.

## Amendment 10: Sarvam-30B chat-format rerun (2026-12-29 12:45 UTC, before any rerun output existed)

**Why.** Amendment 9's family B was void: Sarvam-30B ignored the thinking-off switch. The user
approved a rerun with the fix, about $1.3.

- **The fix:** with thinking off, the adapter pre-fills an empty `<think></think>` after the
  generation prompt, as Sarvam-105B's template does. A unit test covers it.
- **Otherwise the same as amendment 9's family B:**
  - the same 17,918 questions, prompt and scoring;
  - C1′_pp (`block_anchor_k2_g0.5_L8-10_pp`) and C2′_pp (`block_naive_k2_L7-9_pp`), copies of
    L7–10;
  - one CUDA-graph launch per run, interleaved: `baseline`, then rounds of [`baseline_rN`, C1′_pp,
    C2′_pp], while the budget lasts.
- **Results folder:** a fresh one (`results30chat`), with its own meter, capped at $1.30. The smoke
  test and throughput from amendment 9 are reused (same model and code path).
- **Validity check, judged first:** the rerun is valid only if the plain model's accuracy is at
  least 50% (chance is 25%) and at least 95% of its replies yield an answer letter. If not, family B
  stays void.
- **Primary test, only if valid:** pooled over 17,918 questions, the same statistic as amendment 2,
  Holm over the 2 candidates. **Confirmed chat-format gain:** Δ > 0 and Holm p < 0.05.
- **Prediction:** from the 105B, no chat-format gain. From the 30B's family A, a loss is plausible.

### Note to amendment 10: validity passed; one gate deviation (2026-12-29 13:33 UTC, written after the data)

- **Validity: passed.** The plain 30B scored 92.2% in chat format, with an answer letter in 100% of
  replies (required: at least 50% and 95%).
- **What happened at the gate:** the first `block_naive_k2_L7-9_pp` launch failed its graph-mode
  exactness check (21.0 of 48 tokens, against a pass mark of 22.5) and scored nothing.
- **Why that check was wrong:** its pass mark used amendment 9's eager reference (37.5), measured
  with the old prompts that opened a thinking block. Under the fixed prompts the plain model itself
  reaches only 27.2 in graph mode. Against that same-format figure, 21.0 is 77% of plain, within the
  rule's 60%.
- **The launcher flaw:** it gates only the first launch of each config, so C2′_pp's later runs (r1–r3)
  ran without the check. They are kept: decoding barely matters here, because the answer letter is
  the first generated token and comes from the exact prefill.
- **Replicates:** the 30B in BF16 is deterministic, so C1′_pp has 4 identical runs and C2′_pp has 3.
