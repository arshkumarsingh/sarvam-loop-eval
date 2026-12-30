# Training-free looping on Sarvam-105B-1711 (NVFP4), on Nebius, for under $25

> **The results are in [REPORT.md](REPORT.md).** One effect was confirmed, and it is format-specific:
> grade-school science QA improves under likelihood scoring (ARC about +2 pp on 4,239 unseen questions,
> SciQ +0.5 to +0.8 pp on 13,679). The gain disappears when the model answers the same questions in chat,
> no other task family gained, and on Sarvam-30B the same loops make likelihood scoring worse. The rules
> for each test were written in [PREREGISTRATION.md](PREREGISTRATION.md) before the data they apply to.
> Everything together cost about $23.6.
>
> The rest of this README is the plan and the runbook. Most of it was written before the first GPU run.
> Where it and the report differ, the report is right.

The test: does the inference-time loop from *Training-Free Looped Transformers*
(Chen et al., [arXiv 2605.23872](https://www.alphaxiv.org/abs/2605.23872)) improve
[`sarvamai/sarvam-105b-1711`](https://huggingface.co/sarvamai/sarvam-105b-1711), the 65 GB NVFP4
build, without any training?

**Yes, $25 is enough.** The run fits on **one Nebius RTX PRO 6000 (96 GB, Blackwell) at $1.80/h**,
the GPU Sarvam names for this checkpoint. Expected spend is **about $6–13**. A watchdog stops the VM
when the suite finishes, and a hard time cap (default 8 h, $14.40) backs it up.

## What gets tested

Sarvam-105B is a 32-layer MoE (layer 0 dense, layers 1–31 with 128 experts, top-8 + 1 shared expert,
MLA attention, 10.3B active parameters). Two ways to loop it:

- **Block mode (the main question):** layers 14→17 run in full, then their output goes back into
  layer 14 and the block runs again: 14, 15, 16, 17, 14, 15, 16, 17. The router runs on every pass,
  so **each pass can pick different experts** (nothing is pinned). The repeat hands layer 17's
  `(hidden, residual)` straight to layer 14's fused add+RMSNorm, so the result is exactly a model with
  those layers duplicated in its stack (tested bit-for-bit on CPU in bf16). Undamped, `B(B(x))`.
- **Layer mode (the paper's recipe for MoE):** each layer loops on itself (14, 14, 15, 15, …) with its
  routing pinned to its first pass, using the damped K=2-stage Runge–Kutta step with β=0.5
  (`out = x0 + 0.75·F(x0) + 0.25·F(x½)`) and cache=first. The first run used this; it stays for comparison.

Scoring prefills each prompt in one forward with `max_tokens=1`, so the KV entries a loop pass
overwrites are never read back for scores. Block mode needs no cache-restoring pass. (In generation,
a new token's first pass reads keys the earlier tokens wrote on their last pass. That only affects the
smoke test's sample generations.)

Configs, in the order they run. If money runs short, the guard drops them from the end.

| # | config tag | question it answers |
|---|---|---|
| 0 | `baseline` | unmodified model |
| 1 | `block_naive_k2_L14-17` | **the block loop**: 14–17, then 14–17 again, free routing |
| 2 | `rk_k1_b0.5_L14-17_first_pin` | **null control**: the patched path with K=1 is exactly the plain model, so its Δ is pure engine noise |
| 3 | `block_naive_k3_L14-17` | three passes through the block |
| 4 | `block_rk_k2_b0.5_L14-17` | the same two passes, damped like the paper's RK step |
| 5 | `block_anchor_k3_g0.25_L14-17` | Inkling 2 Mini-style: each pass restarts from the block input plus ¼ of the previous pass's change, 3 passes |
| 6 | `block_anchor_k2_g0.5_L14-17` | the same with a ½ gate and 2 passes: the trend from g=0 (plain model) to g=1 (naive loop) |
| 7 | `block_naive_k2_L24-27` | the block loop in the **concept band** (Sarvam Lens: readable concepts at L24–29 on this model) |
| 8 | `block_rk_k2_b0.5_L24-27` | the damped block loop in the concept band |
| 9 | `block_naive_k2_L12-19` | a wider 8-layer block (25% of depth), the span public block-looped MoE releases use |
| 10 | `block_naive_k2_L12-15` | block earlier |
| 11 | `block_naive_k2_L16-19` | block later |
| 12 | `rk_k2_b0.5_L14-17_first_pin` | layer mode: the paper's recipe |
| 13 | `naive_k2_L14-17_first_pin` | layer mode, no damping. The paper says this hurts |
| 14 | `rk_k2_b0.5_L12-15_first_pin` | layer mode, window earlier |
| 15 | `rk_k2_b0.5_L16-19_first_pin` | layer mode, window later |
| 16 | `rk_k2_b0.5_L14-17_first_nopin` | layer mode, routing not pinned (the paper's "routing thrash") |
| 17 | `rk_k3_b0.5_L14-17_first_pin` | layer mode, more sub-steps |

**The gated configs follow Inkling 2 Mini** (Thinking Machines), a looped MoE that runs layers 6–17
three times. Each pass restarts from the same block input and reads the previous pass through a learned
gate that starts closed. Untrained, the gate is fixed: `y_p = B(x0 + g·(y_{p−1} − x0))`. g=0 is the
plain model exactly (tested bit-for-bit in bf16), and g=1 is the naive loop.

**The concept-band configs follow Sarvam Lens**, a logit-lens study of this model family. On Sarvam-105B
nothing is readable before L22 (depth 0.71); the concept appears at L24 and stays readable to L29 (peak
L27), and L30–31 translate it into the output language. Every other block here sits before that band,
where the model is still building its representation. The expert probe also covers L23–28.

Expect little from an untrained block repeat. One public block-looped MoE (Qwen4-35B-A3B, layers 16–23
run twice) reports its untrained repeat roughly level with the stock model on multiple choice, and
worse on perplexity and MATH. Its gains came after training the repeated pass.

**This engine is not deterministic.** On the RTX PRO 6000, the baseline run twice on the same 16 texts
differed by **0.34 nats per token** on average, while mean NLL moved only 0.011. That's vLLM 0.33's NVFP4
MoE path: small numeric differences flip 4-bit activations and expert choices, and the flips grow over
the layers. So:
- **The smoke test judges on mean NLL over ~12k tokens,** against the baseline-vs-baseline spread.
- **K=1 and β=1 must match the baseline within that spread,** in both modes. The patch makes them
  bit-identical to the plain model (tested on CPU in bf16). Block mode must also run every layer of
  the block on every pass, with no router pinned.
- **Naive K=4 must raise NLL beyond it.** The first GPU run gave +0.085, against 0.011 for the repeat.
- **The null control** measures the same noise on the real questions, so every Δ can be read against it.

All tasks are lm-eval loglikelihood multiple-choice tasks, in two groups that are reported separately:

- **Knowledge**, close to the paper's table: MMLU (40/subject in `quick`, all 14k in `full`),
  GPQA-main 0-shot, ARC-Challenge, CommonsenseQA, OpenBookQA, MedMCQA (1,000 in `quick`).
- **Reasoning**: 10 multi-step BIG-Bench Hard tasks in their Open LLM Leaderboard form (3-shot,
  no chain of thought), 100 questions each in `quick` and 250 in `full`. These are object tracking
  and logical deduction at 3, 5 and 7 objects, plus web of lies, boolean expressions, navigate and
  formal fallacies. With no written-out steps, the chaining has to happen inside one forward pass,
  which is where extra latent depth would show up. The 3/5/7 variants give a chain-length axis.
  RELOAD (arXiv 2611.07736) found that loops help most on this kind of task and least on knowledge
  multiple choice.

WikiText perplexity is a fluency check. The quick preset is ~7.6k paired questions per config
(~6.6k knowledge, 1k reasoning). Because every config answers the same questions, the paired test
can resolve pooled differences down to roughly ±0.5 pp overall. The reasoning group on its own
resolves about ±1.5 pp.

## Budget

This table is the pre-run estimate, and its eval row still counts 7 configs. The suite above has 18.
With the held-out test and the follow-up checks, the actual total came to about $23.6
([REPORT.md](REPORT.md), "Spend").

| step | time | cost at $1.80/h |
|---|---|---|
| boot, install vLLM 0.33.0 + lm-eval | ~15 min | $0.45 |
| download 65 GB checkpoint (datasets prefetch alongside it) | ~5–15 min | $0.30 |
| load model, smoke test, throughput probe | ~10 min | $0.30 |
| 7 configs × ~3.7M prefill tokens (`quick`, after the one-token fast path; BBH is most of it) | ~1.5–4.5 h | $2.70–8.10 |
| slack for one retry | ~1–2 h | $2–3.60 |
| **total** | **~3–7 h** | **≈ $6–13** |

The throughput row is an estimate. The driver measures real prefill speed first, then fits the plan
to what is left of its budget. That budget is the smaller of `BUDGET_USD` and the watchdog's cap
(`MAX_HOURS` × rate, $14.40 by default), so the watchdog doesn't cut a run off mid-config. If `full`
doesn't fit, it falls back to `quick`. At the slow end, the last configs get dropped. To allow more,
set the same `MAX_HOURS=10` for both `push_and_run.sh` and `watchdog.sh` ($18).

A B200 costs $8.50/h on Nebius ($25 buys ~2.9 h). It's faster per hour but leaves no slack, so I don't
recommend it. Preemptible RTX PRO 6000s start at $0.79/h, but can be reclaimed mid-run.

> **Billing trap:** shutting the VM down from inside Linux does *not* stop Nebius billing. Nebius treats it
> as a crash, reboots the VM and keeps charging. Only an API/console stop ends GPU billing, which is why
> the guard (`nebius/watchdog.sh`) runs on your machine.

## Runbook

Prerequisites: a Nebius account with GPU quota for RTX PRO 6000 (new accounts may need to request it),
the Nebius CLI installed **in WSL** (`nebius profile create`), `jq`, and an SSH key (`ssh-keygen -t ed25519`).
Optional: `export HF_TOKEN=...` with access to the gated [GPQA dataset](https://huggingface.co/datasets/Idavidrein/gpqa).
Without it, GPQA is skipped.

From WSL, in this folder:

```bash
cd nebius
./create_vm.sh        # 1 × RTX PRO 6000, 200 GiB disk. For eu-south1/uk-south2: PLATFORM=gpu-rtx6000-a ./create_vm.sh
./push_and_run.sh     # copies code, starts setup + evals in the background on the VM
./watchdog.sh         # in a second terminal: pulls results every 5 min, stops the VM when done
./delete_vm.sh        # after you have the results: removes the VM and its boot disk
```

Watch the log with `ssh user@$(cat nebius/.vm_ip) tail -f ~/sarvam-loop-eval/run.log`.

### Preemptible VM, driven through the Nebius MCP

This is the setup used when Claude runs the job with the Nebius MCP, so no Nebius CLI is needed.

- **The VM:** a preemptible `gpu-rtx6000-a` in uk-south2, the cheapest RTX PRO 6000 spot market when
  checked ($1.449/h vs $1.80 on demand). It's capped by a pricing policy at $1.80/GPU-hour, so it never
  costs more than on demand. Preemptible VMs must use `recovery_policy=FAIL` and `on_preemption=STOP`.
- **Surviving preemption:** `push_and_run.sh` installs `vm/sarvam-eval.service`, which runs
  `vm/bootstrap.sh` on every boot. A preemption sends SIGTERM, then stops the VM with its disk intact.
  The bootstrap exits without marking the run done. After a restart it reinstalls quickly, re-uses the
  downloaded model, skips finished tasks and carries on. Each preemption costs a model reload
  (~5–10 min) plus any task that was in progress.
- **Spend tracking:** spend is metered across boots. Every 30 s each boot's uptime goes to
  `results/.meter/`. The driver and the bootstrap both sum every boot at the cap price, so the
  figure is an upper bound.
- **The VM can stop itself.** On a `FAIL`-policy VM a guest poweroff leaves the VM stopped, according
  to the API docs. With `SELF_POWEROFF=1` the VM powers off 20 min after the run ends, and immediately
  at the budget cap, even if nothing on your side is running. Its disk keeps the results. Never set
  this on an on-demand VM: their default `RECOVER` policy reboots the VM and keeps billing.
- **`nebius/monitor.sh`** copies results every minute. It exits on `ALL_DONE` (exit 0) or after 3
  failed SSH polls, which may mean a preemption (exit 10). Claude then uses the MCP to stop the VM,
  or to restart it after a preemption.
- **Restart caveat:** the public IP is dynamic, so it changes after every restart. If the spot price
  rises above the cap, a preempted VM can't start again until it drops.

The first ~15 minutes after the model loads are the **smoke test**. It aborts before any eval spend
if any of these checks fails:

- the patched code path with K=1 must reproduce the baseline log-probs
- the loop must actually run, and must not be frozen out by `torch.compile`
- router pinning must fire
- there must be no NaNs

It also prints greedy generations with and without the loop, and checks the paper's expectation that
naive K=4 looping visibly degrades the model.

Runs resume: rerunning `push_and_run.sh` skips finished `(config, task)` pairs and a passed smoke test.

## Reading the results

`results/summary.md` (made by `analysis/compare.py`) has:

- **Pooled accuracy per config vs baseline**, for *all*, *knowledge* and *reasoning* separately: Δ in pp,
  a paired-bootstrap 95% CI, how many questions the loop lost/won, an exact McNemar p-value, and a Holm
  correction across configs within each scope.
- Per-group breakdown, then **reasoning by subtask**, which lists the 3/5/7-object variants side by side.
- WikiText word perplexity, wall time.

A positive result is the paper recipe (#12) showing Δ > 0 with Holm p < 0.05, with perplexity about flat,
while the naive control (#13) is ≤ baseline. The paper and the Evolving Loop Programs replication saw
gains on knowledge tasks; RELOAD predicts they will show up in reasoning instead, growing with chain
length. The scope split tells those apart. The paper's MoE gains were +0.5 to +1.7 pp on models up to
Qwen3-30B-A3B. Sarvam-105B is ~3.5× larger than anything the paper tested and near ceiling on ARC and
OpenBookQA, so a smaller effect, or none, is a plausible and still useful outcome.

## How this maps to the paper, and where it deviates

- **vLLM instead of HF transformers.** vLLM writes the KV cache in place, so each loop iteration
  overwrites this layer's slots for the in-flight tokens, which then attend to the current iterate
  (same as the paper's `use_cache=False` prefill). A final attention-only stash pass rewrites the
  canonical KV. Prefix caching is off and chunked prefill is disabled where vLLM allows it, so each
  sequence is prefilled in one pass, as in the paper.
- **`cache=first` uses each layer's own input.** The paper's Algorithm 5 writes `x_a` (the window
  input) for every layer. The per-layer input is the natural layer-mode reading, and it equals the
  first-pass input for the first looped layer.
- **Routing is pinned** by replaying the router logits from the first pass (the paper says the gating
  decision is "computed once"). Config #16 measures what pinning buys.
- **Eager mode** (no CUDA graphs, no `torch.compile`) for both arms. It's slower than Sarvam's published
  throughput, but it's the same for baseline and loop. Generation runs can use CUDA graphs instead:
- **CUDA graphs for generation (`--graph-config <tag>`).** A CUDA graph freezes whatever loop config is
  active when it is captured, so a graph launch fixes one config for its whole lifetime.
  `vm/run_eval.py` sets that config before it builds the model, then asks vLLM for decode-only graphs
  (`cudagraph_mode="FULL_DECODE_ONLY"`, 15 batch sizes up to 256, still no `torch.compile`). Prefill and
  mixed batches keep running eagerly through the patch. A looped config has to use per-pass KV (the
  `_pp` tags, with `--loop-copies`), because a shared cache cannot decode exactly. Unless
  `--no-gen-check` is given, each launch first compares graph decoding with eager recomputation
  (`results/gen_exactness_graph_<tag>.json`) and stops if that fails. The GPQA-Diamond thinking pilot
  and the Sarvam-30B chat-format checks ran this way. `vm/run30.sh` has the 30B launches. The 105B
  ones were started by hand and are not in a script: through the runbook, pass the flags in
  `EVAL_EXTRA_ARGS`, for example
  `EVAL_EXTRA_ARGS="--graph-config block_naive_k2_L12-15_pp --loop-copies 12-17" ./push_and_run.sh`,
  plus the preset and limits the run needs. The validation is in REPORT.md under amendment 6: the
  same answers, 4.4× faster.
- **Loglikelihood only.** Sarvam's headline numbers are thinking-mode generation. A generative eval
  with the loop active during decode is a natural follow-up, but it costs more.
- **A small loglikelihood adapter** (`VLLMLoglik` in `vm/run_eval.py`) replaces lm-eval's own vLLM
  backend. lm-eval still supplies the tasks, prompts and metrics. Absolute scores may differ slightly
  from official lm-eval numbers, but comparisons between configs are like for like.
- **One-token answers are scored in one pass.** When every option of a question is a single token
  (" A"–" D", " Yes"/" No", " True"/" False"), the adapter prefills the question once. It then reads all
  the options' log-probs at the next position (vLLM's `logprob_token_ids`) instead of prefilling once per
  option. This is the same position and the same raw log-probs, and the answer token can't affect the
  position before it, so the scores are exact, looped arm included. Before any eval, `fast_path_check`
  scores 12 questions both ways under the baseline and the paper recipe. If the paths disagree beyond
  batch-shape noise (mean |Δ| > 0.02 or max > 0.1 nats, or a different answer on a non-tied question),
  the fast path is switched off for the run and everything uses the reference path. The same happens
  if vLLM rejects the request. Results land in `results/fast_path.json`, and each task's record counts
  which path scored its requests. `--no-fast-path` turns it off.
- **CPU tests first, then the smoke test on the GPU.** The patch is written against vLLM 0.33.0's
  `sarvam.py` (the version Sarvam tested) and checked by CPU tests with a fake block that copies vLLM's
  in-place fused add+RMSNorm, KV writes and router call. The smoke test exists to catch anything those
  fakes miss, within the first ~$1. It did: two early GPU runs failed it (`results-smoke-v1/`,
  `results-smoke-v2/`) before the fixed patch passed (`results/smoke.json`).

## Files

| path | what |
|---|---|
| `sarvam-loop-plugin/` | pip-installable vLLM plugin (package `sarvam_loop`): `core.py` (loop math, router pin), `__init__.py` (patch for `SarvamMLABlock`). The folder name has hyphens so it can never shadow the package when Python runs from the project root |
| `vm/run_eval.py` | one-process driver: load once, smoke test, throughput, plan, evals with budget guard, CUDA-graph decoding (`--graph-config`) |
| `vm/setup.sh`, `vm/bootstrap.sh` | VM install + download, then run everything and always write `results/ALL_DONE` |
| `vm/run30.sh`, `vm/fetch_bf16.py` | the Sarvam-30B replication, and the FP32→BF16 fetch its checkpoint needs |
| `vm/expert_probe.py` | which experts each pass of a looped block picks |
| `vm/tasks/` | lm-eval task files for the unseen ARC splits, SciQ, MMLU-Pro, and the chat-format and thinking checks |
| `analysis/compare.py` | paired statistics → `results/summary.md` |
| `analysis/select_candidates.py`, `analysis/holdout.py` | the pre-registered candidate rule, then the held-out confirmation test |
| `nebius/*.sh` | create VM, push + start, watchdog (results + API stop), delete, plus the monitor and launch chains for the MCP-driven flow |
| `tests/` | CPU tests: `python tests/test_loop.py`, `tests/test_driver.py`, `tests/test_compare.py`, `tests/test_probe.py`, and `bash tests/test_bootstrap.sh` |
| `REPORT.md`, `PREREGISTRATION.md` | the results, and the rules written before them |
| `results/` | every Sarvam-105B run: per-question records in one folder per config, the summary tables and check files at the top level, and the run logs |
| `results30/`, `results30chat/` | the Sarvam-30B replication and its chat-format rerun |
| `results-smoke-v1/`, `results-smoke-v2/`, `results-preemptible-attempt/`, `results-quick-partial/` | the early attempts before the main run, kept for the record |

The two `gpqa_diamond_thinking.json` files have their free-text `resp` field withheld. The model's
thinking quotes the questions, and GPQA's access terms ask that its examples not be posted in plain
text. Scores and question hashes are unchanged, and the statistics read nothing else.

The code and the writing in this repo are licensed under [Apache-2.0](LICENSE). The result files also
hold model outputs that quote benchmark questions. Those questions stay under their own datasets'
licenses.
