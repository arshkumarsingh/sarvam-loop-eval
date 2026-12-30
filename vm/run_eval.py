#!/usr/bin/env python
"""Single-process eval driver for training-free looping on Sarvam-105B-1711 (NVFP4).

1. Loads the model once with vLLM, in this process, in eager mode, so the loop config
   can be switched between evaluations without reloading 65 GB of weights.
2. Smoke test: checks the patch is live, K=1 reproduces the baseline, router pinning fires,
   and prints a few greedy generations. Aborts on any failure before money is spent on evals.
3. Measures prefill throughput (baseline and looped) and plans what fits the budget.
4. Runs lm-eval loglikelihood tasks for each loop config in priority order, saving
   per-sample results after every task so an interrupted run resumes where it stopped.

Usage (on the VM, inside the venv):
    python vm/run_eval.py --model ~/models/sarvam-105b-1711 --out results --budget-usd 25
"""

from __future__ import annotations

import os

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")  # model lives in this process
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import random  # noqa: E402
import re  # noqa: E402
import statistics  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from pathlib import Path  # noqa: E402

import sarvam_loop  # noqa: E402
from sarvam_loop import core  # noqa: E402
from sarvam_loop.core import BASELINE, LoopConfig  # noqa: E402

# Paper recipe for MoE: mid-4 window at depth fraction ~0.5 (layers 14-17 of 32),
# layer-mode, K=2-stage Runge-Kutta with beta=0.5, cache=first, routing pinned.
DEFAULT = LoopConfig(enabled=True, start=14, end=17, k=2, beta=0.5, strategy="rk", cache="first", pin_routing=True)

# Block looping, the main question: layers 14-17 run in full, then their output goes back
# into layer 14 and the block runs again (14,15,16,17,14,15,16,17). The router runs on
# every pass, so each pass can choose different experts. No damping: B(B(x)).
BLOCK = LoopConfig(enabled=True, mode="block", start=14, end=17, k=2, strategy="naive",
                   cache="lastiter", pin_routing=False)

# Sarvam-30B candidates (amendment 9). Defined before CONFIGS, which lists them.
C2_30 = LoopConfig(enabled=True, mode="block", start=7, end=9, k=2, strategy="naive",
                   cache="lastiter", pin_routing=False)
C1_30 = C2_30.with_(start=8, end=10, strategy="anchor", gate=0.5)
# The loop config used by the throughput and fast-path checks: the 105B's layer-mode default,
# or, on Sarvam-30B (Bailing-MoE blocks, where layer mode is not supported), its block loop.
REF_LOOP = {"active": None}

CONFIGS = [  # priority order: the budget guard drops configs from the end
    BASELINE,
    BLOCK,
    # Null control: the patched path with K=1 computes exactly the plain model, so its
    # difference from the baseline is the engine's own run-to-run noise on real questions
    # (0.34 nats/token per-token noise in the smoke test). Read every other row against it.
    DEFAULT.with_(k=1),
    BLOCK.with_(k=3),  # three passes through the block
    BLOCK.with_(strategy="rk", beta=0.5),  # the same two passes, damped like the paper's RK step
    # Inkling 2 Mini-style: every pass restarts from the block's input plus a gated message
    # from the previous pass, B(x0 + g*(y_prev - x0)). Inkling learns its gate (closed at
    # the start of training); untrained, it is fixed. Two points of the trend from g=0
    # (plain model) to g=1 (the naive loop).
    BLOCK.with_(strategy="anchor", k=3, gate=0.25),
    BLOCK.with_(strategy="anchor", k=2, gate=0.5),
    # The concept band. Sarvam Lens's logit-lens run on this model reads nothing before L22
    # (depth 0.71); the concept appears at L24 and stays readable to L29 (peak L27), then
    # L30-31 translate into the output language. All blocks above sit before that band;
    # these loop the band itself, with the same 4 layers of compute as the main block.
    BLOCK.with_(start=24, end=27),
    BLOCK.with_(strategy="rk", beta=0.5, start=24, end=27),
    # Wider block, 8 layers = 25% of depth from ~0.38: the span public block-looped MoE
    # releases use (e.g. Qwen4-35B-A3B loop L16..23 of 40, OLMoE L6..9 of 16).
    BLOCK.with_(start=12, end=19),
    BLOCK.with_(start=12, end=15),  # block earlier
    BLOCK.with_(start=16, end=19),  # block later
    # The two held-out candidates with one KV cache per pass (amendment 4): identical scores
    # on prefill-only tasks, and exact decoding for the generative check. Need --loop-copies.
    BLOCK.with_(strategy="anchor", k=2, gate=0.5, cache="perpass"),
    BLOCK.with_(start=12, end=15, cache="perpass"),
    # Sarvam-30B (19 layers; amendment 9): the two candidates at the same relative depth as on the
    # 105B (L14-17 and L12-15 of 32), both before the Sarvam Lens concept band (L13-16).
    C1_30, C2_30, C1_30.with_(cache="perpass"), C2_30.with_(cache="perpass"),
    # Layer mode (each layer loops on itself, routing pinned): the first run, for comparison.
    DEFAULT,
    DEFAULT.with_(strategy="naive"),  # same compute, no damping: the paper says this hurts
    DEFAULT.with_(start=12, end=15),  # window centre at depth ~0.44
    DEFAULT.with_(start=16, end=19),  # window centre at depth ~0.56
    DEFAULT.with_(pin_routing=False),  # routing-thrash ablation
    DEFAULT.with_(k=3),
]

# Multi-step reasoning: BIG-Bench Hard in its Open LLM Leaderboard v2 form (3-shot,
# multiple choice, no chain of thought). Without written-out steps, the chaining has to
# happen inside one forward pass, which is where extra latent depth could show up.
# Tracking and logical deduction come with 3, 5 and 7 objects, giving a chain-length axis.
BBH_REASONING = [
    "leaderboard_bbh_tracking_shuffled_objects_three_objects",
    "leaderboard_bbh_tracking_shuffled_objects_five_objects",
    "leaderboard_bbh_tracking_shuffled_objects_seven_objects",
    "leaderboard_bbh_logical_deduction_three_objects",
    "leaderboard_bbh_logical_deduction_five_objects",
    "leaderboard_bbh_logical_deduction_seven_objects",
    "leaderboard_bbh_web_of_lies",
    "leaderboard_bbh_boolean_expressions",
    "leaderboard_bbh_navigate",
    "leaderboard_bbh_formal_fallacies",
]
# Held out: the other 14 multiple-choice leaderboard BBH tasks. Together with ARC-Easy, PIQA and
# WinoGrande (the "holdout" preset) they are never used to choose a config, so a config picked
# on the tasks above can be confirmed or refuted on questions it was not selected on.
BBH_HOLDOUT = [f"leaderboard_bbh_{t}" for t in (
    "causal_judgement", "date_understanding", "disambiguation_qa", "geometric_shapes", "hyperbaton",
    "movie_recommendation", "object_counting", "penguins_in_a_table", "reasoning_about_colored_objects",
    "ruin_names", "salient_translation_error_detection", "snarks", "sports_understanding",
    "temporal_sequences")]
# ARC check (PREREGISTRATION.md, amendment 2): the ARC train and validation splits, which no
# earlier run scored. lm-eval has no tasks for them, so they are defined in vm/tasks/.
ARC_FRESH = ["arc_easy_train", "arc_easy_val", "arc_challenge_train", "arc_challenge_val"]
TASKS_DIR = Path(__file__).resolve().parent / "tasks"
# SciQ check (amendment 7): SciQ in ARC's format, no supporting passage; all splits are unseen.
SCIQ_FRESH = ["sciq_q_test", "sciq_q_val", "sciq_q_train"]
# Chat-format check (amendment 8): the same ARC and SciQ questions, answered with a letter through
# the chat template (thinking off), as instruct models are usually tested.
CHAT_MC = {"arc_chat": ["arc_easy_train_chat", "arc_easy_val_chat", "arc_challenge_train_chat",
                        "arc_challenge_val_chat"],
           "sciq_chat": ["sciq_test_chat", "sciq_val_chat", "sciq_train_chat"]}
CHAT_MAX_TOKENS = 32  # a letter, or a short sentence around it
# Reasoning check (PREREGISTRATION.md, amendment 3): multiple-choice reasoning sets no earlier
# run scored. Scored by loglikelihood only: block looping has no per-pass KV cache for decoding.
REASONING_CHECK = {
    "musr": ["leaderboard_musr_murder_mysteries", "leaderboard_musr_object_placements",
             "leaderboard_musr_team_allocation"],
    "agieval_lsat": ["agieval_lsat_ar", "agieval_lsat_lr", "agieval_lsat_rc"],
    "agieval_math": ["agieval_aqua_rat", "agieval_sat_math"],
    "anli": ["anli_r1", "anli_r2", "anli_r3"],
}
# Result groups made of several lm-eval tasks; any other group name is one lm-eval task.
TASK_GROUPS = {"bbh_reasoning": BBH_REASONING, "bbh_holdout": BBH_HOLDOUT, **REASONING_CHECK, **CHAT_MC}


def lm_tasks(group: str) -> list[str]:
    return TASK_GROUPS.get(group, [group])


# (result group, per-task limit). All are loglikelihood tasks, so decode never runs.
# Order matters: if money runs out inside a config, the earlier groups are already done.
PRESETS = {
    "quick": [("mmlu", 40), ("bbh_reasoning", 100), ("gpqa_main_zeroshot", None), ("arc_challenge", None),
              ("commonsense_qa", None), ("openbookqa", None), ("medmcqa", 1000), ("wikitext", None)],
    "full": [("mmlu", None), ("bbh_reasoning", None), ("gpqa_main_zeroshot", None), ("arc_challenge", None),
             ("commonsense_qa", None), ("openbookqa", None), ("medmcqa", None), ("wikitext", None)],
    "holdout": [("bbh_holdout", None), ("arc_easy", None), ("piqa", None), ("winogrande", None)],
    "arc_check": [(t, None) for t in ARC_FRESH],
    "sciq_check": [(t, None) for t in SCIQ_FRESH],
    "chat_check": [("arc_chat", None), ("sciq_chat", None)],
    # Sarvam-30B replication (amendment 9): ARC's unseen splits and all of SciQ, by likelihood.
    "replication30": [(t, None) for t in ARC_FRESH + SCIQ_FRESH],
    "reasoning_check": [("musr", None), ("agieval_lsat", None), ("mmlu_pro_fresh", None), ("agieval_math", None),
                        ("mathqa", None), ("anli", None)],
    # Generative check (amendment 4): greedy, chat template with thinking off. Needs the
    # loop's per-pass KV copies (--loop-copies) so decoding is the looped model exactly.
    "generative": [("gsm8k_platinum_cot_zeroshot", None), ("minerva_math500", None), ("ifeval", None)],
}
# Both checks in one launch: one model load and one calibration run instead of two. Each
# arm scores the reasoning sets, then generates; the analysis keeps the two families apart.
PRESETS["checks"] = PRESETS["reasoning_check"] + PRESETS["generative"]
# Thinking-mode ARC (amendment 5): the model reasons before answering, as the model card runs
# it. A pilot on 50 test-split questions measures thinking length, accuracy and truncation.
PRESETS["arc_thinking_pilot"] = [("arc_challenge_thinking", 50)]
# Amendment 6: GPQA-Diamond with thinking (30-question pilot), plus the ARC thinking pilot again,
# run one config per launch with CUDA-graph decoding.
PRESETS["thinking_pilots"] = [("gpqa_diamond_thinking", 30), ("arc_challenge_thinking", 50)]
PRESETS["gpqa_thinking_pilot"] = [("gpqa_diamond_thinking", 30)]  # when only GPQA fits the budget
THINKING = {"arc_challenge_thinking", "gpqa_diamond_thinking"}
GENERATIVE = {"gsm8k_platinum_cot_zeroshot", "minerva_math500", "ifeval", *THINKING, *CHAT_MC}
FEWSHOT_MULTITURN = {"minerva_math500"}  # its 4 worked examples go in as chat turns
GEN_MAX_TOKENS = 1024
THINK_MAX_TOKENS = 7168  # with --max-len 8192: prompt + thinking + answer
THINK_PROMPT_ROOM = 1024  # a larger --max-len gives the extra room to thinking
# Rough prefilled tokens (millions) per group, without prefix caching. Only used for the
# first plan; after the baseline finishes, its measured wall time replaces these.
# BBH: 10 tasks x ~3.8 options x ~650-token 3-shot prompts.
PRIOR_MTOK = {("mmlu", 40): 1.0, ("mmlu", None): 6.2, ("medmcqa", 1000): 0.32, ("medmcqa", None): 1.34,
              ("bbh_reasoning", 100): 2.5, ("bbh_reasoning", None): 6.2,
              "gpqa_main_zeroshot": 0.41, "arc_challenge": 0.23, "commonsense_qa": 0.23,
              "openbookqa": 0.06, "wikitext": 0.33,
              ("bbh_holdout", None): 8.0, "arc_easy": 0.4, "piqa": 0.25, "winogrande": 0.15,
              "arc_easy_train": 0.38, "arc_easy_val": 0.1, "arc_challenge_train": 0.22, "arc_challenge_val": 0.06,
              "sciq_q_test": 0.05, "sciq_q_val": 0.05, "sciq_q_train": 0.6,
              "arc_chat": 0.6, "sciq_chat": 1.6,
              # measured on the VM with the Sarvam tokenizer (prompt tokens x options)
              "musr": 2.03, "agieval_lsat": 1.80, "agieval_math": 0.22, "mathqa": 0.76, "anli": 1.0,
              "mmlu_pro_fresh": 1.2,  # one-token answers: one prefill per question
              # decode-dominated; rough prefill-equivalents until the baseline's time is known
              "gsm8k_platinum_cot_zeroshot": 2.5, "minerva_math500": 2.5, "ifeval": 1.5,
              ("arc_challenge_thinking", 50): 1.0, ("gpqa_diamond_thinking", 30): 2.0}
OVERHEAD = 1.35  # lm-eval bookkeeping, tokenization, logprob extraction

SMOKE_VERSION = 3  # bump when the checks change, so an older passing report is not reused
SMOKE_SEQS = 32  # each one is all SMOKE_TEXTS in a shuffled order
SMOKE_TEXTS = [
    "The Indian Constitution came into effect on 26 January 1950, a date now celebrated as Republic Day.",
    "Photosynthesis converts light energy into chemical energy stored in glucose, releasing oxygen.",
    "भारत की राजधानी नई दिल्ली है और यह देश के उत्तरी भाग में स्थित है।",
    "The derivative of sin(x) is cos(x), and the integral of 1/x is the natural logarithm of |x| plus C.",
    "Water boils at 100 degrees Celsius at sea level, but at lower temperatures at high altitude.",
    "def fibonacci(n):\n    if n < 2:\n        return n\n    return fibonacci(n - 1) + fibonacci(n - 2)\n",
    "தமிழ் உலகின் பழமையான மொழிகளில் ஒன்றாகும்.",
    "In 1969, Neil Armstrong became the first person to walk on the Moon during the Apollo 11 mission.",
    "Question: Which gas makes up most of Earth's atmosphere?\nA. Oxygen\nB. Nitrogen\nC. Argon\nD. Carbon dioxide\nAnswer: B",
    "The mitochondria is often called the powerhouse of the cell because it produces most of its ATP.",
    "A prime number has exactly two distinct positive divisors: one and itself. The first few are 2, 3, 5, 7, 11.",
    "মহাত্মা গান্ধী ভারতের স্বাধীনতা আন্দোলনের একজন প্রধান নেতা ছিলেন।",
    "Supply and demand determine prices in a market economy; when supply falls and demand holds, prices rise.",
    "The Pythagorean theorem states that in a right triangle, a squared plus b squared equals c squared.",
    "Mount Everest, on the border of Nepal and China, is the highest mountain above sea level on Earth.",
    "To make tea, boil water, add tea leaves, let it steep for a few minutes, then strain and add milk.",
]
GEN_PROMPTS = ["The capital of India is", "भारत की सबसे लंबी नदी", "def is_prime(n):"]


# ------------------------------------------------------------------ budget helpers

def uptime_hours(path: str = "/proc/uptime") -> float:
    try:
        return float(Path(path).read_text().split()[0]) / 3600.0
    except (OSError, ValueError, IndexError):
        return 0.0


def boot_id(path: str = "/proc/sys/kernel/random/boot_id") -> str:
    try:
        return Path(path).read_text().strip()
    except OSError:
        return ""


def metered_hours(meter_dir: Path | None, current_boot: str, current_uptime_h: float) -> float:
    """Running hours over every boot: this boot's uptime plus the last uptime that
    vm/bootstrap.sh recorded for each earlier boot. A preemptible VM reboots after each
    preemption, which resets uptime; the meter keeps the total."""
    hours = current_uptime_h
    if meter_dir is not None and meter_dir.is_dir():
        for f in meter_dir.iterdir():
            if f.name.startswith(".") or f.name == current_boot:
                continue
            try:
                hours += float(f.read_text().split()[0]) / 3600.0
            except (OSError, ValueError, IndexError):
                pass
    return hours


class Budget:
    def __init__(self, budget: float, rate: float, reserve: float, offset: float,
                 meter_dir: Path | None = None) -> None:
        self.budget, self.rate, self.reserve, self.offset = budget, rate, reserve, offset
        self.meter_dir = meter_dir

    def hours(self) -> float:
        return metered_hours(self.meter_dir, boot_id(), uptime_hours())

    def spent(self) -> float:
        return self.hours() * self.rate + self.offset

    def left(self) -> float:
        return self.budget - self.reserve - self.spent()

    def fits(self, hours: float) -> bool:
        return hours * self.rate <= self.left()

    def line(self) -> str:
        return f"spent≈${self.spent():.2f} of ${self.budget:.2f} (reserve ${self.reserve:.2f}, rate ${self.rate:.2f}/h)"


# ------------------------------------------------------------- lm-eval LM adapter

MAX_FAST_OPTIONS = 128  # vLLM 0.33 caps logprob_token_ids at 128 ids per request


def plan_one_token(seqs: list[tuple[list[int], int]]) -> tuple[dict[tuple, list[tuple[int, int]]], list[int]]:
    """Find scored sequences that can share one prefill.

    `seqs` holds (token ids, number of continuation tokens). A sequence whose continuation
    is a single token needs only logP(last token | everything before it). Sequences with
    the same prefix are the answer options of one question, so one prefill of that prefix
    scores all of them. Returns ({prefix: [(index, option token), ...]}, slow indices).
    A lone sequence gains nothing and stays on the reference path.
    """
    groups: dict[tuple, list[tuple[int, int]]] = {}
    slow: list[int] = []
    for i, (ids, n_cont) in enumerate(seqs):
        if n_cont == 1 and len(ids) >= 2:
            groups.setdefault(tuple(ids[:-1]), []).append((i, ids[-1]))
        else:
            slow.append(i)
    fast = {}
    for prefix, members in groups.items():
        if len(members) >= 2 and len({t for _, t in members}) <= MAX_FAST_OPTIONS:
            fast[prefix] = members
        else:
            slow.extend(i for i, _ in members)
    return fast, sorted(slow)


def make_adapter(llm, max_len: int, fast_path: bool = True):
    from lm_eval.api.model import LM
    from vllm import SamplingParams

    class VLLMLoglik(LM):
        """Loglikelihood-only lm-eval model on top of an existing vllm.LLM."""

        def __init__(self) -> None:
            super().__init__()
            self.llm = llm
            self.tok = llm.get_tokenizer()
            self.max_len = max_len
            # vLLM requires prompt + requested output tokens <= max_model_len, and every
            # request here asks for max_tokens=1, so a prompt may use max_len - 1 tokens.
            self.max_prompt = max_len - 1
            bos = getattr(self.tok, "bos_token_id", None)
            self.prefix_id = bos if bos is not None else self.tok.eos_token_id
            self.sp = self._params(prompt_logprobs=1)
            self.fast_enabled = fast_path
            self.fast_disabled_reason = None if fast_path else "disabled by --no-fast-path"
            self.stats = {"fast_prompts": 0, "fast_requests": 0, "slow_requests": 0,
                          "gen_requests": 0, "gen_tokens": 0}

        @staticmethod
        def _params(**kw):
            try:
                return SamplingParams(max_tokens=1, temperature=0.0, detokenize=False, **kw)
            except TypeError:
                return SamplingParams(max_tokens=1, temperature=0.0, **kw)

        def disable_fast(self, reason: str) -> None:
            if self.fast_enabled:
                print(f"[scoring] one-token fast path disabled: {reason}", flush=True)
            self.fast_enabled, self.fast_disabled_reason = False, reason

        def encode(self, text: str) -> list[int]:
            return self.tok.encode(text, add_special_tokens=False)

        def encode_pair(self, context: str, continuation: str) -> tuple[list[int], list[int]]:
            n = len(context) - len(context.rstrip())  # move trailing spaces to the continuation
            if n:
                continuation, context = context[-n:] + continuation, context[:-n]
            whole = self.encode(context + continuation)
            ctx = self.encode(context)
            cont = whole[len(ctx):]
            if not cont:
                cont = self.encode(continuation)
            return [self.prefix_id] + ctx, cont

        def score(self, seqs: list[tuple[list[int], int]], use_tqdm: bool = True) -> list[tuple[float, bool]]:
            """Reference path: prefill each whole sequence, read its continuation's prompt logprobs."""
            outs = self.llm.generate([{"prompt_token_ids": ids} for ids, _ in seqs], self.sp, use_tqdm=use_tqdm)
            res = []
            for (ids, n_cont), out in zip(seqs, outs):
                plp = out.prompt_logprobs
                total, greedy = 0.0, True
                for pos in range(len(ids) - n_cont, len(ids)):
                    entry = plp[pos][ids[pos]]
                    total += entry.logprob
                    greedy = greedy and entry.rank == 1
                res.append((total, greedy))
            return res

        def score_one_token(self, groups: dict[tuple, list], use_tqdm: bool = True) -> dict[int, tuple[float, bool]]:
            """Fast path: one prefill per shared prompt; read the logprobs of every option token
            at the next position. Same position and raw logprobs as the reference path."""
            prompts = list(groups)
            params = [self._params(logprob_token_ids=sorted({t for _, t in groups[p]})) for p in prompts]
            outs = self.llm.generate([{"prompt_token_ids": list(p)} for p in prompts], params, use_tqdm=use_tqdm)
            res = {}
            for p, out in zip(prompts, outs):
                comp = out.outputs[0]
                lps = comp.logprobs[0]  # the requested token ids, plus the sampled token
                top = comp.token_ids[0]  # temperature 0: the argmax over the whole vocabulary
                for i, t in groups[p]:
                    res[i] = (lps[t].logprob, t == top)
            return res

        def score_many(self, seqs, use_tqdm: bool = True, fast: bool | None = None) -> list[tuple[float, bool]]:
            use_fast = self.fast_enabled if fast is None else fast
            results: list = [None] * len(seqs)
            slow = list(range(len(seqs)))
            if use_fast:
                groups, slow = plan_one_token(seqs)
                if groups:
                    try:
                        fast_res = self.score_one_token(groups, use_tqdm)
                    except Exception as exc:  # noqa: BLE001 - e.g. this vLLM rejects logprob_token_ids
                        self.disable_fast(f"{type(exc).__name__}: {str(exc)[:200]}")
                        slow = list(range(len(seqs)))
                    else:
                        for i, r in fast_res.items():
                            results[i] = r
                        self.stats["fast_prompts"] += len(groups)
                        self.stats["fast_requests"] += len(fast_res)
            if slow:
                for i, r in zip(slow, self.score([seqs[i] for i in slow], use_tqdm)):
                    results[i] = r
                self.stats["slow_requests"] += len(slow)
            return results

        def loglikelihood(self, requests, disable_tqdm: bool = False, fast: bool | None = None):
            seqs = []
            for req in requests:
                ctx, cont = self.encode_pair(*req.args)
                ids = (ctx + cont)[-self.max_prompt:]
                seqs.append((ids, min(len(cont), len(ids) - 1)))
            return self.score_many(seqs, use_tqdm=not disable_tqdm, fast=fast)

        def loglikelihood_rolling(self, requests, disable_tqdm: bool = False):
            # Disjoint windows with one token of context, like lm-eval's context_len=1.
            windows, owners = [], []
            span = self.max_prompt - 1  # each window is one context token plus span scored tokens
            for i, req in enumerate(requests):
                toks = self.encode(req.args[0])
                for start in range(0, len(toks), span):
                    chunk = toks[start:start + span]
                    first = self.prefix_id if start == 0 else toks[start - 1]
                    windows.append(([first] + chunk, len(chunk)))
                    owners.append(i)
            totals = [0.0] * len(requests)
            for i, (lp, _) in zip(owners, self.score(windows, use_tqdm=not disable_tqdm)):
                totals[i] += lp
            return totals

        # ---- generation, for the generative check: greedy, the model's chat template with
        # thinking off (the model card's numbers are thinking-mode, so not comparable).
        @property
        def tokenizer_name(self) -> str:
            return str(getattr(self.tok, "name_or_path", "sarvam")).replace("/", "__")

        def chat_template(self, chat_template=False):
            return getattr(self.tok, "chat_template", None)

        enable_thinking = False  # run_task turns it on for the thinking-mode tasks

        def apply_chat_template(self, chat_history, add_generation_prompt: bool = True) -> str:
            text = self.tok.apply_chat_template(chat_history, tokenize=False,
                                                add_generation_prompt=add_generation_prompt,
                                                enable_thinking=self.enable_thinking)
            # Thinking off must mean no thinking. Sarvam-105B's template pre-fills an empty
            # <think></think>; Sarvam-30B's only appends <|nothink|> to the user turn, which the
            # model does not reliably obey (amendment 9's void family B). Pre-fill it ourselves.
            if add_generation_prompt and not self.enable_thinking and not text.rstrip().endswith("</think>"):
                text += "<think></think>\n"
            return text

        def generate_until(self, requests, disable_tqdm: bool = False):
            prompts, params = [], []
            for req in requests:
                context, kw = req.args
                kw = dict(kw or {})
                until = kw.get("until") or []
                until = [until] if isinstance(until, str) else list(until)
                max_toks = int(kw.get("max_gen_toks", GEN_MAX_TOKENS))
                ids = self.encode(context)[-(self.max_len - max_toks):]
                prompts.append({"prompt_token_ids": ids})
                params.append(SamplingParams(max_tokens=max_toks, temperature=0.0, stop=until))
            outs = self.llm.generate(prompts, params, use_tqdm=not disable_tqdm)
            self.stats["gen_requests"] += len(outs)
            self.stats["gen_tokens"] += sum(len(o.outputs[0].token_ids) for o in outs)
            return [o.outputs[0].text for o in outs]

    return VLLMLoglik()


# --------------------------------------------------------------------- vLLM setup

def _is_arg_error(exc: Exception) -> bool:
    """True only for vLLM rejecting one of the optional arguments we try (raised before
    any weights load), so a retry is cheap. Anything else must propagate."""
    msg = str(exc).lower()
    arg_like = isinstance(exc, (TypeError, ValueError)) or "validation" in type(exc).__name__.lower()
    keys = ("compilation_config", "compilationconfig", "enable_chunked_prefill", "chunked prefill",
            "chunked_prefill", "unexpected keyword")
    return arg_like and any(k in msg for k in keys)


GRAPH_SIZES = [1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 160, 192, 224, 256]


def get_graph_note() -> str:
    return f"active config {core.get_active().tag}, {len(GRAPH_SIZES)} batch sizes up to {GRAPH_SIZES[-1]}"


def build_llm(args):
    from vllm import LLM

    base = dict(
        model=args.model, trust_remote_code=True, dtype="auto",
        max_model_len=args.max_len, max_num_batched_tokens=args.max_len, max_num_seqs=256,
        gpu_memory_utilization=args.gpu_util, enforce_eager=True,
        enable_prefix_caching=False,  # loop KV for a prefix must not leak across configs
        seed=1234,
    )
    # Eager + no torch.compile is required: a compiled graph freezes the loop config.
    # Chunked prefill off keeps each sequence in one prefill step, like the paper.
    if getattr(args, "graph_config", ""):
        # Graph mode: decode steps replay CUDA graphs captured while this launch's one config
        # was active (set before this call), so the loop is baked into them. Prefill and mixed
        # batches still run eagerly through the patch. No torch.compile; no fallback.
        base["enforce_eager"] = False
        extra = {"compilation_config": {"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY",
                                        "cudagraph_capture_sizes": GRAPH_SIZES},
                 "enable_chunked_prefill": False}
        llm = LLM(**base, **extra)
        print(f"[llm] built with CUDA graphs for decode ({get_graph_note()})", flush=True)
        return llm, extra
    attempts = [
        {"compilation_config": {"mode": 0}, "enable_chunked_prefill": False},
        {"compilation_config": {"level": 0}, "enable_chunked_prefill": False},
        {"compilation_config": {"mode": 0}},
        {"compilation_config": {"level": 0}},
        {},
    ]
    last: Exception | None = None
    for extra in attempts:
        try:
            llm = LLM(**base, **extra)
            print(f"[llm] built with {extra or 'vLLM defaults for compilation/chunking'}", flush=True)
            return llm, extra
        except Exception as exc:  # noqa: BLE001
            if not _is_arg_error(exc):
                raise
            print(f"[llm] vLLM rejected {extra}: {str(exc)[:200]}; retrying", flush=True)
            last = exc
    raise RuntimeError("could not construct vllm.LLM") from last


# ---------------------------------------------------------------- smoke + speed

def _token_logprobs(adapter, seqs, cfg):
    core.set_active(cfg)
    core.reset_stats()
    outs = adapter.llm.generate([{"prompt_token_ids": ids} for ids, _ in seqs], adapter.sp, use_tqdm=False)
    stats = core.reset_stats()
    lps = [[o.prompt_logprobs[p][ids[p]].logprob for p in range(1, len(ids))] for (ids, _), o in zip(seqs, outs)]
    return lps, stats


def model_type(model_dir: str) -> str:
    try:
        return json.loads((Path(model_dir) / "config.json").read_text()).get("model_type", "")
    except Exception:  # noqa: BLE001 - a hub id or a missing file: assume the 105B
        return ""


def smoke_test_30b(adapter, out_dir: Path) -> dict:
    """Sarvam-30B smoke test, block mode only (amendment 9): the loop must reproduce the plain
    model where it should (K=1, gate 0), run every pass as configured, and change the output where
    it should (naive K=4 must raise NLL beyond the engine's noise)."""
    from vllm import SamplingParams

    rng = random.Random(0)
    seqs = []
    for _ in range(SMOKE_SEQS):
        texts = SMOKE_TEXTS[:]
        rng.shuffle(texts)
        seqs.append(([adapter.prefix_id] + adapter.encode("\n\n".join(texts)), 0))
    _token_logprobs(adapter, seqs[:4], BASELINE)  # warm-up
    checks = {"baseline": BASELINE, "baseline_repeat": BASELINE, "block_k1": C2_30.with_(k=1),
              "anchor_g0": C1_30.with_(gate=0.0), "c2_naive_k2": C2_30, "c1_anchor_g05": C1_30,
              "naive_k4": C2_30.with_(k=4)}
    base_lps, base_stats = _token_logprobs(adapter, seqs, BASELINE)
    n_tok = sum(len(x) for x in base_lps)
    base_nll = -sum(sum(x) for x in base_lps) / n_tok
    flat_b = [v for x in base_lps for v in x]
    seq_nll_b = [-sum(x) / len(x) for x in base_lps]
    report: dict = {"version": SMOKE_VERSION, "model": "sarvam-30b", "tokens": n_tok, "configs": {}}
    seq_deltas = {}
    for name, cfg in checks.items():
        lps, stats = (base_lps, base_stats) if name == "baseline" else _token_logprobs(adapter, seqs, cfg)
        flat_c = [v for x in lps for v in x]
        nll = -sum(flat_c) / n_tok
        seq_deltas[name] = [-sum(x) / len(x) - b for x, b in zip(lps, seq_nll_b)]
        report["configs"][name] = {"tag": cfg.tag, "nll_per_token": nll, "delta_nll": nll - base_nll,
                                   "mean_abs_dlogprob": sum(abs(a - b) for a, b in zip(flat_b, flat_c)) / n_tok,
                                   "stats": stats}
    rep = seq_deltas["baseline_repeat"]
    se = statistics.stdev(rep) / math.sqrt(len(rep)) if len(rep) > 1 else 0.0
    c = report["configs"]
    floor = c["baseline_repeat"]["mean_abs_dlogprob"]
    report.update({"delta_nll_se": se, "noise_floor_mean_abs_dlogprob": floor})
    sp = SamplingParams(max_tokens=40, temperature=0.0)
    gen = {}
    for name in ("baseline", "c2_naive_k2"):
        core.set_active(checks[name])
        outs = adapter.llm.generate(GEN_PROMPTS, sp, use_tqdm=False)
        gen[name] = [p + o.outputs[0].text for p, o in zip(GEN_PROMPTS, outs)]
    core.set_active(BASELINE)
    report["generations"] = gen
    failures = []
    if any(math.isnan(v["nll_per_token"]) for v in c.values()):
        failures.append("NaN log-probabilities")
    if c["baseline"]["stats"]["looped_calls"] != 0:
        failures.append("baseline ran looped layers")
    same_tol = max(4 * se, 0.005)
    for name in ("block_k1", "anchor_g0"):
        v = c[name]
        if abs(v["delta_nll"]) > same_tol or v["mean_abs_dlogprob"] > max(1.5 * floor, floor + 0.005):
            failures.append(f"{name} does not reproduce the baseline: dNLL {v['delta_nll']:+.4f} (se {se:.4f})")
    for name in ("block_k1", "anchor_g0", "c2_naive_k2", "c1_anchor_g05", "naive_k4"):
        st, cfg = c[name]["stats"], checks[name]
        n_block = cfg.end - cfg.start + 1
        if st["looped_calls"] == 0 or st["layer_evals"] != cfg.k * n_block * st["looped_calls"]:
            failures.append(f"{name}: block passes did not run as configured: {st}")
    for name in ("c2_naive_k2", "c1_anchor_g05"):
        if c[name]["mean_abs_dlogprob"] < 1e-5:
            failures.append(f"{name} gives identical log-probs to the baseline")
    if c["naive_k4"]["delta_nll"] < max(4 * se, 0.01):
        failures.append(f"naive K=4 does not raise NLL beyond noise (dNLL {c['naive_k4']['delta_nll']:+.4f})")
    report["failures"], report["passed"] = failures, not failures
    print(f"\n[smoke 30b] NLL/token (baseline {base_nll:.4f}, {n_tok} tokens, dNLL se {se:.4f}, "
          f"per-token noise {floor:.4f}):")
    for name, v in c.items():
        print(f"  {name:14s} {v['tag']:32s} dNLL={v['delta_nll']:+.4f} mean|dlp|={v['mean_abs_dlogprob']:.4f}")
    for name, texts in gen.items():
        print(f"[smoke 30b] greedy generations ({name}):")
        for t in texts:
            print("   ", repr(t[:160]))
    (out_dir / "smoke.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    return report


def smoke_test(adapter, out_dir: Path) -> dict:
    from vllm import SamplingParams

    # ~32 x 360 tokens: enough tokens for mean NLL to resolve effects of a few hundredths
    # of a nat, even though single-token log-probs are noisy on this engine.
    rng = random.Random(0)
    seqs = []
    for _ in range(SMOKE_SEQS):
        texts = SMOKE_TEXTS[:]
        rng.shuffle(texts)
        seqs.append(([adapter.prefix_id] + adapter.encode("\n\n".join(texts)), 0))
    _token_logprobs(adapter, seqs[:4], BASELINE)  # warm-up: first calls may autotune kernels
    checks = {
        "baseline": BASELINE,
        "baseline_repeat": BASELINE,  # run-to-run noise floor of the engine itself
        "k1_identity": DEFAULT.with_(k=1),  # patched path, plain layer: must be exact
        "beta1_k2": DEFAULT.with_(beta=1.0),  # every iteration, pin and stash, output kept = anchor
        "default": DEFAULT,
        "naive_k2": DEFAULT.with_(strategy="naive"),
        "naive_k4": DEFAULT.with_(strategy="naive", k=4),
        "block_beta1": BLOCK.with_(strategy="rk", beta=1.0),  # both block passes, output kept = pass 1
        "block_k2": BLOCK,
        "block_k4": BLOCK.with_(k=4),  # reported, not judged
        "anchor_g0": BLOCK.with_(strategy="anchor", k=2, gate=0.0),  # every pass, message gated off
        "anchor_g025_k3": BLOCK.with_(strategy="anchor", k=3, gate=0.25),
    }
    base_lps, base_stats = _token_logprobs(adapter, seqs, BASELINE)
    n_tok = sum(len(x) for x in base_lps)
    base_nll = -sum(sum(x) for x in base_lps) / n_tok
    report: dict = {"version": SMOKE_VERSION, "tokens": n_tok, "sequences": len(seqs), "configs": {}}
    flat_b = [v for x in base_lps for v in x]
    seq_nll_b = [-sum(x) / len(x) for x in base_lps]
    seq_deltas = {}
    for name, cfg in checks.items():
        lps, stats = (base_lps, base_stats) if name == "baseline" else _token_logprobs(adapter, seqs, cfg)
        flat_c = [v for x in lps for v in x]
        nll = -sum(flat_c) / n_tok
        seq_deltas[name] = [-sum(x) / len(x) - b for x, b in zip(lps, seq_nll_b)]
        report["configs"][name] = {
            "tag": cfg.tag, "nll_per_token": nll, "delta_nll": nll - base_nll,
            "mean_abs_dlogprob": sum(abs(a - b) for a, b in zip(flat_b, flat_c)) / n_tok,
            "stats": stats,
        }
    # Standard error of a config's delta_nll, from how much the baseline differs from
    # itself across the sequences.
    rep = seq_deltas["baseline_repeat"]
    se = statistics.stdev(rep) / math.sqrt(len(rep)) if len(rep) > 1 else 0.0
    report["delta_nll_se"] = se

    gen = {}
    sp = SamplingParams(max_tokens=40, temperature=0.0)
    # In block mode a generated token's first pass reads keys the earlier tokens wrote on
    # their last pass; scoring never decodes, so this only affects these samples.
    for name in ("baseline", "default", "block_k2"):
        core.set_active(checks[name])
        outs = adapter.llm.generate(GEN_PROMPTS, sp, use_tqdm=False)
        gen[name] = [p + o.outputs[0].text for p, o in zip(GEN_PROMPTS, outs)]
    core.set_active(BASELINE)
    report["generations"] = gen

    c = report["configs"]
    failures = []
    if any(math.isnan(v["nll_per_token"]) for v in c.values()):
        failures.append("NaN log-probabilities")
    if c["baseline"]["stats"]["looped_calls"] != 0:
        failures.append("baseline ran looped layers")
    if c["default"]["stats"]["looped_calls"] == 0:
        failures.append("loop patch never ran: the forward is compiled or the plugin did not load")
    if c["default"]["mean_abs_dlogprob"] < 1e-5:
        failures.append("looped config gives identical log-probs to the baseline")
    if c["default"]["stats"]["pin_replays"] == 0:
        failures.append("router pinning never replayed: check SarvamMLAMoE.gate is called as a module")
    # This engine is not deterministic: the same baseline run twice differs per token
    # (0.34 nats mean |dlogprob| on the RTX PRO 6000 run). So "identical" means "no
    # further from the baseline than the baseline is from itself", judged on mean NLL,
    # which averages that noise out.
    floor = c["baseline_repeat"]["mean_abs_dlogprob"]
    report["noise_floor_mean_abs_dlogprob"] = floor
    same_tol = max(4 * se, 0.005)
    # K=1 and beta=1 must look like the plain model. The patch computes the anchor through
    # the block's own fused path and adds the loop's change on top, so a zero change is
    # bit-identical. beta=1 also runs every iteration, the router pin and the KV stash.
    for name in ("k1_identity", "beta1_k2"):
        v = c[name]
        if abs(v["delta_nll"]) > same_tol or v["mean_abs_dlogprob"] > max(1.5 * floor, floor + 0.005):
            failures.append(f"{name} does not reproduce the baseline: dNLL {v['delta_nll']:+.4f} "
                            f"(noise se {se:.4f}), mean |dlogprob| {v['mean_abs_dlogprob']:.4f} vs {floor:.4f}")
    b1 = c["beta1_k2"]["stats"]
    n_window = DEFAULT.end - DEFAULT.start + 1
    if b1["layer_evals"] < 2 * n_window or b1["stash_calls"] < n_window or b1["pin_replays"] < n_window:
        failures.append(f"beta=1 check did not exercise the loop plumbing: {b1}")
    # Block mode: every pass runs all window layers, and no router is pinned, so each pass
    # chooses its own experts.
    for name in ("block_beta1", "block_k2", "block_k4", "anchor_g0", "anchor_g025_k3"):
        st, cfg = c[name]["stats"], checks[name]
        n_block = cfg.end - cfg.start + 1
        if st["looped_calls"] == 0 or st["layer_evals"] != cfg.k * n_block * st["looped_calls"]:
            failures.append(f"{name}: block passes did not run as configured: {st}")
        if st["pin_records"] or st["pin_replays"]:
            failures.append(f"{name}: routing was pinned in block mode: {st}")
    for name in ("block_beta1", "anchor_g0"):
        v = c[name]
        if abs(v["delta_nll"]) > same_tol or v["mean_abs_dlogprob"] > max(1.5 * floor, floor + 0.005):
            failures.append(f"{name} does not reproduce the baseline: dNLL {v['delta_nll']:+.4f} "
                            f"(noise se {se:.4f}), mean |dlogprob| {v['mean_abs_dlogprob']:.4f} vs {floor:.4f}")
    for name in ("block_k2", "anchor_g025_k3"):
        if c[name]["mean_abs_dlogprob"] < 1e-5:
            failures.append(f"{name} gives identical log-probs to the baseline")
    # The loop must have a measurable effect: the paper finds naive looping degrades the
    # model, so naive K=4 must raise mean NLL well beyond the noise.
    if c["naive_k4"]["delta_nll"] < max(4 * se, 0.01):
        failures.append(f"naive K=4 does not raise NLL beyond noise (dNLL {c['naive_k4']['delta_nll']:+.4f}, "
                        f"se {se:.4f}): the loop may not be active")
    report["failures"] = failures
    report["passed"] = not failures

    print(f"\n[smoke] NLL/token by config (baseline {base_nll:.4f}, {n_tok} tokens, "
          f"dNLL noise se {se:.4f}, per-token noise {floor:.4f}):")
    for name, v in c.items():
        print(f"  {name:12s} {v['tag']:38s} dNLL={v['delta_nll']:+.4f} mean|dlp|={v['mean_abs_dlogprob']:.4f} stats={v['stats']}")
    for name, texts in gen.items():
        print(f"[smoke] greedy generations ({name}):")
        for t in texts:
            print("   ", repr(t[:160]))
    (out_dir / "smoke.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    return report


def measure_throughput(adapter, out_dir: Path, n: int = 48, length: int = 1000) -> dict:
    rng = random.Random(0)
    seqs = []
    for _ in range(n):
        texts = SMOKE_TEXTS[:]
        rng.shuffle(texts)
        toks = adapter.encode(" ".join(texts * 8))[:length]
        seqs.append(([adapter.prefix_id] + toks, 1))
    adapter.score(seqs[:4], use_tqdm=False)  # warm-up
    result = {}
    for name, cfg in (("baseline", BASELINE), ("default", REF_LOOP["active"] or DEFAULT)):
        core.set_active(cfg)
        t0 = time.perf_counter()
        adapter.score(seqs, use_tqdm=False)
        dt = time.perf_counter() - t0
        result[name] = sum(len(s) for s, _ in seqs) / dt
    core.set_active(BASELINE)
    result["loop_slowdown"] = result["baseline"] / result["default"]
    print(f"[speed] prefill+logprob tok/s: baseline {result['baseline']:.0f}, looped {result['default']:.0f} "
          f"(x{result['loop_slowdown']:.2f} slower)", flush=True)
    (out_dir / "throughput.json").write_text(json.dumps(result, indent=2))
    return result


# Multiple-choice prompts in lm-eval's style, with the answer options lm-eval would score.
_ABCD = [" A", " B", " C", " D"]
FAST_CHECK_ITEMS = [
    ("Question: What is 7 times 8?\nA. 54\nB. 56\nC. 58\nD. 64\nAnswer:", _ABCD),
    ("Question: Which planet is closest to the Sun?\nA. Venus\nB. Earth\nC. Mercury\nD. Mars\nAnswer:", _ABCD),
    ("Question: What is the chemical symbol for sodium?\nA. S\nB. So\nC. Sd\nD. Na\nAnswer:", _ABCD),
    ("Question: Who wrote the Indian national anthem?\nA. Rabindranath Tagore\nB. Bankim Chandra Chatterjee\n"
     "C. Sarojini Naidu\nD. Subramania Bharati\nAnswer:", _ABCD),
    ("Question: Which data structure is first-in, first-out?\nA. Stack\nB. Queue\nC. Tree\nD. Heap\nAnswer:", _ABCD),
    ("Question: What is the derivative of x^3?\nA. 3x^2\nB. x^2\nC. 3x\nD. x^3/3\nAnswer:", _ABCD),
    ("Question: Which gas do plants absorb for photosynthesis?\nA. Oxygen\nB. Nitrogen\nC. Carbon dioxide\n"
     "D. Hydrogen\nAnswer:", _ABCD),
    ("Question: How many sides does a hexagon have?\nA. Five\nB. Six\nC. Seven\nD. Eight\nAnswer:", _ABCD),
    ("Question: If all bloops are razzies and all razzies are lazzies, are all bloops lazzies?\nAnswer:", [" Yes", " No"]),
    ("Question: Sam is taller than Ana. Ana is taller than Raj. Is Raj taller than Sam?\nAnswer:", [" Yes", " No"]),
    ("not ( True and False ) is", [" True", " False"]),
    ("True and not True or False is", [" True", " False"]),
]


class _Req:
    def __init__(self, args: tuple) -> None:
        self.args = args


GEN_CHECK_PROMPTS = [
    "A train travels 180 km in 2.5 hours. What is its average speed in km per hour? Explain briefly.",
    "Write two sentences about why the sky looks blue.",
    "List three prime numbers greater than 50 and say why each is prime.",
    "If 3x + 7 = 25, what is x? Show the steps.",
    "Translate 'The library opens at nine in the morning' into French.",
    "What is the capital of Australia, and why is it not Sydney?",
    "A shop sells pens at 12 rupees each. How much do 17 pens cost?",
    "Give one advantage and one disadvantage of solar power.",
]


def gen_exactness_check(adapter, out_dir: Path, cfgs: list[LoopConfig], n_tokens: int = 48,
                        name: str = "gen_exactness.json", reference: float | None = None) -> dict:
    """Cached greedy decoding against recomputing every step from scratch (a fresh prefill of
    prompt + tokens so far, which is the looped model exactly). The plain model sets the
    engine's own agreement level; cache='perpass' should match it, a shared cache should not."""
    from vllm import SamplingParams

    prompts = [adapter.encode(adapter.apply_chat_template([{"role": "user", "content": q}]))
               for q in GEN_CHECK_PROMPTS]
    one = SamplingParams(max_tokens=1, temperature=0.0)
    report = {"n_tokens": n_tokens, "configs": {}}
    for cfg in cfgs:
        core.set_active(cfg)
        cached = [list(o.outputs[0].token_ids) for o in adapter.llm.generate(
            [{"prompt_token_ids": p} for p in prompts],
            SamplingParams(max_tokens=n_tokens, temperature=0.0, ignore_eos=True), use_tqdm=False)]
        fresh = [[] for _ in prompts]
        for _ in range(n_tokens):
            outs = adapter.llm.generate([{"prompt_token_ids": p + f} for p, f in zip(prompts, fresh)],
                                        one, use_tqdm=False)
            for f, o in zip(fresh, outs):
                f.append(o.outputs[0].token_ids[0])
        prefix = []
        for a, b in zip(cached, fresh):
            n = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
            prefix.append(n)
        report["configs"][cfg.tag] = {"same_prefix": prefix, "mean_same_prefix": sum(prefix) / len(prefix),
                                      "identical": sum(n == n_tokens for n in prefix)}
        print(f"[gen check] {cfg.tag}: cached vs recomputed decoding agree for "
              f"{sum(prefix) / len(prefix):.1f} of {n_tokens} tokens on average "
              f"({report['configs'][cfg.tag]['identical']}/{len(prompts)} identical)", flush=True)
    core.set_active(BASELINE)
    if reference is not None:  # graph mode: one config, against the eager plain model's agreement
        got = [v["mean_same_prefix"] for v in report["configs"].values()]
        report["reference"] = reference
        report["passed"] = min(got) >= 0.6 * reference
    else:
        base = report["configs"][BASELINE.tag]["mean_same_prefix"]
        pp = [v["mean_same_prefix"] for t, v in report["configs"].items() if t.endswith("_pp")]
        report["passed"] = bool(pp) and min(pp) >= 0.6 * base
    (out_dir / name).write_text(json.dumps(report, indent=2))
    return report


def fast_path_check(adapter, out_dir: Path) -> dict:
    """Score the same questions with the fast path and the reference path, under the
    baseline and the looped recipe. Keep the fast path only if they agree.

    The two paths compute the same quantity at the same position. On a deterministic
    engine they would agree to rounding; this engine also differs from itself between
    runs, so the reference is scored twice and the fast path has to sit within that
    run-to-run spread: no larger mean difference, no systematic offset, no more changed
    answers. Answers whose reference top-two gap is under 0.1 nats are near-ties and are
    left out of the answer check.
    """
    report: dict = {"configs": {}}
    if not adapter.fast_enabled:
        report.update(enabled=False, reason=adapter.fast_disabled_reason)
        return report
    reqs = [_Req((ctx, opt)) for ctx, opts in FAST_CHECK_ITEMS for opt in opts]
    sizes = [len(opts) for _, opts in FAST_CHECK_ITEMS]

    def changed_answers(ref, other):
        checked = changed = k = 0
        for size in sizes:
            r, o = [x[0] for x in ref[k:k + size]], [x[0] for x in other[k:k + size]]
            top2 = sorted(r, reverse=True)[:2]
            if top2[0] - top2[1] > 0.1:
                checked += 1
                changed += r.index(max(r)) != o.index(max(o))
            k += size
        return checked, changed

    problems = []
    for name, cfg in (("baseline", BASELINE), ("default", REF_LOOP["active"] or DEFAULT)):
        core.set_active(cfg)
        ref = adapter.loglikelihood(reqs, disable_tqdm=True, fast=False)
        ref2 = adapter.loglikelihood(reqs, disable_tqdm=True, fast=False)
        before = adapter.stats["fast_requests"]
        fast = adapter.loglikelihood(reqs, disable_tqdm=True, fast=True)
        n_fast = adapter.stats["fast_requests"] - before
        if not adapter.fast_enabled:  # vLLM rejected the request type
            break
        noise = [b[0] - a[0] for a, b in zip(ref, ref2)]
        diffs = [b[0] - a[0] for a, b in zip(ref, fast)]
        noise_se = statistics.stdev(noise) / math.sqrt(len(noise)) if len(noise) > 1 else 0.0
        checked, noise_changed = changed_answers(ref, ref2)
        _, fast_changed = changed_answers(ref, fast)
        entry = {"fast_requests": n_fast,
                 "mean_abs_diff": sum(map(abs, diffs)) / len(diffs),
                 "mean_signed_diff": sum(diffs) / len(diffs),
                 "noise_mean_abs_diff": sum(map(abs, noise)) / len(noise),
                 "noise_se": noise_se,
                 "answers_checked": checked, "answers_changed": fast_changed,
                 "noise_answers_changed": noise_changed}
        report["configs"][name] = entry
        floor = entry["noise_mean_abs_diff"]
        if n_fast == 0:
            problems.append(f"{name}: no answer option was a single token in this tokenizer")
        elif (entry["mean_abs_diff"] > max(1.5 * floor, floor + 0.02)
              or abs(entry["mean_signed_diff"]) > max(4 * noise_se, 0.02)
              or fast_changed > noise_changed + 1):
            problems.append(f"{name}: fast and reference paths disagree beyond run-to-run noise ({entry})")
    core.set_active(BASELINE)
    if adapter.fast_enabled and problems:
        adapter.disable_fast("; ".join(problems))
    report.update(enabled=adapter.fast_enabled, reason=adapter.fast_disabled_reason)
    for name, v in report["configs"].items():
        print(f"[fast path] {name}: {v}", flush=True)
    print(f"[fast path] {'ON' if adapter.fast_enabled else 'OFF'}"
          f"{'' if adapter.fast_enabled else ' (' + str(adapter.fast_disabled_reason) + ')'}", flush=True)
    (out_dir / "fast_path.json").write_text(json.dumps(report, indent=2))
    return report


# --------------------------------------------------------------------- planning

def select_configs(only: str | None, first_n: int | None = None) -> list[LoopConfig]:
    """CONFIGS in priority order (the first N), or with --only the baseline first and then
    the named arms in the order given, so arms can be interleaved. A tag may end in _rN
    to score a known config again as replicate N (same computation, its own results)."""
    pool = CONFIGS[: len(CONFIGS) if first_n is None else first_n]
    if not only:
        return pool
    known = {c.tag: c for c in CONFIGS}
    out, unknown = [BASELINE], []
    for raw in (t.strip() for t in only.split(",") if t.strip()):
        base, rep = raw, 0
        m = re.fullmatch(r"(.+)_r(\d+)", raw)
        if m and m.group(1) in known:
            base, rep = m.group(1), int(m.group(2))
        if base not in known:
            unknown.append(raw)
            continue
        cfg = known[base].with_(rep=rep)
        if cfg.tag not in {c.tag for c in out}:
            out.append(cfg)
    if unknown:
        raise ValueError(f"unknown config tags {unknown}; known: {sorted(known)}")
    return out


def config_by_tag(tag: str) -> LoopConfig:
    """The config a tag names (a CONFIGS tag, optionally with a _rN replicate suffix)."""
    known = {c.tag: c for c in CONFIGS}
    m = re.fullmatch(r"(.+)_r(\d+)", tag)
    if m and m.group(1) in known:
        return known[m.group(1)].with_(rep=int(m.group(2)))
    if tag not in known:
        raise ValueError(f"unknown config tag {tag!r}; known: {sorted(known)}")
    return known[tag]


def preset_hours(cdir: Path, groups: list[tuple[str, int | None]]) -> float:
    """Measured hours a config spent on this preset's groups (not on other presets' tasks)."""
    total = 0.0
    for task, _ in groups:
        f = cdir / f"{task}.json"
        if f.exists():
            total += json.loads(f.read_text()).get("elapsed_s", 0)
    return total / 3600


def prior_mtok(task: str, limit) -> float:
    return PRIOR_MTOK.get((task, limit), PRIOR_MTOK.get(task, 0.5))


def make_plan(preset: str, configs: list[LoopConfig], tps: dict, budget: Budget,
              out_dir: Path | None = None) -> tuple[str, list[LoopConfig], dict]:
    """Configs that fit the budget, in priority order. With out_dir, tasks a config has
    already finished cost nothing, so a resumed run plans only the work left."""
    # Only "full" falls back to "quick" (when fewer than 3 configs fit). Any other preset plans
    # what fits, also for a 2-arm launch (an earlier version asserted on that).
    candidates = [preset, "quick"] if preset == "full" else [preset]
    for p in candidates:
        groups = PRESETS[p]
        mtok = sum(prior_mtok(t, lim) for t, lim in groups)
        h_base = mtok * 1e6 / tps["baseline"] / 3600 * OVERHEAD
        h_loop = h_base * tps["loop_slowdown"]
        chosen, total = [], 0.0
        for cfg in configs:
            todo = groups if out_dir is None else [
                (t, lim) for t, lim in groups if not (out_dir / cfg.tag / f"{t}.json").exists()]
            share = sum(prior_mtok(t, lim) for t, lim in todo) / mtok if mtok else 0.0
            h = share * (h_base if not cfg.enabled else h_loop * (cfg.k / 2 if cfg.k > 2 else 1))
            if not budget.fits(total + h):
                break
            chosen.append(cfg)
            total += h
        if len(chosen) >= min(3, len(configs)) or p == candidates[-1]:
            info = {"preset": p, "est_mtok_per_config": mtok, "est_hours_baseline": h_base,
                    "est_hours_looped": h_loop, "est_hours_total": total,
                    "est_cost_total": total * budget.rate, "configs": [c.tag for c in chosen]}
            return p, chosen, info
    raise AssertionError("unreachable")


# ------------------------------------------------------------------- evaluation

def _jsonable(v):
    if isinstance(v, (int, float, str, bool)) or v is None:
        return v
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    return str(v)


def _slim(sample: dict) -> dict:
    keep = {"doc_id": sample.get("doc_id"), "doc_hash": sample.get("doc_hash")}
    if "filter" in sample:  # generative tasks log one sample per answer-extraction filter
        keep["filter"] = sample["filter"]
    resps = sample.get("resps")
    if resps and isinstance(resps[0], list) and resps[0] and isinstance(resps[0][0], str):
        text = resps[0][0]  # the generated text, for auditing; a thinking reply ends in its answer
        keep["resp"] = text if len(text) <= 1500 else text[:500] + " [...] " + text[-1000:]
    metrics = sample.get("metrics") or ["acc", "acc_norm", "word_perplexity", "byte_perplexity", "bits_per_byte"]
    for m in metrics:
        if m in sample:
            keep[m] = _jsonable(sample[m])
    return keep


_TRANSIENT = ("jsondecodeerror", "connectionerror", "connection reset", "timeout", "timed out",
              "httperror", "429", "502", "503", "504", "temporarily", "remotedisconnected")


def is_transient(exc: BaseException) -> bool:
    """Network-looking failures (mostly Hugging Face dataset downloads, which rate-limit
    anonymous clients). A gated dataset is never transient."""
    text = f"{type(exc).__name__} {exc}".lower()
    return "gated" not in text and any(k in text for k in _TRANSIENT)


def run_with_retries(fn, what: str, attempts: int = 4, base_wait_s: float = 20.0, sleep=time.sleep):
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001
            if attempt == attempts or not is_transient(exc):
                raise
            wait = base_wait_s * attempt
            print(f"[eval] {what}: transient failure ({type(exc).__name__}: {str(exc)[:120]}); "
                  f"retry {attempt}/{attempts - 1} in {wait:.0f} s", flush=True)
            sleep(wait)


def missing_tasks(tm, groups) -> list[str]:
    """lm-eval task names in `groups` that this lm-eval install does not know."""
    known = set(getattr(tm, "all_tasks", None) or [])
    if not known:  # older lm-eval without the listing: let simple_evaluate report it
        return []
    return [t for g, _ in groups for t in lm_tasks(g) if t not in known]


def run_task(lm_eval, tm, adapter, cfg: LoopConfig, task: str, limit) -> dict:
    core.set_active(cfg)
    core.reset_stats()
    scoring_before = dict(adapter.stats)
    t0 = time.time()
    extra = {}
    adapter.enable_thinking = task in THINKING
    if task in GENERATIVE:
        cap = (max(THINK_MAX_TOKENS, adapter.max_len - THINK_PROMPT_ROOM) if task in THINKING
               else CHAT_MAX_TOKENS if task in CHAT_MC else GEN_MAX_TOKENS)
        extra = {"apply_chat_template": True, "fewshot_as_multiturn": task in FEWSHOT_MULTITURN,
                 "gen_kwargs": f"max_gen_toks={cap}"}
    res = lm_eval.simple_evaluate(model=adapter, tasks=lm_tasks(task), limit=limit, log_samples=True,
                                  bootstrap_iters=1000, task_manager=tm, **extra)
    elapsed = time.time() - t0
    stats = core.reset_stats()
    core.set_active(BASELINE)
    if cfg.enabled and stats["looped_calls"] == 0:
        raise RuntimeError(f"{cfg.tag}: loop never ran during {task}")
    scoring = {k: adapter.stats[k] - scoring_before[k] for k in adapter.stats}
    return {
        "config": cfg.to_dict(), "task": task, "lm_tasks": lm_tasks(task), "limit": limit,
        "elapsed_s": elapsed, "loop_stats": stats, "scoring": scoring,
        "results": json.loads(json.dumps(res.get("results", {}), default=str)),
        "n_samples": json.loads(json.dumps(res.get("n-samples", {}), default=str)),
        "samples": {t: [_slim(s) for s in ss] for t, ss in (res.get("samples") or {}).items()},
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--preset", choices=sorted(PRESETS), default="quick")
    ap.add_argument("--configs", type=int, default=len(CONFIGS), help="use only the first N configs")
    ap.add_argument("--only", default=None,
                    help="comma-separated config tags to run (the baseline always runs); overrides --configs")
    ap.add_argument("--budget-usd", type=float, default=25.0)
    ap.add_argument("--rate", type=float, default=1.80, help="USD per VM hour")
    ap.add_argument("--reserve-usd", type=float, default=3.0, help="kept back for setup slack and teardown")
    ap.add_argument("--spent-offset-usd", type=float, default=0.0, help="spend not covered by this VM's uptime")
    ap.add_argument("--meter-dir", type=Path, default=None,
                    help="per-boot uptime records from vm/bootstrap.sh, so spend survives reboots")
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--gpu-util", type=float, default=0.85)
    ap.add_argument("--smoke-only", action="store_true")
    ap.add_argument("--graph-config", default="",
                    help="CUDA-graph decoding with this one config (a tag, e.g. baseline_r2 or "
                         "block_naive_k2_L12-15_pp_r1) fixed for the whole launch")
    ap.add_argument("--no-gen-check", action="store_true",
                    help="skip the decode-exactness check (it already passed on this code)")
    ap.add_argument("--loop-copies", default="",
                    help="per-pass KV copies of these layers, e.g. 12-17 (needed by cache='perpass')")
    ap.add_argument("--no-fast-path", action="store_true",
                    help="score one-token answers the reference way too (one prefill per option)")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    budget = Budget(args.budget_usd, args.rate, args.reserve_usd, args.spent_offset_usd, args.meter_dir)
    print(f"[budget] {budget.line()}", flush=True)

    # Check task names before paying for a 65 GB model load.
    import lm_eval
    from lm_eval.tasks import TaskManager

    tm = TaskManager(include_path=str(TASKS_DIR))  # adds the fresh ARC splits
    unknown = sorted({t for p in PRESETS.values() for t in missing_tasks(tm, p)})
    if unknown:
        print(f"[tasks] this lm-eval does not know {unknown}; upgrade lm-eval or edit PRESETS.", flush=True)
        return 4

    if args.loop_copies:  # read when the model is built
        os.environ[sarvam_loop.COPIES_ENV] = args.loop_copies
    if args.only and "_pp" in args.only and not args.loop_copies:
        print("[plan] configs with cache='perpass' (_pp) need --loop-copies", flush=True)
        return 4
    graph_cfg = None
    if args.graph_config:
        # One config per launch: CUDA graphs freeze whatever config is active when they are
        # captured, so it is set now, before the model is built, and never switched.
        try:
            graph_cfg = config_by_tag(args.graph_config)
        except ValueError as exc:
            print(f"[plan] {exc}", flush=True)
            return 4
        if graph_cfg.enabled and graph_cfg.cache != "perpass":
            print("[plan] graph mode needs a per-pass (_pp) or plain config: a shared cache "
                  "cannot decode exactly", flush=True)
            return 4
        core.set_active(graph_cfg)
    if model_type(args.model) == "sarvam_moe":  # Sarvam-30B: block-mode checks only
        REF_LOOP["active"] = C2_30
        print("[model] Sarvam-30B (sarvam_moe / Bailing-MoE blocks): 30B smoke test and checks", flush=True)
    sarvam_loop.register()  # also loaded as a vLLM plugin; registering twice is a no-op
    llm, llm_extra = build_llm(args)
    adapter = make_adapter(llm, args.max_len, fast_path=not args.no_fast_path)

    smoke_file, speed_file = out / "smoke.json", out / "throughput.json"
    old = json.loads(smoke_file.read_text()) if smoke_file.exists() else {}
    if old.get("passed") and old.get("version") == SMOKE_VERSION and speed_file.exists():
        print("[smoke] reusing earlier passing smoke test", flush=True)
        tps = json.loads(speed_file.read_text())
    else:
        report = smoke_test_30b(adapter, out) if REF_LOOP["active"] is not None else smoke_test(adapter, out)
        if not report["passed"]:
            print(f"[smoke] FAILED: {report['failures']}. Not running evals.", flush=True)
            return 2
        tps = measure_throughput(adapter, out)
    # Seconds of work, so it runs every time, also when the smoke test above was reused.
    fast_report = fast_path_check(adapter, out)
    if graph_cfg is not None and not args.no_gen_check:
        # Graph decoding against eager recomputation, for this launch's config only.
        ref = json.loads((out / "gen_exactness.json").read_text())["configs"]["baseline"]["mean_same_prefix"] \
            if (out / "gen_exactness.json").exists() else 20.0
        gen = gen_exactness_check(adapter, out, [graph_cfg], name=f"gen_exactness_graph_{graph_cfg.tag}.json",
                                  reference=ref)
        core.set_active(graph_cfg)
        if not gen["passed"]:
            print("[gen check] FAILED in graph mode. Not running evals.", flush=True)
            return 2
    elif args.loop_copies and not args.no_gen_check:
        copied = set(sarvam_loop.copy_plan()[0])
        pp = [c for c in CONFIGS if c.cache == "perpass" and set(range(c.start, c.end + 1)) <= copied]
        gen = gen_exactness_check(adapter, out, [BASELINE, *pp, *(c.with_(cache="lastiter") for c in pp)])
        if not gen["passed"]:
            print("[gen check] FAILED: per-pass decoding does not match recomputation. Not running evals.",
                  flush=True)
            return 2
    if args.smoke_only:
        return 0

    try:
        pool = [graph_cfg] if graph_cfg is not None else select_configs(args.only, args.configs)
    except ValueError as exc:
        print(f"[plan] {exc}", flush=True)
        return 4
    preset, configs, plan = make_plan(args.preset, pool, tps, budget, out)
    plan.update({"llm_extra": llm_extra, "spent_at_plan": budget.spent(), "fast_path": fast_report["enabled"]})
    (out / "plan.json").write_text(json.dumps(plan, indent=2))
    print(f"[plan] preset={preset} configs={plan['configs']}\n"
          f"[plan] est {plan['est_hours_total']:.2f} h of evals ≈ ${plan['est_cost_total']:.2f}; {budget.line()}", flush=True)
    if len(configs) < (1 if graph_cfg is not None else 2):  # a graph launch runs one config
        print("[plan] the budget left does not cover a baseline plus one looped config; stopping.", flush=True)
        return 3

    groups = PRESETS[preset]
    skip: dict[str, str] = {}
    base_hours = None
    timings = out / "timings.jsonl"
    # The plan's token priors assume one prefill per answer option, so with the fast path
    # it can drop configs that would fit. Offer every config; the guard below decides from
    # the baseline's measured time.
    for cfg in pool:
        cdir = out / cfg.tag
        cdir.mkdir(exist_ok=True)
        todo = [(t, lim) for t, lim in groups if t not in skip and not (cdir / f"{t}.json").exists()]
        if todo and base_hours is not None:
            share = len(todo) / len(groups)
            est = share * base_hours * (tps["loop_slowdown"] if cfg.enabled else 1.0) * (cfg.k / 2 if cfg.k > 2 else 1)
            if not budget.fits(est):
                print(f"[budget] stopping before {cfg.tag}: needs ≈${est * budget.rate:.2f}, {budget.line()}", flush=True)
                break
        out_of_money = False
        for task, limit in todo:
            if budget.left() <= 0:
                print(f"[budget] stopping inside {cfg.tag}: {budget.line()}", flush=True)
                out_of_money = True
                break
            print(f"\n[eval] {cfg.tag} / {task} (limit={limit}) — {budget.line()}", flush=True)
            try:
                rec = run_with_retries(lambda: run_task(lm_eval, tm, adapter, cfg, task, limit), task)
            except Exception as exc:  # noqa: BLE001
                err = {"config": cfg.tag, "task": task, "error": repr(exc), "traceback": traceback.format_exc()}
                (cdir / f"{task}.error.json").write_text(json.dumps(err, indent=2))
                print(f"[eval] {task} failed: {exc!r}", flush=True)
                if not cfg.enabled:
                    skip[task] = repr(exc)  # no baseline, so no comparison: skip everywhere
                continue
            (cdir / f"{task}.json").write_text(json.dumps(rec, ensure_ascii=False))
            with timings.open("a") as f:
                f.write(json.dumps({"config": cfg.tag, "task": task, "elapsed_s": rec["elapsed_s"],
                                    "spent": budget.spent()}) + "\n")
            print(f"[eval] done in {rec['elapsed_s'] / 60:.1f} min: {json.dumps(rec['results'])[:300]}", flush=True)
        if not cfg.enabled:
            # Measured cost of a full plain pass over this preset (also right after a resumed
            # run): only this preset's groups, or a held-out run would be priced on the full one.
            base_hours = preset_hours(cdir, groups) or base_hours
        if out_of_money:
            break
    (out / "skipped_tasks.json").write_text(json.dumps(skip, indent=2))
    print(f"\n[done] {budget.line()}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
