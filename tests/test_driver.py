"""Tests for vm/run_eval.py pieces that need no GPU: the lm-eval adapter's token
bookkeeping, the planner and the retry filter. vllm and lm_eval are faked.

Run:  python tests/test_driver.py
"""

from __future__ import annotations

import sys
import types
from collections import namedtuple
import json
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sarvam-loop-plugin"))
sys.path.insert(0, str(ROOT / "vm"))

# --- fakes for the two heavy dependencies -------------------------------------
vllm = types.ModuleType("vllm")


class SamplingParams:
    def __init__(self, **kw):
        self.kw = kw


vllm.SamplingParams = SamplingParams
lm_eval = types.ModuleType("lm_eval")
lm_eval_api = types.ModuleType("lm_eval.api")
lm_eval_model = types.ModuleType("lm_eval.api.model")


class LM:
    def __init__(self):
        self._rank = 0


lm_eval_model.LM = LM
sys.modules.update({"vllm": vllm, "lm_eval": lm_eval, "lm_eval.api": lm_eval_api, "lm_eval.api.model": lm_eval_model})

import run_eval  # noqa: E402
from sarvam_loop.core import BASELINE, LoopConfig  # noqa: E402

Logprob = namedtuple("Logprob", "logprob rank")
BOS = 2


class CharTokenizer:
    """One token per character (id = ord), so token boundaries are predictable."""

    bos_token_id = BOS
    eos_token_id = 1

    def encode(self, text, add_special_tokens=False):
        assert not add_special_tokens
        return [ord(c) for c in text]


class MergeTokenizer(CharTokenizer):
    """Like CharTokenizer, but a space plus the next character is one token, so answer
    options such as " A" or " Y" are single tokens, as in real tokenizers."""

    def encode(self, text, add_special_tokens=False):
        out, i = [], 0
        while i < len(text):
            if text[i] == " " and i + 1 < len(text):
                out.append(1000 + ord(text[i + 1]))
                i += 2
            else:
                out.append(ord(text[i]))
                i += 1
        return out


def top_token(pos: int) -> int:
    """The fake model's argmax at a position: one of the merged " A".." D" tokens."""
    return 1065 + pos % 4


def fake_lp(tid: int, pos: int) -> Logprob:
    """logP(token tid at position pos): depends only on the token and its position."""
    return Logprob(-(tid % 7) * 0.1 - pos * 0.001, 1 if tid == top_token(pos) else 3)


class FakeLLM:
    """Answers prompt-logprob requests (reference path) and logprob_token_ids requests
    (fast path) from the same fake distribution, like a real model would."""

    def __init__(self, tokenizer=None, reject_fast=False, fast_offset=0.0, max_model_len=None):
        self.seen = []
        self.max_model_len = max_model_len  # if set, enforce vLLM's prompt + max_tokens limit
        self.fast_prompts = 0
        self.tokenizer = tokenizer or CharTokenizer()
        self.reject_fast = reject_fast
        self.fast_offset = fast_offset  # > 0 makes the fast path disagree with the reference

    def get_tokenizer(self):
        return self.tokenizer

    def generate(self, prompts, sp, use_tqdm=False):
        params = sp if isinstance(sp, list) else [sp] * len(prompts)
        if self.reject_fast and any("logprob_token_ids" in p.kw for p in params):
            raise ValueError("logprob_token_ids is not supported")
        outs = []
        for p, sp_i in zip(prompts, params):
            ids = p["prompt_token_ids"]
            if self.max_model_len is not None and len(ids) + 1 > self.max_model_len:
                raise ValueError(f"The decoder prompt (length {len(ids)}) plus the number of requested "
                                 f"output tokens (at least 1) is longer than the maximum model length "
                                 f"of {self.max_model_len}.")
            self.seen.append(ids)
            if "logprob_token_ids" in sp_i.kw:
                self.fast_prompts += 1
                pos = len(ids)  # the position of the next token
                lps = {t: Logprob(fake_lp(t, pos).logprob + self.fast_offset, fake_lp(t, pos).rank)
                       for t in sp_i.kw["logprob_token_ids"]}
                comp = types.SimpleNamespace(logprobs=[lps], token_ids=[top_token(pos)])
                outs.append(types.SimpleNamespace(outputs=[comp], prompt_logprobs=None))
            else:
                plp = [None] + [{ids[i]: fake_lp(ids[i], i)} for i in range(1, len(ids))]
                outs.append(types.SimpleNamespace(prompt_logprobs=plp))
        return outs


Req = namedtuple("Req", "args")


def mc_requests(n_questions=3):
    """lm-eval-style multiple choice: one request per option, sharing the context."""
    reqs = []
    for q in range(n_questions):
        ctx = f"Question {q}: pick one\nA. x\nB. y\nC. z\nD. w\nAnswer:"
        reqs += [Req((ctx, opt)) for opt in (" A", " B", " C", " D")]
    return reqs


def test_loglikelihood_scores_only_continuation():
    llm = FakeLLM()
    ad = run_eval.make_adapter(llm, max_len=64)
    (ll, greedy), = ad.loglikelihood([Req(("Q: 2+2=", "4"))])
    ids = llm.seen[0]
    assert ids[0] == BOS and ids[-1] == ord("4") and len(ids) == 1 + len("Q: 2+2=4")
    assert abs(ll - fake_lp(ord("4"), len(ids) - 1).logprob) < 1e-12
    assert greedy == (ord("4") == top_token(len(ids) - 1))


def test_plan_one_token_grouping():
    p = [BOS, 10, 11]
    seqs = [(p + [65], 1), (p + [66], 1), (p + [67, 68], 2), ([BOS, 9, 65], 1), (p + [69], 1)]
    groups, slow = run_eval.plan_one_token(seqs)
    assert groups == {tuple(p): [(0, 65), (1, 66), (4, 69)]}
    assert slow == [2, 3]  # multi-token continuation, and a lone one-token sequence


def test_fast_path_matches_reference_and_saves_prefills():
    reqs = mc_requests(3)
    ref_llm = FakeLLM(MergeTokenizer())
    ref = run_eval.make_adapter(ref_llm, max_len=256, fast_path=False).loglikelihood(reqs)
    fast_llm = FakeLLM(MergeTokenizer())
    ad = run_eval.make_adapter(fast_llm, max_len=256)
    fast = ad.loglikelihood(reqs)
    assert fast == ref, "fast path must reproduce the reference scores exactly"
    assert sum(g for _, g in fast) == 3, "exactly one greedy option per question"
    assert len(ref_llm.seen) == 12 and len(fast_llm.seen) == 3 and fast_llm.fast_prompts == 3
    assert ad.stats == {"fast_prompts": 3, "fast_requests": 12, "slow_requests": 0,
                        "gen_requests": 0, "gen_tokens": 0}


def test_fast_path_keeps_truncation_identical():
    reqs = [Req(("y" * 300 + "Answer:", opt)) for opt in (" A", " B")]
    ref_llm = FakeLLM(MergeTokenizer(), max_model_len=32)
    ref = run_eval.make_adapter(ref_llm, max_len=32, fast_path=False).loglikelihood(reqs)
    assert all(len(ids) == 31 for ids in ref_llm.seen)  # max_len minus the one requested token
    llm = FakeLLM(MergeTokenizer(), max_model_len=32)
    fast = run_eval.make_adapter(llm, max_len=32).loglikelihood(reqs)
    assert fast == ref and len(llm.seen[0]) == 30  # prompt = the truncated sequence minus the answer


def test_fast_path_falls_back_when_rejected():
    reqs = mc_requests(2)
    ref = run_eval.make_adapter(FakeLLM(MergeTokenizer()), max_len=256, fast_path=False).loglikelihood(reqs)
    ad = run_eval.make_adapter(FakeLLM(MergeTokenizer(), reject_fast=True), max_len=256)
    assert ad.loglikelihood(reqs) == ref
    assert not ad.fast_enabled and "ValueError" in ad.fast_disabled_reason
    assert ad.stats["slow_requests"] == 8 and ad.stats["fast_requests"] == 0


def test_fast_path_check_outcomes():
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        ok = run_eval.make_adapter(FakeLLM(MergeTokenizer()), max_len=256)
        rep = run_eval.fast_path_check(ok, out)
        assert rep["enabled"] and ok.fast_enabled
        for v in rep["configs"].values():
            assert v["fast_requests"] > 0 and v["mean_abs_diff"] == 0 and v["answers_changed"] == 0
            assert v["noise_mean_abs_diff"] == 0  # the fake engine is deterministic
        assert (out / "fast_path.json").exists()

        bad = run_eval.make_adapter(FakeLLM(MergeTokenizer(), fast_offset=0.5), max_len=256)
        rep = run_eval.fast_path_check(bad, out)
        assert not rep["enabled"] and "disagree" in rep["reason"]

        unused = run_eval.make_adapter(FakeLLM(CharTokenizer()), max_len=256)  # " A" is two tokens here
        rep = run_eval.fast_path_check(unused, out)
        assert not rep["enabled"] and "single token" in rep["reason"]

        off = run_eval.make_adapter(FakeLLM(MergeTokenizer()), max_len=256, fast_path=False)
        rep = run_eval.fast_path_check(off, out)
        assert not rep["enabled"] and "--no-fast-path" in rep["reason"]


def test_trailing_space_moves_to_continuation():
    llm = FakeLLM()
    ad = run_eval.make_adapter(llm, max_len=64)
    ad.loglikelihood([Req(("Answer: ", "B"))])
    ids = llm.seen[0]
    # " B" is scored as the continuation (2 tokens), context has no trailing space
    ctx, cont = ad.encode_pair("Answer: ", "B")
    assert cont == [ord(" "), ord("B")] and ctx[-1] == ord(":")
    assert ids == ctx + cont


def test_left_truncation_keeps_continuation():
    llm = FakeLLM(max_model_len=8)
    ad = run_eval.make_adapter(llm, max_len=8)
    (ll, _), = ad.loglikelihood([Req(("x" * 50, "abc"))])
    ids = llm.seen[0]
    assert len(ids) == 7 and ids[-3:] == [ord("a"), ord("b"), ord("c")]  # room for the 1 requested token
    exp = sum(fake_lp(ids[p], p).logprob for p in range(4, 7))
    assert abs(ll - exp) < 1e-12


def test_rolling_windows_cover_every_token_once():
    # The fake engine enforces vLLM's rule that prompt + 1 requested token fits in
    # max_model_len. Windows of exactly max_len tokens broke it, and vLLM rejected the
    # whole wikitext task.
    llm = FakeLLM(max_model_len=5)
    ad = run_eval.make_adapter(llm, max_len=5)
    text = "abcdefghijk"  # 11 tokens, prompt <= 4, span 3 -> windows of 3,3,3,2
    (total,) = ad.loglikelihood_rolling([Req((text,))])
    windows = llm.seen
    assert [len(w) for w in windows] == [4, 4, 4, 3]
    assert windows[0][0] == BOS and [w[0] for w in windows[1:]] == [ord("c"), ord("f"), ord("i")]
    predicted = [t for w in windows for t in w[1:]]
    assert predicted == [ord(c) for c in text]
    exp = sum(fake_lp(w[p], p).logprob for w in windows for p in range(1, len(w)))
    assert abs(total - exp) < 1e-12


def test_retries_only_transient_failures():
    import json as _json

    calls, waits = [], []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise _json.JSONDecodeError("Expecting value", "", 0)  # Hub rate limit returns HTML
        return "ok"

    assert run_eval.run_with_retries(flaky, "mmlu", sleep=waits.append) == "ok"
    assert len(calls) == 3 and waits == [20.0, 40.0]

    def gated():
        raise RuntimeError("Dataset 'Idavidrein/gpqa' is a gated dataset on the Hub")

    try:
        run_eval.run_with_retries(gated, "gpqa", sleep=waits.append)
        raise AssertionError("gated datasets must not be retried")
    except RuntimeError:
        assert waits == [20.0, 40.0]

    def bug():
        raise KeyError("acc_norm")

    try:
        run_eval.run_with_retries(bug, "x", sleep=waits.append)
        raise AssertionError("programming errors must not be retried")
    except KeyError:
        pass


def test_no_project_folder_shadows_the_package():
    # Regression: a project-root folder named like the package (sarvam_loop/) is imported
    # as an empty namespace package by `python -` run from the root, hiding the real one.
    for name in ("sarvam_loop", "run_eval", "compare"):
        assert not (ROOT / name).is_dir(), f"{name}/ at the project root would shadow the module"


def test_metered_hours_survive_reboots():
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        meter = Path(tmp)
        (meter / "boot-1").write_text("3600.0")  # 1 h before the first preemption
        (meter / "boot-2").write_text("1800.0\n")  # 0.5 h before the second
        (meter / "boot-3").write_text("999999")  # the current boot: replaced by live uptime
        (meter / ".boot-3.123.tmp").write_text("5000")  # bootstrap's temp file: ignored
        (meter / "garbage").write_text("not a number")
        assert abs(run_eval.metered_hours(meter, "boot-3", 0.25) - 1.75) < 1e-12
        assert run_eval.metered_hours(None, "boot-3", 0.25) == 0.25
        b = run_eval.Budget(budget=10, rate=2.0, reserve=1, offset=0.5, meter_dir=meter)
        b.hours = lambda: 1.75
        assert abs(b.spent() - 4.0) < 1e-12 and abs(b.left() - 5.0) < 1e-12


def test_plan_respects_budget():
    tps = {"baseline": 5000.0, "default": 4000.0, "loop_slowdown": 1.25}
    configs = run_eval.CONFIGS
    rich = run_eval.Budget(budget=1000, rate=1.8, reserve=3, offset=0)
    preset, chosen, info = run_eval.make_plan("full", configs, tps, rich)
    assert preset == "full" and len(chosen) == len(configs)
    tight = run_eval.Budget(budget=4.0, rate=1.8, reserve=3, offset=0)
    tight.spent = lambda: 0.0
    preset, chosen, info = run_eval.make_plan("full", configs, tps, tight)
    assert preset == "quick" and chosen[0] == BASELINE and info["est_cost_total"] <= 1.0 + 1e-9


def test_plan_handles_two_arm_launches():
    # Regression: the thinking pilot (plain + one loop) hit AssertionError("unreachable").
    tps = {"baseline": 5000.0, "default": 4000.0, "loop_slowdown": 1.25}
    rich = run_eval.Budget(budget=1000, rate=1.8, reserve=3, offset=0)
    pool = run_eval.select_configs("block_naive_k2_L12-15_pp")
    assert [c.tag for c in pool] == ["baseline", "block_naive_k2_L12-15_pp"]
    preset, chosen, _ = run_eval.make_plan("arc_thinking_pilot", pool, tps, rich)
    assert preset == "arc_thinking_pilot" and chosen == pool
    broke = run_eval.Budget(budget=0.01, rate=1.8, reserve=0, offset=0)
    broke.spent = lambda: 0.0
    preset, chosen, _ = run_eval.make_plan("arc_thinking_pilot", pool, tps, broke)
    assert chosen == []  # nothing fits: the caller then stops (fewer than 2 configs)


def test_plan_counts_only_unfinished_tasks():
    # A resumed run must not price finished tasks again, or a tight cap drops configs
    # that only have a task or two left.
    tps = {"baseline": 5000.0, "default": 4000.0, "loop_slowdown": 1.25}
    configs = run_eval.CONFIGS[:4]
    b = run_eval.Budget(budget=1000, rate=1.8, reserve=0, offset=0)
    _, _, fresh = run_eval.make_plan("full", configs, tps, b, None)
    with tempfile.TemporaryDirectory() as d:
        out = Path(d)
        for cfg in configs[:3]:  # these three finished everything but GPQA
            (out / cfg.tag).mkdir()
            for t, _ in run_eval.PRESETS["full"]:
                if t != "gpqa_main_zeroshot":
                    (out / cfg.tag / f"{t}.json").write_text("{}")
        _, chosen, resumed = run_eval.make_plan("full", configs, tps, b, out)
    assert len(chosen) == 4
    assert resumed["est_hours_total"] < 0.5 * fresh["est_hours_total"]


def test_select_configs_by_tag():
    tag = run_eval.BLOCK.tag
    got = run_eval.select_configs(tag)
    assert [c.tag for c in got] == ["baseline", tag]
    assert run_eval.select_configs(None, 3) == run_eval.CONFIGS[:3]
    try:
        run_eval.select_configs("no_such_config")
    except ValueError:
        return
    raise AssertionError("accepted an unknown tag")


def test_select_configs_interleaves_replicates():
    tag = run_eval.BLOCK.tag
    null = run_eval.DEFAULT.with_(k=1).tag
    got = run_eval.select_configs(f"baseline_r1,{tag},baseline_r2,{tag}_r1,{null}")
    assert [c.tag for c in got] == ["baseline", "baseline_r1", tag, "baseline_r2", f"{tag}_r1", null]
    assert not got[1].enabled and got[4] == run_eval.BLOCK.with_(rep=1)
    try:
        run_eval.select_configs("nope_r2")
    except ValueError:
        return
    raise AssertionError("accepted an unknown replicate base")


def test_guard_prices_only_this_presets_tasks():
    with tempfile.TemporaryDirectory() as d:
        cdir = Path(d)
        for task, secs in (("mmlu", 3600), ("bbh_holdout", 360), ("arc_easy", 36)):
            (cdir / f"{task}.json").write_text(json.dumps({"elapsed_s": secs}))
        hours = run_eval.preset_hours(cdir, run_eval.PRESETS["holdout"])
    assert abs(hours - 0.11) < 1e-9  # mmlu (a full-preset task) is not counted


def test_arg_error_filter_is_narrow():
    assert run_eval._is_arg_error(TypeError("LLM.__init__() got an unexpected keyword argument 'x'"))
    assert run_eval._is_arg_error(ValueError("1 validation error for CompilationConfig mode: extra"))
    assert not run_eval._is_arg_error(ValueError("The model's max seq len is larger than the KV cache"))
    assert not run_eval._is_arg_error(RuntimeError("CUDA out of memory while loading model"))


# The leaderboard BBH subtasks as listed in lm-eval's lm_eval/tasks/leaderboard/README.md.
LEADERBOARD_BBH = {f"leaderboard_bbh_{t}" for t in (
    "boolean_expressions causal_judgement date_understanding disambiguation_qa formal_fallacies "
    "geometric_shapes hyperbaton logical_deduction_five_objects logical_deduction_seven_objects "
    "logical_deduction_three_objects movie_recommendation navigate object_counting penguins_in_a_table "
    "reasoning_about_colored_objects ruin_names salient_translation_error_detection snarks "
    "sports_understanding temporal_sequences tracking_shuffled_objects_five_objects "
    "tracking_shuffled_objects_seven_objects tracking_shuffled_objects_three_objects web_of_lies").split()}


def test_reasoning_group_definition():
    bbh = run_eval.lm_tasks("bbh_reasoning")
    assert len(bbh) == len(set(bbh)) == 10 and set(bbh) <= LEADERBOARD_BBH, set(bbh) - LEADERBOARD_BBH
    assert run_eval.lm_tasks("mmlu") == ["mmlu"]
    holdout = run_eval.lm_tasks("bbh_holdout")
    assert len(holdout) == len(set(holdout)) == 14 and set(holdout) <= LEADERBOARD_BBH, set(holdout) - LEADERBOARD_BBH
    assert not set(holdout) & set(bbh), "held-out tasks must not overlap the selection tasks"
    assert set(bbh) | set(holdout) == LEADERBOARD_BBH
    held_groups = {g for g, _ in run_eval.PRESETS["holdout"]}
    for name, preset in run_eval.PRESETS.items():
        groups = [g for g, _ in preset]
        if name not in ("holdout", "arc_check", "reasoning_check", "generative", "checks", "arc_thinking_pilot",
                        "thinking_pilots", "gpqa_thinking_pilot", "sciq_check", "chat_check", "replication30"):
            assert groups.index("bbh_reasoning") == 1, "reasoning should run right after MMLU"
            assert not held_groups & set(groups), f"preset {name} uses a held-out group"
        for g, lim in preset:
            assert (g, lim) in run_eval.PRIOR_MTOK or g in run_eval.PRIOR_MTOK, f"no cost prior for {g}"


def test_arc_check_uses_only_unscored_splits():
    # Amendment 2: the ARC check must score questions no earlier run saw. Earlier runs used
    # lm-eval's arc_easy / arc_challenge, which score the test split.
    groups = [g for g, _ in run_eval.PRESETS["arc_check"]]
    assert groups == run_eval.ARC_FRESH and len(set(groups)) == 4
    seen = {}
    for g in groups:
        f = run_eval.TASKS_DIR / f"{g}.yaml"
        fields = dict(line.split(": ", 1) for line in f.read_text().splitlines()
                      if ": " in line and not line.startswith((" ", "#")))
        assert fields["task"] == g, f"{f.name} defines {fields['task']}"
        assert fields["test_split"] in ("train", "validation"), f"{g} scores the {fields['test_split']} split"
        assert fields["dataset_path"] == "allenai/ai2_arc" and fields["output_type"] == "multiple_choice"
        seen[(fields["dataset_name"], fields["test_split"])] = g
    assert set(seen) == {(d, s) for d in ("ARC-Easy", "ARC-Challenge") for s in ("train", "validation")}
    # replication30 reuses these splits on a different model (Sarvam-30B, amendment 9).
    used_before = {g for name, preset in run_eval.PRESETS.items() if name not in ("arc_check", "replication30")
                   for g, _ in preset}
    assert not used_before & set(groups)


def test_reasoning_check_is_fresh_and_multiple_choice():
    # Amendment 3: reasoning sets no earlier preset touched, all loglikelihood multiple choice.
    groups = [g for g, _ in run_eval.PRESETS["reasoning_check"]]
    tasks = [t for g in groups for t in run_eval.lm_tasks(g)]
    assert len(tasks) == len(set(tasks)) == 13
    earlier = {t for name, preset in run_eval.PRESETS.items() if name not in ("reasoning_check", "checks")
               for g, _ in preset for t in run_eval.lm_tasks(g)}
    assert not earlier & set(tasks)
    assert not any("gpqa" in t or "bbh" in t or "math_hard" in t for t in tasks)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
    import compare
    assert set(groups) <= compare.REASONING
    # MMLU-Pro: only questions not taken from the original MMLU, which exploration scored.
    sys.path.insert(0, str(run_eval.TASKS_DIR))
    import mmlu_pro_fresh_utils as mp
    doc = {"src": "stemez-Physics", "category": "physics", "question": " Q? ", "options": ["x", "y", "z"]}
    assert mp.is_fresh(doc) and not mp.is_fresh({**doc, "src": "ori_mmlu-high_school_physics"})
    assert mp.doc_to_choice(doc) == ["A", "B", "C"]
    assert mp.doc_to_text(doc).endswith("Q?\nA. x\nB. y\nC. z\nAnswer:")


def test_generate_until_uses_chat_template_greedy_and_stops():
    class Out:
        def __init__(self, text, ids):
            self.outputs = [types.SimpleNamespace(text=text, token_ids=ids)]

    class GenTok(CharTokenizer):
        chat_template = "{fake}"
        name_or_path = "org/model"

        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True):
            assert not tokenize and add_generation_prompt and enable_thinking is False
            return "<u>" + msgs[-1]["content"] + "<a>"

    class GenLLM:
        def __init__(self):
            self.calls = []

        def get_tokenizer(self):
            return GenTok()

        def generate(self, prompts, params, use_tqdm=False):
            self.calls.append((prompts, params))
            return [Out("answer", [5, 6, 7]) for _ in prompts]

    llm = GenLLM()
    ad = run_eval.make_adapter(llm, max_len=64)
    assert ad.tokenizer_name == "org__model"
    ctx = ad.apply_chat_template([{"role": "user", "content": "hi"}])
    assert ctx == "<u>hi<a><think></think>\n"  # thinking off: an empty think block is pre-filled
    req = types.SimpleNamespace(args=(ctx * 30, {"until": "Q:", "max_gen_toks": 16, "do_sample": True}))
    assert ad.generate_until([req]) == ["answer"]
    (prompt,), (sp,) = llm.calls[0]
    assert len(prompt["prompt_token_ids"]) == 64 - 16  # left-truncated to leave room for the answer
    assert sp.kw == {"max_tokens": 16, "temperature": 0.0, "stop": ["Q:"]}  # greedy whatever the task asks
    assert ad.stats["gen_requests"] == 1 and ad.stats["gen_tokens"] == 3
    gen = run_eval.PRESETS["generative"]
    assert {g for g, _ in gen} | run_eval.THINKING | set(run_eval.CHAT_MC) == run_eval.GENERATIVE
    assert run_eval.FEWSHOT_MULTITURN <= run_eval.GENERATIVE
    pp = [c for c in run_eval.CONFIGS if c.cache == "perpass"]
    assert [c.tag for c in pp] == ["block_anchor_k2_g0.5_L14-17_pp", "block_naive_k2_L12-15_pp",
                                   "block_anchor_k2_g0.5_L8-10_pp", "block_naive_k2_L7-9_pp"]


def test_thinking_answer_extraction():
    sys.path.insert(0, str(run_eval.TASKS_DIR))
    import arc_thinking_utils as at
    doc = {"question": "Q?", "choices": {"text": ["a", "b", "c", "d"], "label": ["1", "2", "3", "4"]},
           "answerKey": "3"}
    assert at.doc_to_target(doc) == "C" and "C. c" in at.doc_to_text(doc)
    assert at.extract("<think>maybe A? no, B.</think>\nThe answer is C.\n\nAnswer: C") == ("C", True)
    assert at.extract("<think>Answer: A is tempting</think>\n**Answer: (B)**") == ("B", True)
    assert at.extract("<think>long thoughts... Answer: D") == (None, False)  # ran out mid-thought
    assert at.extract("<think>x</think>\nSo it is (D)") == ("D", True)
    assert at.extract("<think>x</think>\nI am not sure.") == (None, True)
    r = at.process_results(doc, ["<think>hmm</think>Answer: C"])
    assert r == {"exact_match": 1.0, "finished": 1.0, "answered": 1.0}


def test_graph_mode_fixes_one_config_and_requests_decode_graphs():
    assert run_eval.config_by_tag("baseline_r2").tag == "baseline_r2"
    cfg = run_eval.config_by_tag("block_naive_k2_L12-15_pp_r1")
    assert cfg.cache == "perpass" and cfg.rep == 1 and cfg.tag == "block_naive_k2_L12-15_pp_r1"
    try:
        run_eval.config_by_tag("nope")
        raise AssertionError("expected an unknown-tag error")
    except ValueError:
        pass
    seen = {}

    def fake_llm(**kw):
        seen.update(kw)
        return "llm"

    vllm.LLM = fake_llm
    try:
        args = types.SimpleNamespace(model="m", max_len=8192, gpu_util=0.9, graph_config="baseline")
        llm, extra = run_eval.build_llm(args)
    finally:
        del vllm.LLM
    assert llm == "llm" and seen["enforce_eager"] is False and seen["enable_prefix_caching"] is False
    cc = seen["compilation_config"]
    assert cc["mode"] == 0 and cc["cudagraph_mode"] == "FULL_DECODE_ONLY"  # no torch.compile
    assert max(cc["cudagraph_capture_sizes"]) == seen["max_num_seqs"]  # every decode batch is graphed


def test_gpqa_thinking_options_are_fixed_per_question():
    sys.path.insert(0, str(run_eval.TASKS_DIR))
    import arc_thinking_utils as at

    class FakeDataset(list):
        def map(self, fn):
            return FakeDataset(fn(x) for x in self)

    raw = {"Question": "Which gas? [title] more", "Correct Answer": "argon", "Incorrect Answer 1": "neon",
           "Incorrect Answer 2": "xenon", "Incorrect Answer 3": "radon"}
    a = at.gpqa_process_docs(FakeDataset([raw]))[0]
    b = at.gpqa_process_docs(FakeDataset([dict(raw)]))[0]
    assert a == b and sorted(a["options"]) == ["argon", "neon", "radon", "xenon"]
    assert a["options"]["ABCD".index(a["gold"])] == "argon" and "[title]" not in a["question_text"]
    assert at.gpqa_doc_to_target(a) == a["gold"] and "D. " in at.gpqa_doc_to_text(a)
    r = at.gpqa_process_results(a, [f"<think>...</think>Answer: {a['gold']}"])
    assert r == {"exact_match": 1.0, "finished": 1.0, "answered": 1.0}
    assert at.gpqa_process_results(a, ["<think>still going"])["finished"] == 0.0
    assert {g for g, _ in run_eval.PRESETS["thinking_pilots"]} == run_eval.THINKING


def test_chat_mc_extraction_and_sciq_shuffle():
    sys.path.insert(0, str(run_eval.TASKS_DIR))
    import chat_mc_utils as cm
    assert cm.extract("B") == "B" and cm.extract("(C)") == "C" and cm.extract("D. Planets") == "D"
    assert cm.extract("The answer is A.") == "A" and cm.extract("Answer: **E**") == "E"
    assert cm.extract("<think></think>\nB") == "B" and cm.extract("I am not sure") is None
    arc = {"question": "Q?", "choices": {"text": ["a", "b", "c"], "label": ["1", "2", "3"]}, "answerKey": "2"}
    assert cm.arc_doc_to_target(arc) == "B" and cm.arc_doc_to_text(arc).endswith(cm.INSTRUCTION)
    assert cm.arc_process_results(arc, ["B"]) == {"exact_match": 1.0, "answered": 1.0}

    class FakeDataset(list):
        def map(self, fn):
            return FakeDataset(fn(x) for x in self)

    golds = []
    for i in range(40):
        raw = {"question": f"q{i}", "distractor1": "x", "distractor2": "y", "distractor3": "z", "correct_answer": "ok"}
        doc = {**raw, **cm.sciq_process_docs(FakeDataset([raw]))[0]}
        assert doc["options"]["ABCD".index(doc["gold"])] == "ok"
        assert cm.sciq_process_docs(FakeDataset([raw]))[0] == cm.sciq_process_docs(FakeDataset([dict(raw)]))[0]
        golds.append(doc["gold"])
    assert len(set(golds)) == 4  # the correct answer is not always last
    assert set(run_eval.lm_tasks("arc_chat")) | set(run_eval.lm_tasks("sciq_chat")) == {
        p.stem for p in run_eval.TASKS_DIR.glob("*_chat.yaml")}


def test_thinking_off_prefills_an_empty_think_block():
    class Tok(CharTokenizer):
        chat_template = "{fake}"

        def __init__(self, ends_closed):
            self.ends_closed = ends_closed

        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True):
            tail = "<think></think>\n" if (self.ends_closed and not enable_thinking) else ""
            return "<u>" + msgs[-1]["content"] + "<a>" + tail

    class L:
        def __init__(self, tok):
            self.tok = tok

        def get_tokenizer(self):
            return self.tok

    msgs = [{"role": "user", "content": "q"}]
    a30 = run_eval.make_adapter(L(Tok(ends_closed=False)), max_len=64)  # Sarvam-30B-like template
    assert a30.apply_chat_template(msgs) == "<u>q<a><think></think>\n"
    a105 = run_eval.make_adapter(L(Tok(ends_closed=True)), max_len=64)  # Sarvam-105B-like: already closed
    assert a105.apply_chat_template(msgs) == "<u>q<a><think></think>\n"
    a30.enable_thinking = True  # thinking on: left to the model
    assert a30.apply_chat_template(msgs) == "<u>q<a>"


def test_slim_keeps_filter_and_response():
    s = {"doc_id": 3, "doc_hash": "h", "filter": "flexible-extract", "metrics": ["exact_match"],
         "exact_match": 1.0, "resps": [["x" * 2000]]}
    out = run_eval._slim(s)
    assert out["filter"] == "flexible-extract" and out["exact_match"] == 1.0
    assert out["resp"] == "x" * 500 + " [...] " + "x" * 1000  # long replies keep their start and answer
    assert run_eval._slim({**s, "resps": [["short"]]})["resp"] == "short"


def test_sciq_check_uses_arc_format_without_the_passage():
    groups = [g for g, _ in run_eval.PRESETS["sciq_check"]]
    assert groups == run_eval.SCIQ_FRESH
    splits = set()
    for g in groups:
        text = (run_eval.TASKS_DIR / f"{g}.yaml").read_text()
        fields = dict(l.split(": ", 1) for l in text.splitlines() if ": " in l and not l.startswith((" ", "#")))
        assert fields["task"] == g and fields["dataset_path"] == "allenai/sciq"
        assert "support" not in fields["doc_to_text"] and fields["doc_to_text"].startswith('"Question:')
        assert fields["doc_to_target"] == "3" and fields["doc_to_choice"].endswith('correct_answer]}}"')
        splits.add(fields["test_split"])
    assert splits == {"test", "validation", "train"}
    used_before = {g for name, preset in run_eval.PRESETS.items() if name not in ("sciq_check", "replication30")
                   for g, _ in preset}
    assert not used_before & set(groups) and "sciq" not in used_before


def test_sarvam30_configs_and_model_type():
    # Amendment 9: the 105B candidates moved to the same relative depth of the 30B's 19 layers.
    assert run_eval.C1_30.tag == "block_anchor_k2_g0.5_L8-10" and run_eval.C2_30.tag == "block_naive_k2_L7-9"
    for cfg, (a, b) in ((run_eval.C1_30, (14, 17)), (run_eval.C2_30, (12, 15))):
        assert abs(cfg.start / 19 - a / 32) < 0.05 and abs((cfg.end + 1) / 19 - (b + 1) / 32) < 0.05
        assert cfg.end < 13  # before the Sarvam Lens concept band (L13-16)
    assert {run_eval.config_by_tag(t).tag for t in ("block_naive_k2_L7-9_pp_r2", "block_anchor_k2_g0.5_L8-10")} == {
        "block_naive_k2_L7-9_pp_r2", "block_anchor_k2_g0.5_L8-10"}
    assert [g for g, _ in run_eval.PRESETS["replication30"]] == run_eval.ARC_FRESH + run_eval.SCIQ_FRESH
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "config.json").write_text(json.dumps({"model_type": "sarvam_moe"}))
        assert run_eval.model_type(d) == "sarvam_moe"
        assert run_eval.model_type(str(Path(d) / "missing")) == ""


def test_missing_tasks_check():
    class TaskManager:
        all_tasks = ["mmlu", *run_eval.BBH_REASONING[:-1]]

    groups = [("mmlu", None), ("bbh_reasoning", 100)]
    assert run_eval.missing_tasks(TaskManager(), groups) == [run_eval.BBH_REASONING[-1]]

    class OldTaskManager:  # no task listing: the check stands aside
        pass

    assert run_eval.missing_tasks(OldTaskManager(), groups) == []


def test_config_tags_unique():
    tags = [c.tag for c in run_eval.CONFIGS]
    assert len(set(tags)) == len(tags) and tags[0] == "baseline"
    assert run_eval.DEFAULT.tag == "rk_k2_b0.5_L14-17_first_pin"
    assert LoopConfig(enabled=True, strategy="naive").tag == "naive_k2_L14-17_first_pin"


if __name__ == "__main__":
    failed = 0
    for name, fn in sorted((n, f) for n, f in globals().items() if n.startswith("test_")):
        try:
            fn()
            print(f"PASS {name}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"FAIL {name}: {type(exc).__name__}: {exc}")
    sys.exit(1 if failed else 0)
