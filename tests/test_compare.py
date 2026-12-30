"""Checks analysis/compare.py on synthetic results with a known effect.

Run:  python tests/test_compare.py
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))

import compare  # noqa: E402


def _write(results: Path, tag: str, task: str, samples: dict, ppl: float | None = None) -> None:
    d = results / tag
    d.mkdir(parents=True, exist_ok=True)
    res = {task: {"word_perplexity,none": ppl}} if ppl is not None else {task: {}}
    (d / f"{task}.json").write_text(json.dumps({"task": task, "elapsed_s": 60, "results": res, "samples": samples}))


def test_mcnemar_exact():
    pairs = [(1, 0)] * 2 + [(0, 1)] * 10 + [(1, 1)] * 50
    lost, won, p = compare.mcnemar_p(pairs)
    assert (lost, won) == (2, 10)
    assert abs(p - 0.03857421875) < 1e-12  # 2 * P(X <= 2), X ~ Bin(12, 0.5)
    assert compare.mcnemar_p([(1, 1)])[2] == 1.0


def test_holm():
    adj = compare.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert abs(adj["a"] - 0.03) < 1e-12 and abs(adj["c"] - 0.06) < 1e-12 and abs(adj["b"] - 0.06) < 1e-12


def test_end_to_end_detects_effect():
    rng = random.Random(0)
    with tempfile.TemporaryDirectory() as tmp:
        results = Path(tmp)
        base_s, good_s, null_s = {}, {}, {}
        for sub in ("mmlu_a", "mmlu_b"):
            b, g, z = [], [], []
            for i in range(1500):
                right = rng.random() < 0.7
                b.append({"doc_id": i, "doc_hash": f"{sub}{i}", "acc": float(right)})
                flip_up = (not right) and rng.random() < 0.12  # true +3.6pp effect
                flip_dn = right and rng.random() < 0.01
                g.append({"doc_id": i, "doc_hash": f"{sub}{i}", "acc": float((right and not flip_dn) or flip_up)})
                z.append({"doc_id": i, "doc_hash": f"{sub}{i}", "acc": float(right)})
            base_s[sub], good_s[sub], null_s[sub] = b, g, z
        _write(results, "baseline", "mmlu", base_s)
        _write(results, "rk_k2_good", "mmlu", good_s)
        _write(results, "rk_k2_null", "mmlu", null_s)
        _write(results, "rk_k1_b0.5_L14-17_first_pin", "mmlu", null_s)  # the null control
        # Reasoning group: leaderboard BBH samples carry only acc_norm. The "good" config
        # helps only on the 7-object subtask; the "null" config changes nothing.
        bbh_base, bbh_good, bbh_null = {}, {}, {}
        for n in ("three", "five", "seven"):
            sub = f"leaderboard_bbh_logical_deduction_{n}_objects"
            b, g, z = [], [], []
            for i in range(400):
                right = rng.random() < 0.6
                b.append({"doc_id": i, "doc_hash": f"{sub}{i}", "acc_norm": float(right)})
                up = n == "seven" and not right and rng.random() < 0.3
                g.append({"doc_id": i, "doc_hash": f"{sub}{i}", "acc_norm": float(right or up)})
                z.append({"doc_id": i, "doc_hash": f"{sub}{i}", "acc_norm": float(right)})
            bbh_base[sub], bbh_good[sub], bbh_null[sub] = b, g, z
        _write(results, "baseline", "bbh_reasoning", bbh_base)
        _write(results, "rk_k2_good", "bbh_reasoning", bbh_good)
        _write(results, "rk_k2_null", "bbh_reasoning", bbh_null)
        _write(results, "baseline", "wikitext", {}, ppl=10.0)
        _write(results, "rk_k2_good", "wikitext", {}, ppl=9.9)
        out = results / "summary.md"
        proc = subprocess.run([sys.executable, str(ROOT / "analysis" / "compare.py"), str(results), "--out", str(out)],
                              capture_output=True, text=True, env={**os.environ, "PYTHONIOENCODING": "utf-8"})
        assert proc.returncode == 0, proc.stderr
        summary = json.loads(out.with_suffix(".json").read_text())
        pooled = summary["pooled"]
        good, null = pooled["knowledge"]["rk_k2_good"], pooled["knowledge"]["rk_k2_null"]
        assert good["p"] < 1e-6 and 0.02 < good["delta"] < 0.05 and good["ci"][0] > 0
        assert null["delta"] == 0 and null["p"] == 1.0
        # BBH items are counted (acc_norm only), kept out of "knowledge", included in "all".
        assert pooled["reasoning"]["rk_k2_good"]["n"] == 1200 and pooled["knowledge"]["rk_k2_good"]["n"] == 3000
        assert pooled["all"]["rk_k2_good"]["n"] == 4200 and pooled["reasoning"]["rk_k2_good"]["delta"] > 0
        subs = {(s, t): v for s, t, v in summary["per_subtask"]}
        assert subs[("leaderboard_bbh_logical_deduction_seven_objects", "rk_k2_good")]["won"] > 0
        assert subs[("leaderboard_bbh_logical_deduction_three_objects", "rk_k2_good")]["delta"] == 0
        text = out.read_text(encoding="utf-8")
        assert "-1.00%" in text  # perplexity row
        # The K=1 null control is labelled and kept out of the Holm family.
        null_tag = "rk_k1_b0.5_L14-17_first_pin"
        assert f"`{null_tag}` (null control)" in text
        assert null_tag in pooled["knowledge"] and null_tag not in summary["holm"]["knowledge"]
        assert "rk_k2_null" in summary["holm"]["knowledge"]
        # Every config is also compared with the null control itself.
        vs_null = summary["vs_null"]["knowledge"]
        assert null_tag not in vs_null and vs_null["rk_k2_good"]["delta"] > 0.02
        assert "vs the null control" in text
        assert summary["mixed_scoring"] == {} and "mixed scoring" not in text
        # --groups restricts the analysis to the named task groups.
        only = results / "only_mmlu.md"
        proc = subprocess.run([sys.executable, str(ROOT / "analysis" / "compare.py"), str(results), "--out", str(only),
                               "--groups", "mmlu", "--title", "held-out check"],
                              capture_output=True, text=True, env={**os.environ, "PYTHONIOENCODING": "utf-8"})
        assert proc.returncode == 0, proc.stderr
        s2 = json.loads(only.with_suffix(".json").read_text())
        assert "reasoning" not in s2["pooled"] or not s2["pooled"]["reasoning"]
        assert s2["pooled"]["all"]["rk_k2_good"]["n"] == 3000
        assert "held-out check" in only.read_text(encoding="utf-8")

        three, five, seven = (text.index(f"| logical_deduction_{n}_objects | `rk_k2_good`") for n in ("three", "five", "seven"))
        assert three < five < seven, "subtasks should be listed by chain length"

def test_mixed_scoring_is_flagged():
    sys.path.insert(0, str(ROOT / "analysis"))
    import compare
    runs = {"baseline": {"mmlu": {"scoring": {"fast_prompts": 10}}, "arc": {"scoring": {"fast_prompts": 0}}},
            "x": {"mmlu": {"scoring": {"fast_prompts": 0}}, "arc": {"scoring": {"fast_prompts": 0}}}}
    assert compare.mixed_scoring(runs) == {"mmlu": {"fast": ["baseline"], "reference": ["x"]}}


def test_candidate_rule():
    sys.path.insert(0, str(ROOT / "analysis"))
    import select_candidates as sc

    def r(delta, p, n=1000):
        return {"delta": delta, "p": p, "n": n}

    vs_null = {
        "all": {"a": r(0.004, 0.04), "b": r(0.002, 0.3), "c": r(0.004, 0.01), "d": r(-0.01, 0.001),
                "partial": r(0.05, 0.001, n=500)},
        "reasoning": {"a": r(0.0, 1.0), "b": r(0.01, 0.2), "c": r(-0.01, 0.5), "d": r(0.02, 0.03)},
    }
    chosen, info = sc.choose(vs_null)
    # c beats a on the tie by its lower p; d is best on reasoning; partial coverage is excluded.
    assert chosen == ["c", "d"] and info["excluded_incomplete"] == ["partial"]
    vs_null["reasoning"]["d"] = r(-0.02, 0.03)
    vs_null["reasoning"]["c"] = r(0.03, 0.03)  # the best on reasoning is already chosen
    chosen, _ = sc.choose(vs_null)
    assert chosen == ["c", "a"]


def _holdout_runs(seed=0, n=6000):
    """Plain runs that each flip ~4% of answers at random (about this engine's 7.9%
    disagreement between two runs), a candidate with a real +1.5 pp effect, a null
    candidate, and a first-after-load baseline with a built-in -2 pp offset."""
    rng = random.Random(seed)
    truth = [rng.random() < 0.7 for _ in range(n)]
    lift = [(not t) and rng.random() < 0.05 for t in truth]  # ~1.5 pp of questions fixed by the loop
    drop = [t and rng.random() < 0.03 for t in truth]  # ~2 pp broken in the first-after-load run

    def run(effect=None, broken=None):
        out = {}
        for i, t in enumerate(truth):
            right = t or (effect is not None and effect[i])
            if broken is not None and broken[i]:
                right = False
            if rng.random() < 0.04:
                right = not right
            g = "bbh_holdout" if i < n // 2 else "arc_easy"
            sub = f"leaderboard_bbh_t{i % 7}" if g == "bbh_holdout" else "arc_easy"
            out.setdefault(g, {"samples": {}})["samples"].setdefault(sub, []).append(
                {"doc_id": i, "acc_norm": float(right)})
        return out

    runs = {"baseline": run(broken=drop)}
    for r in (1, 2, 3):
        runs[f"baseline_r{r}"] = run()
    for r in ("", "_r1", "_r2"):
        runs[f"good{r}"] = run(effect=lift)
        runs[f"null{r}"] = run()
    return runs


def test_holdout_confirms_real_effect_only():
    sys.path.insert(0, str(ROOT / "analysis"))
    import holdout
    rep = holdout.analyse(_holdout_runs(), ["good", "null"])
    good, null = rep["candidates"]["good"], rep["candidates"]["null"]
    assert good["replicates"] == ["good", "good_r1", "good_r2"] and rep["plain_replicates"] == [
        "baseline_r1", "baseline_r2", "baseline_r3"]
    assert good["scopes"]["all"]["delta"] > 0.01 and rep["holm_primary"]["good"] < 1e-4
    assert rep["holm_primary"]["null"] > 0.01
    # Calibration: plain replicates look like noise; the offset first-after-load run does not.
    assert all(rep["calibration"][f"baseline_r{r}"]["all"]["p"] > 0.01 for r in (1, 2, 3))
    assert rep["calibration"]["baseline"]["all"]["p"] < 1e-4 and rep["calibration"]["baseline"]["all"]["delta"] < 0
    assert rep["mde80_pp"]["good"] < 1.5
    text = holdout.render(rep)
    assert "| `good` | 3 |" in text and "**yes**" in text


def test_holdout_other_groups_and_cli():
    # The ARC check reuses the held-out analysis on other groups. With knowledge tasks only,
    # the reasoning/knowledge section would just repeat the primary table, so it is left out.
    sys.path.insert(0, str(ROOT / "analysis"))
    import holdout
    runs = _holdout_runs(n=4000)
    for tag, groups in runs.items():
        groups["arc_easy_train"] = groups.pop("arc_easy")
        groups["arc_easy_train"]["samples"] = {"arc_easy_train": groups["arc_easy_train"]["samples"]["arc_easy"]}
        del groups["bbh_holdout"]
    rep = holdout.analyse(runs, ["good", "null"], ["arc_easy_train"])
    assert rep["groups"] == ["arc_easy_train"] and rep["candidates"]["good"]["scopes"]["all"]["n"] == 2000
    text = holdout.render(rep, "ARC check")
    assert text.startswith("# ARC check") and "Secondary" not in text and "| `good` | arc_easy_train |" in text
    with tempfile.TemporaryDirectory() as d:
        for tag, groups in runs.items():
            (Path(d) / tag).mkdir()
            for g, rec in groups.items():
                (Path(d) / tag / f"{g}.json").write_text(json.dumps({"task": g, **rec}))
        out = Path(d) / "arc.md"
        subprocess.run([sys.executable, str(ROOT / "analysis" / "holdout.py"), d, "--candidates", "good,null",
                        "--groups", "arc_easy_train", "--title", "ARC check", "--out", str(out)],
                       check=True, capture_output=True, env={**os.environ, "PYTHONIOENCODING": "utf-8"})
        assert out.read_text(encoding="utf-8").startswith("# ARC check")


def test_holdout_scores_one_filter_per_generative_task():
    sys.path.insert(0, str(ROOT / "analysis"))
    import holdout
    rec = {"samples": {"gsm8k_platinum_cot_zeroshot": [
        {"doc_id": 0, "filter": "strict-match", "exact_match": 0.0},
        {"doc_id": 0, "filter": "flexible-extract", "exact_match": 1.0},
        {"doc_id": 1, "filter": "strict-match", "exact_match": 1.0},
        {"doc_id": 1, "filter": "flexible-extract", "exact_match": 0.0}]}}
    sc = holdout.scores(rec, "gsm8k_platinum_cot_zeroshot")
    assert sc == {("gsm8k_platinum_cot_zeroshot", "gsm8k_platinum_cot_zeroshot", 0): 1.0,
                  ("gsm8k_platinum_cot_zeroshot", "gsm8k_platinum_cot_zeroshot", 1): 0.0}
    ife = {"samples": {"ifeval": [{"doc_id": 0, "prompt_level_strict_acc": True, "inst_level_strict_acc": [True]}]}}
    assert holdout.scores(ife, "ifeval") == {("ifeval", "ifeval", 0): 1.0}


def test_metric_falls_back_to_acc_norm():
    # Regression: an acc_norm-only task used to be dropped from the comparison silently.
    assert compare.metric_name("bbh_reasoning", {"acc_norm": 1.0}) == "acc_norm"
    assert compare.metric_name("some_new_task", {"acc_norm": 1.0}) == "acc_norm"
    assert compare.metric_name("arc_challenge", {"acc": 1.0, "acc_norm": 0.0}) == "acc_norm"
    assert compare.metric_name("mmlu", {"acc": 1.0, "acc_norm": 0.0}) == "acc"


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
