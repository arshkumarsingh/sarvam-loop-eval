#!/usr/bin/env python
"""Paired comparison of every looped config against the baseline.

Reads results/<config_tag>/<group>.json written by vm/run_eval.py. Each question is
scored by both the baseline and the looped model, so we compare per question:
  - exact McNemar test on the discordant pairs (baseline right / loop wrong and back)
  - paired bootstrap 95% CI for the accuracy difference
  - Holm correction across configs, within each scope (all / knowledge / reasoning)
Standard library only (numpy is used for the bootstrap when available).

Usage: python analysis/compare.py results [--out results/summary.md]
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

# Length-normalised accuracy where answers are full texts, as usual. The leaderboard BBH
# tasks only report acc_norm.
PRIMARY = {"arc_challenge": "acc_norm", "openbookqa": "acc_norm", "bbh_reasoning": "acc_norm",
           "bbh_holdout": "acc_norm", "arc_easy": "acc_norm", "piqa": "acc_norm",
           "arc_easy_train": "acc_norm", "arc_easy_val": "acc_norm",
           "arc_challenge_train": "acc_norm", "arc_challenge_val": "acc_norm",
           "musr": "acc_norm", "agieval_lsat": "acc_norm", "agieval_math": "acc_norm", "mathqa": "acc_norm",
           "gsm8k_platinum_cot_zeroshot": "exact_match", "minerva_math500": "math_verify",
           "ifeval": "prompt_level_strict_acc", "arc_challenge_thinking": "exact_match",
           "gpqa_diamond_thinking": "exact_match",
           "sciq_q_test": "acc_norm", "sciq_q_val": "acc_norm", "sciq_q_train": "acc_norm",
           "arc_chat": "exact_match", "sciq_chat": "exact_match"}
# Generative tasks log one sample per answer-extraction filter; score this one.
FILTER = {"gsm8k_platinum_cot_zeroshot": "flexible-extract"}
# Every other multiple-choice group counts as knowledge. ANLI reports acc only.
REASONING = {"bbh_reasoning", "bbh_holdout", "musr", "agieval_lsat", "agieval_math", "mathqa", "anli",
             "mmlu_pro_fresh", "gsm8k_platinum_cot_zeroshot", "minerva_math500", "ifeval"}
PPL_TASKS = {"wikitext"}
SCOPES = ("all", "knowledge", "reasoning")
BOOT = 2000
_COUNT = {"three": 3, "five": 5, "seven": 7}


def load(results_dir: Path) -> dict[str, dict[str, dict]]:
    runs: dict[str, dict[str, dict]] = {}
    for cdir in sorted(p for p in results_dir.iterdir() if p.is_dir()):
        for f in sorted(cdir.glob("*.json")):
            if f.name.endswith(".error.json"):
                continue
            rec = json.loads(f.read_text(encoding="utf-8"))
            runs.setdefault(cdir.name, {})[rec["task"]] = rec
    return runs


def mixed_scoring(runs: dict[str, dict[str, dict]]) -> dict[str, dict[str, list[str]]]:
    """Task groups whose configs were scored by different paths (one-token fast path vs
    full prompt logprobs). Both compute the same quantity, but on a noisy engine a
    comparison should not also change how it was measured."""
    by_group: dict[str, dict[str, list[str]]] = {}
    for tag, tasks in runs.items():
        for g, rec in tasks.items():
            sc = rec.get("scoring") or {}
            if "fast_prompts" in sc:
                path = "fast" if sc["fast_prompts"] else "reference"
                by_group.setdefault(g, {}).setdefault(path, []).append(tag)
    return {g: paths for g, paths in by_group.items() if len(paths) > 1}


def metric_name(group: str, sample: dict) -> str:
    """The group's primary metric, else whichever accuracy the sample carries."""
    for m in (PRIMARY.get(group), "acc", "acc_norm"):
        if m and m in sample:
            return m
    return "acc"


def paired_items(base: dict, other: dict, group: str) -> dict[str, list[tuple[float, float]]]:
    """(baseline, looped) correctness per question, keyed by lm-eval subtask."""
    by_sub: dict[str, list[tuple[float, float]]] = {}
    for sub, bsamples in base["samples"].items():
        osamples = {s["doc_id"]: s for s in other["samples"].get(sub, [])}
        for b in bsamples:
            o = osamples.get(b["doc_id"])
            if o is None:
                continue
            if b.get("doc_hash") and o.get("doc_hash") and b["doc_hash"] != o["doc_hash"]:
                raise ValueError(f"{group}/{sub} doc {b['doc_id']}: documents differ between runs")
            m = metric_name(group, b)
            if m in b and m in o:
                by_sub.setdefault(sub, []).append((float(b[m]), float(o[m])))
    return by_sub


def mcnemar_p(pairs: list[tuple[float, float]]) -> tuple[int, int, float]:
    lost = sum(1 for b, o in pairs if b > o)  # baseline right, loop wrong
    won = sum(1 for b, o in pairs if o > b)
    n = lost + won
    if n == 0:
        return lost, won, 1.0
    k = min(lost, won)
    tail = sum(math.comb(n, i) for i in range(k + 1))
    return lost, won, min(1.0, 2 * tail / 2**n)


def bootstrap_ci(pairs: list[tuple[float, float]], seed: int = 0) -> tuple[float, float]:
    diffs = [o - b for b, o in pairs]
    n = len(diffs)
    if n == 0:
        return float("nan"), float("nan")
    try:
        import numpy as np

        rng = np.random.default_rng(seed)
        d = np.asarray(diffs)
        means = d[rng.integers(0, n, size=(BOOT, n))].mean(axis=1)
        lo, hi = np.percentile(means, [2.5, 97.5])
        return float(lo), float(hi)
    except ImportError:
        rng = random.Random(seed)
        means = sorted(sum(rng.choices(diffs, k=n)) / n for _ in range(BOOT))
        return means[int(0.025 * BOOT)], means[int(0.975 * BOOT) - 1]


def summarize(pairs):
    n = len(pairs)
    base = sum(b for b, _ in pairs) / n
    loop = sum(o for _, o in pairs) / n
    lost, won, p = mcnemar_p(pairs)
    lo, hi = bootstrap_ci(pairs)
    return {"n": n, "base": base, "loop": loop, "delta": loop - base, "ci": (lo, hi),
            "lost": lost, "won": won, "p": p}


def holm(pvals: dict[str, float]) -> dict[str, float]:
    order = sorted(pvals, key=pvals.get)
    m, adj, running = len(order), {}, 0.0
    for i, key in enumerate(order):
        running = max(running, min(1.0, (m - i) * pvals[key]))
        adj[key] = running
    return adj


def word_ppl(rec: dict) -> float | None:
    for task_metrics in rec.get("results", {}).values():
        for k, v in task_metrics.items():
            if k.startswith("word_perplexity") and "stderr" not in k:
                try:
                    return float(v)
                except (TypeError, ValueError):
                    return None
    return None


def subtask_key(name: str) -> tuple[str, int]:
    """Sort BBH subtasks by task, then by object count (3, 5, 7)."""
    parts = name.removeprefix("leaderboard_bbh_").split("_")
    count = next((_COUNT[p] for p in parts if p in _COUNT), 0)
    return "_".join(p for p in parts if p not in _COUNT and p != "objects"), count


def pp(x: float) -> str:
    return f"{100 * x:+.2f}"


def is_null_control(tag: str) -> bool:
    """K=1 runs the patched path but computes exactly the plain model: its difference
    from the baseline is the engine's run-to-run noise, not an effect."""
    # rk_k1_..., naive_k1_..., block_naive_k1_..., and plain replicates baseline_r1, baseline_r2...
    return "_k1_" in f"_{tag}_" or tag.startswith("baseline_r")


def label(tag: str) -> str:
    return f"`{tag}` (null control)" if is_null_control(tag) else f"`{tag}`"


def row(cells: list[str], s: dict, holm_p: float | str | None = None) -> str:
    out = [*cells, str(s["n"]), f"{100 * s['base']:.2f}", f"{100 * s['loop']:.2f}", pp(s["delta"]),
           f"[{pp(s['ci'][0])}, {pp(s['ci'][1])}]", f"{s['lost']} / {s['won']}", f"{s['p']:.3g}"]
    if holm_p is not None:
        out.append(holm_p if isinstance(holm_p, str) else f"{holm_p:.3g}")
    return "| " + " | ".join(out) + " |"


def pooled_vs(ref: dict, other: dict, groups: list[str]) -> dict[str, dict]:
    """Pooled paired summaries of `other` against `ref`, per scope."""
    scope_pairs: dict[str, list] = {s: [] for s in SCOPES}
    for g in groups:
        if g not in ref or g not in other:
            continue
        pairs = [p for ps in paired_items(ref[g], other[g], g).values() for p in ps]
        scope_pairs["all"] += pairs
        scope_pairs["reasoning" if g in REASONING else "knowledge"] += pairs
    return {s: summarize(ps) for s, ps in scope_pairs.items() if ps}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("results", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--groups", default=None,
                    help="comma-separated task groups to analyse (default: every group the baseline has)")
    ap.add_argument("--title", default="results vs baseline")
    args = ap.parse_args()

    runs = load(args.results)
    if "baseline" not in runs:
        print("no baseline results yet", file=sys.stderr)
        return 1
    base = runs["baseline"]
    others = [t for t in runs if t != "baseline"]
    wanted = None if not args.groups else {g.strip() for g in args.groups.split(",") if g.strip()}
    mc_groups = [g for g in base if g not in PPL_TASKS and (wanted is None or g in wanted)]

    pooled: dict[str, dict[str, dict]] = {s: {} for s in SCOPES}
    per_task, per_sub = [], []
    for tag in others:
        scope_pairs: dict[str, list] = {s: [] for s in SCOPES}
        for g in mc_groups:
            if g not in runs[tag]:
                continue
            by_sub = paired_items(base[g], runs[tag][g], g)
            pairs = [p for ps in by_sub.values() for p in ps]
            if not pairs:
                continue
            per_task.append((g, tag, summarize(pairs)))
            scope_pairs["all"] += pairs
            scope_pairs["reasoning" if g in REASONING else "knowledge"] += pairs
            if g in REASONING:
                per_sub += [(sub, tag, summarize(ps)) for sub, ps in by_sub.items()]
        for s, ps in scope_pairs.items():
            if ps:
                pooled[s][tag] = summarize(ps)
    adj = {s: holm({t: v["p"] for t, v in pooled[s].items() if not is_null_control(t)}) for s in SCOPES}

    stat_cols = "| n | baseline | looped | Δ pp | 95% CI (pp) | lost / won | McNemar p |"
    stat_rule = "---:|---:|---:|---:|---|---:|---:|"
    lines = [f"# Training-free looping on Sarvam-105B-1711 (NVFP4): {args.title}", "",
             "## Pooled accuracy (paired)", "",
             "*knowledge*: MMLU, GPQA, ARC, CommonsenseQA, OpenBookQA, MedMCQA. "
             "*reasoning*: the multi-step BBH tasks (3-shot, no chain of thought).", "",
             "| scope | config " + stat_cols + " Holm p |", "|---|---|" + stat_rule + "---:|"]
    for s in SCOPES:
        for tag, v in sorted(pooled[s].items(), key=lambda kv: -kv[1]["delta"]):
            lines.append(row([s, label(tag)], v, adj[s].get(tag, "—")))

    # The baseline is one noisy run of the plain model, and so is the null control. Every
    # config is also compared directly with the null control, which ran through the
    # patched path: if a config only beats the baseline, not the null control, the gain is
    # within what a second run of the plain model gives.
    nulls = sorted(t for t in others if is_null_control(t))
    vs_null: dict[str, dict[str, dict]] = {s: {} for s in SCOPES}
    adj_null: dict[str, dict[str, float]] = {s: {} for s in SCOPES}
    if nulls:
        null_tag = nulls[0]
        for tag in others:
            if not is_null_control(tag):
                for s, v in pooled_vs(runs[null_tag], runs[tag], mc_groups).items():
                    vs_null[s][tag] = v
        adj_null = {s: holm({t: v["p"] for t, v in vs_null[s].items()}) for s in SCOPES}
        lines += ["", f"## Pooled accuracy vs the null control (`{null_tag}`)", "",
                  "The same paired test, with a second run of the plain model in place of the baseline.", "",
                  "| scope | config | n | null control | looped | Δ pp | 95% CI (pp) | lost / won | McNemar p | Holm p |",
                  "|---|---|" + stat_rule + "---:|"]
        for s in SCOPES:
            for tag, v in sorted(vs_null[s].items(), key=lambda kv: -kv[1]["delta"]):
                lines.append(row([s, label(tag)], v, adj_null[s].get(tag, "—")))

    lines += ["", "## Per task group", "", "| group | config " + stat_cols, "|---|---|" + stat_rule]
    for g, tag, s in sorted(per_task, key=lambda r: (r[0], -r[2]["delta"])):
        lines.append(row([g, label(tag)], s))

    if per_sub:
        lines += ["", "## Reasoning by subtask", "",
                  "Tracking and logical deduction run at 3, 5 and 7 objects: a loop that adds latent "
                  "depth should help more as the chain gets longer.", "",
                  "| subtask | config " + stat_cols, "|---|---|" + stat_rule]
        for sub, tag, s in sorted(per_sub, key=lambda r: (subtask_key(r[0]), r[1])):
            lines.append(row([sub.removeprefix("leaderboard_bbh_"), label(tag)], s))

    ppl_rows = []
    for g in PPL_TASKS & set(base) & (wanted if wanted is not None else set(base)):
        b = word_ppl(base[g])
        for tag in ["baseline", *others]:
            if g in runs[tag]:
                v = word_ppl(runs[tag][g])
                if v is not None and b:
                    ppl_rows.append(f"| {g} | {label(tag)} | {v:.4f} | {100 * (v / b - 1):+.2f}% |")
    if ppl_rows:
        lines += ["", "## Language-modelling fluency (lower is better)", "",
                  "| task | config | word perplexity | vs baseline |", "|---|---|---:|---:|", *ppl_rows]

    lines += ["", "## Wall time", "", "| config | minutes |", "|---|---:|"]
    for tag in ["baseline", *others]:
        mins = sum(r.get("elapsed_s", 0) for r in runs[tag].values()) / 60
        lines.append(f"| {label(tag)} | {mins:.1f} |")

    mixed = mixed_scoring(runs)
    if mixed:
        lines += ["", "## Warning: mixed scoring paths", ""]
        for g, paths in sorted(mixed.items()):
            lines.append(f"- **{g}**: " + "; ".join(f"{k}: {', '.join(sorted(v))}" for k, v in sorted(paths.items())))

    lines += ["", "Δ is looped minus baseline on the same questions. *lost / won* counts questions the loop "
              "turned from right to wrong / wrong to right. Holm corrects the pooled p-values across "
              "configs, separately within each scope. The null control (K=1) computes exactly the "
              "plain model through the patched path, so its Δ and lost / won are what this engine's "
              "run-to-run noise alone produces: an effect is only real if it clearly exceeds it."]
    text = "\n".join(lines) + "\n"
    print(text)
    if args.out:
        args.out.write_text(text, encoding="utf-8")
        summary = {"pooled": pooled, "holm": adj, "per_task": per_task, "per_subtask": per_sub,
                   "vs_null": vs_null, "holm_vs_null": adj_null, "mixed_scoring": mixed}
        args.out.with_suffix(".json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
