#!/usr/bin/env python
"""The pre-registered confirmation test on the held-out tasks (PREREGISTRATION.md).

Arms in the held-out launch, interleaved:
    baseline                 the launch's first run after the model loads: reported, but kept
                             out of the reference in case first-after-load runs differ
    baseline_r1, _r2, ...    plain replicates: the reference
    TAG, TAG_r1, ...         replicates of each candidate

Per question: the mean correctness over a candidate's replicates minus the mean over the
plain replicates. Replicates only reduce the engine's run-to-run noise on each question;
the unit of the test is still the question. Mean difference, standard error over questions,
two-sided normal p, bootstrap CI over questions, Holm across candidates (primary: all
held-out questions) and across candidates x scopes (secondary).

Calibration: each plain run, and `baseline`, against the mean of the other plain replicates.
These rows should look like noise; if `baseline` alone stands out, first-after-load runs differ.

    python analysis/holdout.py results --candidates TAG,TAG --out results/holdout.md
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare  # noqa: E402

HOLDOUT_GROUPS = ("bbh_holdout", "arc_easy", "piqa", "winogrande")
SCOPES = ("all", "reasoning", "knowledge")


def scores(rec: dict, group: str) -> dict[tuple, float]:
    out = {}
    want = compare.FILTER.get(group)
    for sub, samples in rec["samples"].items():
        for s in samples:
            if want is not None and s.get("filter", want) != want:
                continue
            m = compare.metric_name(group, s)
            if m in s:
                out[(group, sub, s["doc_id"])] = float(s[m])
    return out


def arm_tags(runs: dict, base: str) -> list[str]:
    pat = re.compile(re.escape(base) + r"_r\d+")
    return sorted(t for t in runs if t == base or pat.fullmatch(t))


def mean_scores(runs: dict, tags: list[str], groups) -> tuple[dict[tuple, float], dict[str, int]]:
    """Per question, the mean over the arms that scored it; and how many arms had each group."""
    total: dict[tuple, float] = {}
    count: dict[tuple, int] = {}
    per_group = {g: 0 for g in groups}
    for tag in tags:
        for g in groups:
            rec = runs.get(tag, {}).get(g)
            if rec is None:
                continue
            per_group[g] += 1
            for k, v in scores(rec, g).items():
                total[k] = total.get(k, 0.0) + v
                count[k] = count.get(k, 0) + 1
    return {k: total[k] / count[k] for k in total}, per_group


def in_scope(key: tuple, scope: str) -> bool:
    if scope == "all":
        return True
    reasoning = key[0] in compare.REASONING
    return reasoning if scope == "reasoning" else not reasoning


def paired_test(cand: dict[tuple, float], ref: dict[tuple, float], scope: str, seed: int = 0) -> dict | None:
    keys = sorted(k for k in cand if k in ref and in_scope(k, scope))
    n = len(keys)
    if n < 2:
        return None
    d = [cand[k] - ref[k] for k in keys]
    mean = sum(d) / n
    var = sum((x - mean) ** 2 for x in d) / (n - 1)
    se = math.sqrt(var / n)
    z = mean / se if se > 0 else 0.0
    p = math.erfc(abs(z) / math.sqrt(2)) if se > 0 else 1.0
    lo, hi = compare.bootstrap_ci([(0.0, x) for x in d], seed=seed)
    return {"n": n, "cand": sum(cand[k] for k in keys) / n, "ref": sum(ref[k] for k in keys) / n,
            "delta": mean, "se": se, "z": z, "p": p, "ci": (lo, hi)}


def analyse(runs: dict, candidates: list[str], groups=HOLDOUT_GROUPS) -> dict:
    groups = [g for g in groups if any(g in runs.get(t, {}) for t in runs)]
    # Only runs that scored these groups (other runs of the same arm may hold other presets).
    plain = [t for t in arm_tags(runs, "baseline") if t != "baseline" and any(g in runs[t] for g in groups)]
    if len(plain) < 1:
        raise ValueError("no plain replicates (baseline_r1, ...) with held-out results")
    ref, ref_groups = mean_scores(runs, plain, groups)
    report: dict = {"groups": groups, "plain_replicates": plain, "plain_per_group": ref_groups,
                    "candidates": {}, "calibration": {}}
    for cand in candidates:
        tags = [t for t in arm_tags(runs, cand) if any(g in runs[t] for g in groups)]
        means, per_group = mean_scores(runs, tags, groups)
        report["candidates"][cand] = {"replicates": tags, "per_group": per_group,
                                      "scopes": {s: paired_test(means, ref, s) for s in SCOPES},
                                      "tasks": {g: paired_test({k: v for k, v in means.items() if k[0] == g}, ref, "all")
                                                for g in groups}}
    # Holm: primary over candidates on "all"; secondary over candidates x {reasoning, knowledge}.
    prim = {c: v["scopes"]["all"]["p"] for c, v in report["candidates"].items() if v["scopes"]["all"]}
    report["holm_primary"] = compare.holm(prim) if prim else {}
    sec = {f"{c}|{s}": v["scopes"][s]["p"] for c, v in report["candidates"].items()
           for s in ("reasoning", "knowledge") if v["scopes"][s]}
    report["holm_secondary"] = compare.holm(sec) if sec else {}
    for tag in [*plain, *(["baseline"] if "baseline" in runs else [])]:
        others = [t for t in plain if t != tag]
        if not others:
            continue
        r, _ = mean_scores(runs, others, groups)
        a, _ = mean_scores(runs, [tag], groups)
        report["calibration"][tag] = {s: paired_test(a, r, s) for s in SCOPES}
    # Smallest true effect this design would detect 80% of the time (two-sided, Bonferroni
    # over the candidates as Holm's first step).
    k = max(1, len(candidates))
    z_a = {1: 1.960, 2: 2.241, 3: 2.394}.get(k, 2.5)
    report["mde80_pp"] = {c: 100 * (z_a + 0.842) * v["scopes"]["all"]["se"]
                          for c, v in report["candidates"].items() if v["scopes"]["all"]}
    return report


def pp(x: float) -> str:
    return f"{100 * x:+.2f}"


def render(report: dict, title: str = "Held-out confirmation") -> str:
    L = [f"# {title} (pre-registered: PREREGISTRATION.md)", "",
         f"Held-out groups: {', '.join(report['groups'])}. Reference: the mean of "
         f"{len(report['plain_replicates'])} plain replicates ({', '.join(report['plain_replicates'])}).", ""]
    L += ["## Primary: all held-out questions", "",
          "| candidate | replicates | n | ref | candidate | Δ pp | 95% CI (pp) | p | Holm p | confirmed |",
          "|---|---:|---:|---:|---:|---:|---|---:|---:|---|"]
    for c, v in report["candidates"].items():
        s = v["scopes"]["all"]
        if not s:
            continue
        h = report["holm_primary"].get(c, float("nan"))
        ok = "**yes**" if s["delta"] > 0 and h < 0.05 else "no"
        L.append(f"| `{c}` | {len(v['replicates'])} | {s['n']} | {100 * s['ref']:.2f} | {100 * s['cand']:.2f} | "
                 f"{pp(s['delta'])} | [{pp(s['ci'][0])}, {pp(s['ci'][1])}] | {s['p']:.3g} | {h:.3g} | {ok} |")
    # The reasoning/knowledge split only means something when both kinds of task were scored.
    has_both = any(v["scopes"]["reasoning"] and v["scopes"]["knowledge"] for v in report["candidates"].values())
    if has_both:
        L += ["", "## Secondary: reasoning (BBH-14) and knowledge (ARC-Easy, PIQA, WinoGrande)", "",
              "| candidate | scope | n | Δ pp | 95% CI (pp) | p | Holm p |", "|---|---|---:|---:|---|---:|---:|"]
    for c, v in (report["candidates"].items() if has_both else ()):
        for sc in ("reasoning", "knowledge"):
            s = v["scopes"][sc]
            if s:
                h = report["holm_secondary"].get(f"{c}|{sc}", float("nan"))
                L.append(f"| `{c}` | {sc} | {s['n']} | {pp(s['delta'])} | [{pp(s['ci'][0])}, {pp(s['ci'][1])}] | "
                         f"{s['p']:.3g} | {h:.3g} |")
    L += ["", "## Per task (exploratory, uncorrected)", "",
          "| candidate | task | n | Δ pp | 95% CI (pp) | p |", "|---|---|---:|---:|---|---:|"]
    for c, v in report["candidates"].items():
        for g, s in v["tasks"].items():
            if s:
                L.append(f"| `{c}` | {g} | {s['n']} | {pp(s['delta'])} | [{pp(s['ci'][0])}, {pp(s['ci'][1])}] | {s['p']:.3g} |")
    L += ["", "## Calibration: plain runs against the other plain replicates", "",
          "These should look like noise. `baseline` is the first run after the model loaded.", "",
          "| run | n | Δ pp | 95% CI (pp) | p |", "|---|---:|---:|---|---:|"]
    for tag, sc in report["calibration"].items():
        s = sc["all"]
        if s:
            L.append(f"| `{tag}` | {s['n']} | {pp(s['delta'])} | [{pp(s['ci'][0])}, {pp(s['ci'][1])}] | {s['p']:.3g} |")
    if report.get("mde80_pp"):
        L += ["", "Smallest true effect this design detects 80% of the time (all held-out questions): "
              + ", ".join(f"`{c}` {v:.2f} pp" for c, v in report["mde80_pp"].items()) + "."]
    return "\n".join(L) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("results", type=Path)
    ap.add_argument("--candidates", required=True, help="comma-separated base tags")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--groups", default=",".join(HOLDOUT_GROUPS),
                    help="comma-separated result groups (default: the held-out preset)")
    ap.add_argument("--title", default="Held-out confirmation")
    args = ap.parse_args()
    runs = compare.load(args.results)
    groups = [g.strip() for g in args.groups.split(",") if g.strip()]
    report = analyse(runs, [c.strip() for c in args.candidates.split(",") if c.strip()], groups)
    text = render(report, args.title)
    print(text)
    if args.out:
        args.out.write_text(text, encoding="utf-8")
        args.out.with_suffix(".json").write_text(json.dumps(report, indent=2, default=list), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
