#!/usr/bin/env python
"""Apply PREREGISTRATION.md's candidate rule to compare.py's summary JSON.

    python analysis/compare.py results --groups <exploration groups> --out results/exploration.md
    python analysis/select_candidates.py results/exploration.json --out results/selection.json

Candidates (PREREGISTRATION.md, amendment 1), from the comparison with the null control:
  1. the looped config with the highest pooled delta over all exploration questions;
  2. the one with the highest delta on the reasoning scope if different,
     otherwise the second-highest overall.
Ties go to the lower McNemar p. Only configs scored on every exploration question compete.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def ranked(rows: dict[str, dict], eligible: set[str]) -> list[str]:
    return sorted((t for t in rows if t in eligible), key=lambda t: (-rows[t]["delta"], rows[t]["p"]))


def choose(vs_null: dict[str, dict[str, dict]]) -> tuple[list[str], dict]:
    rows_all = vs_null.get("all", {})
    if not rows_all:
        raise ValueError("no comparison with the null control in this summary")
    full_n = max(v["n"] for v in rows_all.values())
    eligible = {t for t, v in rows_all.items() if v["n"] == full_n}
    by_all = ranked(rows_all, eligible)
    chosen = by_all[:1]
    by_reasoning = ranked(vs_null.get("reasoning", {}), eligible)
    why = {t: "best on all exploration questions" for t in chosen}
    if by_reasoning and by_reasoning[0] not in chosen:
        chosen.append(by_reasoning[0])
        why[by_reasoning[0]] = "best on reasoning (BBH)"
    elif len(by_all) > 1:
        chosen.append(by_all[1])
        why[by_all[1]] = "second on all exploration questions (the best on reasoning was already chosen)"
    info = {
        "rule": "PREREGISTRATION.md, amendment 1",
        "eligible_questions": full_n,
        "excluded_incomplete": sorted(set(rows_all) - eligible),
        "ranking_all": [(t, rows_all[t]["delta"], rows_all[t]["p"]) for t in by_all],
        "ranking_reasoning": [(t, vs_null["reasoning"][t]["delta"], vs_null["reasoning"][t]["p"]) for t in by_reasoning],
        "candidates": chosen,
        "why": why,
    }
    return chosen, info


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("summary", type=Path, help="the .json that compare.py --out writes")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    chosen, info = choose(summary["vs_null"])
    if args.out:
        args.out.write_text(json.dumps(info, indent=2), encoding="utf-8")
    for t in chosen:
        print(f"{t}\t{info['why'][t]}", file=sys.stderr)
    print(",".join(chosen))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
