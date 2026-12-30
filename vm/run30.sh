#!/usr/bin/env bash
# Sarvam-30B replication (PREREGISTRATION.md, amendment 9). Run by vm/bootstrap.sh as
# BOOTSTRAP_EVAL="bash vm/run30.sh", so the bootstrap's spend meter and poweroff apply.
# Environment (from run.env): MODEL_DIR, RESULTS_DIR, BUDGET_USD, RATE_PER_HR.
#
# 1. Likelihood checks (ARC unseen splits + all of SciQ): one eager launch with interleaved
#    replicates. It runs the 30B smoke test first and the eager decode-exactness gate for the
#    per-pass-KV configs; if that gate fails, the likelihood checks are rerun without it and the
#    chat runs are skipped (their decoding would not be the looped model exactly).
# 2. Chat-format checks (the same questions answered with a letter, thinking off): one CUDA-graph
#    launch per run, interleaved, while the budget lasts. The first launch of each config re-runs
#    the exactness gate in graph mode.
set -uo pipefail
cd "$(dirname "$0")/.."
OUT=${RESULTS_DIR:-results30}
CAP=${BUDGET_USD:?BUDGET_USD must be set}
RATE=${RATE_PER_HR:-1.80}
C1=block_anchor_k2_g0.5_L8-10
C2=block_naive_k2_L7-9
COMMON=(--model "$MODEL_DIR" --out "$OUT" --budget-usd "$CAP" --rate "$RATE" --meter-dir "$OUT/.meter"
        --loop-copies 7-10 --gpu-util 0.92)
log() { echo "[run30 $(date '+%T')] $*"; }
spent() { cat "$OUT"/.meter/* 2>/dev/null | awk -v r="$RATE" '{ s += $1 } END { printf "%.2f", s / 3600 * r }'; }

# RUN30_PHASE=chat runs step 2 only (amendment 10: the chat-format rerun, in a fresh results
# folder seeded with amendment 9's smoke test and exactness reference).
if [ "${RUN30_PHASE:-all}" = chat ]; then
  status=0
  chat=1
else
# 1. likelihood: baseline (calibration), then rounds of [plain, C1, C2]; keep $1.10 for step 2
ONLY="baseline_r1,$C1,$C2"
for r in 2 3 4 5 6; do ONLY="$ONLY,baseline_r$r,${C1}_r$((r - 1)),${C2}_r$((r - 1))"; done
python vm/run_eval.py "${COMMON[@]}" --preset replication30 --reserve-usd 1.10 --only "$ONLY"
status=$?
chat=1
if [ "$status" -eq 2 ]; then
  log "smoke test or exactness gate failed (exit 2): likelihood checks again without the gate, no chat runs"
  python vm/run_eval.py "${COMMON[@]}" --preset replication30 --reserve-usd 0.10 --no-gen-check --only "$ONLY"
  status=$?
  chat=0
fi
fi
[ "$status" -eq 0 ] || { log "likelihood launch failed (exit $status)"; exit "$status"; }
[ "$chat" -eq 1 ] || exit 0

# 2. chat format: one graph-mode launch per run
RUNS=(baseline)
for r in 1 2 3 4 5; do
  RUNS+=("baseline_r$r" "${C1}_pp$([ "$r" -gt 1 ] && echo "_r$((r - 1))")" "${C2}_pp$([ "$r" -gt 1 ] && echo "_r$((r - 1))")")
done
declare -A gated
for tag in "${RUNS[@]}"; do
  left=$(awk -v c="$CAP" -v s="$(spent)" 'BEGIN { printf "%.2f", c - s }')
  if awk -v l="$left" 'BEGIN { exit !(l < 0.15) }'; then
    log "stopping chat runs before $tag: \$$left left of \$$CAP"
    break
  fi
  base=${tag%_r[0-9]*}
  gate=(--no-gen-check)
  if [ -z "${gated[$base]:-}" ]; then gate=(); gated[$base]=1; fi
  log "chat run $tag (\$$left left)"
  python vm/run_eval.py "${COMMON[@]}" --preset chat_check --reserve-usd 0.05 --graph-config "$tag" "${gate[@]}" \
    || log "chat run $tag failed (exit $?)"
done
log "done, metered \$$(spent) of \$$CAP"
