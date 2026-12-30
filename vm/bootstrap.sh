#!/usr/bin/env bash
# Runs on the VM as a systemd service (vm/sarvam-eval.service), so it starts again on
# every boot: setup, then the eval suite, then the analysis. Finished tasks are skipped,
# so a run that a preemption interrupted resumes where it stopped.
#
# A run ends by writing $RESULTS_DIR/ALL_DONE (default results/); later boots then do nothing.
# A preemption sends SIGTERM to this service. That must NOT write ALL_DONE, or the run
# would never resume, so the TERM trap exits without it.
#
# Spend is metered across boots: every METER_INTERVAL_S this boot's uptime is written to
# results/.meter/<boot id>. The sum over all boots times RATE_PER_HR is the spend. At
# BUDGET_USD the meter writes ALL_DONE and, with SELF_POWEROFF=1, powers the VM off.
# Only use SELF_POWEROFF=1 on a VM with recovery_policy=FAIL (every preemptible VM):
# there a guest poweroff leaves the VM stopped. With RECOVER, Nebius would reboot it
# and keep billing.
set -uo pipefail
cd "$(dirname "$0")/.."

MODEL_DIR=${MODEL_DIR:-$HOME/models/sarvam-105b-1711}
# Results folder: one per study (results for Sarvam-105B, results30 for Sarvam-30B), each with its
# own meter, ALL_DONE marker and per-config result files.
RES=${RESULTS_DIR:-results}
RATE=${RATE_PER_HR:-1.80}
CAP_USD=${BUDGET_USD:-14.40}
SELF_POWEROFF=${SELF_POWEROFF:-0}
GRACE_MIN=${POWEROFF_GRACE_MIN:-20}
METER_INTERVAL_S=${METER_INTERVAL_S:-30}
UPTIME_FILE=${UPTIME_FILE:-/proc/uptime}
BOOT_ID_FILE=${BOOT_ID_FILE:-/proc/sys/kernel/random/boot_id}
POWEROFF_CMD=${POWEROFF_CMD:-sudo poweroff}
SETUP_CMD=${BOOTSTRAP_SETUP:-bash vm/setup.sh}
ANALYZE_CMD=${BOOTSTRAP_ANALYZE:-python analysis/compare.py "$RES" --out "$RES/summary.md"}
EVAL_CMD=${BOOTSTRAP_EVAL:-python vm/run_eval.py --model "$MODEL_DIR" --out "$RES" --budget-usd "$CAP_USD" \
  --rate "$RATE" --spent-offset-usd "${SPENT_OFFSET_USD:-0}" --preset "${PRESET:-quick}" --meter-dir "$RES/.meter" \
  ${EVAL_EXTRA_ARGS:-}}

mkdir -p "$RES"/.meter
log() { echo "[bootstrap $(date '+%F %T')] $*"; }

if [ -f "$RES"/ALL_DONE ]; then
  log "$RES/ALL_DONE exists ($(cat "$RES"/ALL_DONE)); nothing to do on this boot"
  exit 0
fi

BOOT_ID=$(cat "$BOOT_ID_FILE")

metered_spend() {  # USD over every boot so far
  local tmp="$RES/.meter/.$BOOT_ID.$BASHPID.tmp"  # dotfiles are not summed below
  cut -d' ' -f1 "$UPTIME_FILE" > "$tmp" && mv -f "$tmp" "$RES/.meter/$BOOT_ID"
  cat "$RES"/.meter/* 2>/dev/null | awk -v r="$RATE" '{ s += $1 } END { printf "%.2f", s / 3600 * r }'
}

meter() {
  while true; do
    spent=$(metered_spend)
    if awk -v a="$spent" -v b="$CAP_USD" 'BEGIN { exit !(a >= b) }'; then
      echo "budget-cap \$$spent" > "$RES"/ALL_DONE
      log "metered spend \$$spent reached the cap \$$CAP_USD"
      if [ "$SELF_POWEROFF" = 1 ]; then log "powering off"; $POWEROFF_CMD; fi
      exit 0
    fi
    sleep "$METER_INTERVAL_S"
  done
}

meter &
METER=$!
trap 'log "SIGTERM: preemption or stop; the run stays resumable"; kill "$METER" 2>/dev/null; exit 143' TERM INT

finish() {
  echo "$1" > "$RES"/ALL_DONE
  log "$1 (metered spend \$$(metered_spend))"
  kill "$METER" 2>/dev/null
  if [ "$SELF_POWEROFF" = 1 ]; then
    log "powering off in ${GRACE_MIN} min unless the VM is stopped through the API first"
    sleep $((GRACE_MIN * 60))
    $POWEROFF_CMD
  fi
  exit "${2:-0}"
}

log "boot $BOOT_ID, metered spend so far \$$(metered_spend) of \$$CAP_USD"
eval "$SETUP_CMD"
status=$?
[ "$status" -eq 0 ] || finish "setup-failed-$status" 1

# shellcheck disable=SC1091
[ -f .venv/bin/activate ] && source .venv/bin/activate
export VLLM_ENABLE_V1_MULTIPROCESSING=0
eval "$EVAL_CMD"
status=$?
eval "$ANALYZE_CMD" || true
finish "eval-exit-$status" "$status"
