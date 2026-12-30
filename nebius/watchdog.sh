#!/usr/bin/env bash
# Budget guard that runs on YOUR machine. Every 5 min it copies results from the VM.
# It stops the VM through the Nebius API when the suite finishes or MAX_HOURS passes.
#
# Why not `shutdown` inside the VM: Nebius treats an OS-level shutdown as a failure,
# reboots the VM and keeps billing it. Only an API stop ends GPU billing.
# Keep this machine awake while it runs.
set -uo pipefail
cd "$(dirname "$0")"
VM_ID=$(cat .vm_id)
IP=$(cat .vm_ip)
CREATED=$(cat .vm_created_at)
RATE=${RATE_PER_HR:-1.80}
MAX_HOURS=${MAX_HOURS:-8}   # backstop: 8 h x $1.80 = $14.40
LOCAL=../results
mkdir -p "$LOCAL"

pull() {
  rsync -az -e "ssh -o StrictHostKeyChecking=accept-new -o ConnectTimeout=10" \
    "user@$IP:~/sarvam-loop-eval/results/" "$LOCAL/" 2>/dev/null \
  || scp -q -r -o ConnectTimeout=10 "user@$IP:~/sarvam-loop-eval/results/." "$LOCAL/" 2>/dev/null \
  || true
  scp -q -o ConnectTimeout=10 "user@$IP:~/sarvam-loop-eval/run.log" "$LOCAL/run.log" 2>/dev/null || true
}

while true; do
  elapsed=$(( $(date +%s) - CREATED ))
  spend=$(awk -v s="$elapsed" -v r="$RATE" 'BEGIN { printf "%.2f", s / 3600 * r }')
  pull
  echo "[watchdog] $(date '+%H:%M') up $((elapsed / 60)) min, est. spend \$$spend; last log: $(tail -n 1 "$LOCAL/run.log" 2>/dev/null | cut -c1-100)"
  if [ -f "$LOCAL/ALL_DONE" ]; then
    echo "[watchdog] suite finished: $(cat "$LOCAL/ALL_DONE")"
    break
  fi
  if [ "$elapsed" -ge $(( MAX_HOURS * 3600 )) ]; then
    echo "[watchdog] reached MAX_HOURS=$MAX_HOURS"
    break
  fi
  sleep 300
done

pull
echo "[watchdog] stopping VM $VM_ID (ends GPU billing; the boot disk still bills until deleted)"
nebius compute instance stop --id "$VM_ID"
echo "[watchdog] results are in $(cd "$LOCAL" && pwd). When you are done: ./delete_vm.sh"
