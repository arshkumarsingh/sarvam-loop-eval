#!/usr/bin/env bash
# Local monitor for the MCP-driven flow (no Nebius CLI needed). Every POLL_S it copies
# results and the log from the VM, then exits as soon as something needs an API action:
#   exit 0   results/ALL_DONE appeared: the run ended (done, failed or at the budget cap)
#   exit 10  SSH failed FAIL_LIMIT polls in a row: the VM may have been preempted
# Run it in the background. Whoever holds API access (Claude via the Nebius MCP, or
# you via the CLI or console) then stops, restarts or deletes the VM.
set -uo pipefail
cd "$(dirname "$0")"
IP=$(cat .vm_ip)
POLL_S=${POLL_S:-60}
FAIL_LIMIT=${FAIL_LIMIT:-3}
LOCAL=../results
SSH_OPTS=(-o StrictHostKeyChecking=accept-new -o ConnectTimeout=10 -o BatchMode=yes)
[ -n "${SSH_KEY:-}" ] && SSH_OPTS+=(-i "$SSH_KEY")
mkdir -p "$LOCAL"
# A local ALL_DONE left by an earlier run would end this one at once: copying never deletes
# local files, so clear it here and let only the VM's own marker end the watch.
rm -f "$LOCAL/ALL_DONE"

fails=0
while true; do
  if scp "${SSH_OPTS[@]}" -q -r "user@$IP:~/sarvam-loop-eval/results/." "$LOCAL/" 2>/dev/null; then
    fails=0
    scp "${SSH_OPTS[@]}" -q "user@$IP:~/sarvam-loop-eval/run.log" "$LOCAL/run.log" 2>/dev/null || true
    echo "[monitor] $(date '+%H:%M:%S') $(tail -n 1 "$LOCAL/run.log" 2>/dev/null | cut -c1-140)"
    if [ -f "$LOCAL/ALL_DONE" ]; then
      echo "[monitor] run ended: $(cat "$LOCAL/ALL_DONE")"
      exit 0
    fi
  else
    fails=$((fails + 1))
    echo "[monitor] $(date '+%H:%M:%S') VM unreachable ($fails/$FAIL_LIMIT)"
    if [ "$fails" -ge "$FAIL_LIMIT" ]; then
      exit 10
    fi
  fi
  sleep "$POLL_S"
done
