#!/usr/bin/env bash
# After the checks launch ends (all of round 2 fitted under its cap), start the thinking pilot
# at once, inside the VM's 5-minute self-poweroff window, so the model reloads from RAM.
set -uo pipefail
cd "$(dirname "$0")"
IP=$(cat .vm_ip)
KEY=${SSH_KEY:-$HOME/.ssh/nebius-sarvam}
SSH=(ssh -i "$KEY" -o BatchMode=yes -o ConnectTimeout=10)
C2=block_naive_k2_L12-15_pp
until "${SSH[@]}" "user@$IP" 'test -f ~/sarvam-loop-eval/results/ALL_DONE' 2>/dev/null; do sleep 15; done
echo "[chain] $(date -u +%T) checks ended: $("${SSH[@]}" "user@$IP" 'cat ~/sarvam-loop-eval/results/ALL_DONE')"
"${SSH[@]}" "user@$IP" "cd ~/sarvam-loop-eval && sudo systemctl stop sarvam-eval \
  && mv results/ALL_DONE results/ALL_DONE.checks && cp run.log results/run_checks.log \
  && grep -a '^\[budget\] stopping\|^\[done\]' run.log | tail -2"
SSH_KEY="$KEY" BUDGET_USD=15.30 MAX_HOURS=9 RATE_PER_HR=1.80 PRESET=arc_thinking_pilot SELF_POWEROFF=1 \
  POWEROFF_GRACE_MIN=5 EVAL_EXTRA_ARGS="--reserve-usd 0.05 --loop-copies 12-17 --gpu-util 0.92 --max-len 8192 --no-gen-check --only $C2" \
  bash push_and_run.sh
echo "[chain] $(date -u +%T) pilot launched"
