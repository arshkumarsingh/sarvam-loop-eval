#!/usr/bin/env bash
# After the checks launch ends: (1) a follow-up launch scores the round-2 run(s) the budget guard
# left out (finished tasks are skipped), on the same engine settings; (2) the thinking pilot.
# Each starts inside the VM's 5-minute self-poweroff window, so the model reloads from RAM.
set -uo pipefail
cd "$(dirname "$0")"
IP=$(cat .vm_ip)
KEY=${SSH_KEY:-$HOME/.ssh/nebius-sarvam}
SSH=(ssh -i "$KEY" -o BatchMode=yes -o ConnectTimeout=10)
C1=block_anchor_k2_g0.5_L14-17_pp
C2=block_naive_k2_L12-15_pp

wait_done() {  # $1: name to file the marker under
  until "${SSH[@]}" "user@$IP" 'test -f ~/sarvam-loop-eval/results/ALL_DONE' 2>/dev/null; do sleep 20; done
  echo "[chain] $(date -u +%T) launch ended: $("${SSH[@]}" "user@$IP" 'cat ~/sarvam-loop-eval/results/ALL_DONE')"
  "${SSH[@]}" "user@$IP" "cd ~/sarvam-loop-eval && sudo systemctl stop sarvam-eval \
    && mv results/ALL_DONE results/ALL_DONE.$1 && cp run.log results/run_$1.log \
    && grep -a '^\[budget\] stopping\|^\[done\]' run.log | tail -2"
}

launch() {  # $1 preset, $2 cap, $3 extra args
  SSH_KEY="$KEY" BUDGET_USD="$2" MAX_HOURS=9 RATE_PER_HR=1.80 PRESET="$1" SELF_POWEROFF=1 \
    POWEROFF_GRACE_MIN=5 EVAL_EXTRA_ARGS="$3" bash push_and_run.sh
  echo "[chain] $(date -u +%T) launched $1 (cap \$$2)"
}

wait_done checks
launch checks 15.10 "--reserve-usd 0.03 --loop-copies 12-17 --gpu-util 0.92 --no-gen-check \
--only baseline_r1,$C1,$C2,baseline_r2,${C1}_r1,${C2}_r1"
wait_done finish
launch arc_thinking_pilot 15.30 "--reserve-usd 0.05 --loop-copies 12-17 --gpu-util 0.92 --max-len 8192 \
--no-gen-check --only $C2"
