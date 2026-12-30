#!/usr/bin/env bash
# Copies the project to the VM and installs it as a systemd service that starts on every
# boot, so the run resumes by itself after a preemption (or any restart).
#
# Environment:
#   SSH_KEY         private key for user@VM (default: ssh's own defaults)
#   BUDGET_USD      overall budget (default 25); MAX_HOURS caps it at MAX_HOURS x RATE_PER_HR
#   RATE_PER_HR     USD per VM hour used for metering; for a preemptible VM use the
#                   pricing policy's max price, so metered spend is an upper bound
#   SELF_POWEROFF   1 = the VM powers itself off when done or at the cap. Only for VMs
#                   with recovery_policy=FAIL (every preemptible VM); see vm/bootstrap.sh
#   PRESET          quick | full
#   HF_TOKEN        optional, for the gated GPQA dataset
#   EVAL_EXTRA_ARGS optional, extra vm/run_eval.py flags (e.g. "--reserve-usd 0.5 --only TAG,TAG")
#   MODEL_DIR, MODEL_REPO, RESULTS_DIR  which model and results folder (default: Sarvam-105B, results)
#   BOOTSTRAP_EVAL  optional command run instead of vm/run_eval.py (e.g. "bash vm/run30.sh")
set -euo pipefail
cd "$(dirname "$0")"
IP=$(cat .vm_ip)
SSH_OPTS=(-o StrictHostKeyChecking=accept-new -o ConnectTimeout=15)
[ -n "${SSH_KEY:-}" ] && SSH_OPTS+=(-i "$SSH_KEY")
remote() { ssh "${SSH_OPTS[@]}" "user@$IP" "$@"; }

# The plugin folder used to be called sarvam_loop/, the same name as its package, so
# `python -` from the project root imported the empty folder instead. Remove it.
remote 'mkdir -p ~/sarvam-loop-eval && rm -rf ~/sarvam-loop-eval/sarvam_loop'
scp "${SSH_OPTS[@]}" -q -r ../sarvam-loop-plugin ../vm ../analysis "user@$IP:~/sarvam-loop-eval/"
# Files edited on Windows may carry CRLF line endings, which break bash on Linux.
remote "find ~/sarvam-loop-eval -type f \( -name '*.sh' -o -name '*.py' -o -name '*.toml' -o -name '*.service' \) -exec sed -i 's/\r\$//' {} +"
if [ -n "${HF_TOKEN:-}" ]; then
  # Sent over stdin so the token never appears in a command line on the VM.
  printf %s "$HF_TOKEN" | remote 'mkdir -p ~/.cache/huggingface && umask 077 && cat > ~/.cache/huggingface/token'
fi

# The VM plans against the smaller of the budget and the time cap.
RATE=${RATE_PER_HR:-1.80}
CAP_USD=$(awk -v h="${MAX_HOURS:-8}" -v r="$RATE" 'BEGIN { printf "%.2f", h * r }')
VM_BUDGET=$(awk -v b="${BUDGET_USD:-25}" -v c="$CAP_USD" 'BEGIN { printf "%.2f", (b < c ? b : c) }')
echo "VM budget \$$VM_BUDGET (budget \$${BUDGET_USD:-25}, cap ${MAX_HOURS:-8} h x \$$RATE = \$$CAP_USD), self-poweroff ${SELF_POWEROFF:-0}"
remote "cat > ~/sarvam-loop-eval/run.env" <<EOF
BUDGET_USD=$VM_BUDGET
RATE_PER_HR=$RATE
PRESET=${PRESET:-quick}
SELF_POWEROFF=${SELF_POWEROFF:-0}
POWEROFF_GRACE_MIN=${POWEROFF_GRACE_MIN:-20}
EVAL_EXTRA_ARGS="${EVAL_EXTRA_ARGS:-}"
MODEL_DIR="${MODEL_DIR:-/home/user/models/sarvam-105b-1711}"
MODEL_REPO="${MODEL_REPO:-sarvamai/sarvam-105b-1711}"
RESULTS_DIR="${RESULTS_DIR:-results}"
MODEL_BF16_FROM_F32="${MODEL_BF16_FROM_F32:-0}"
RUN30_PHASE="${RUN30_PHASE:-all}"
BOOTSTRAP_EVAL="${BOOTSTRAP_EVAL:-}"
EOF
remote 'sudo install -m 644 ~/sarvam-loop-eval/vm/sarvam-eval.service /etc/systemd/system/sarvam-eval.service \
  && sudo systemctl daemon-reload && sudo systemctl enable sarvam-eval.service \
  && sudo systemctl restart sarvam-eval.service && systemctl is-active sarvam-eval.service'
echo "Follow progress:  ssh user@$IP tail -f ~/sarvam-loop-eval/run.log"
