#!/usr/bin/env bash
# Tests vm/bootstrap.sh's run-ending rules with stubbed setup/eval/poweroff:
# a preemption (SIGTERM) must leave the run resumable, everything else must end it,
# and spend must be metered across boots. Run: bash tests/test_bootstrap.sh
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd)
pass=0; fail=0
check() { if eval "$2"; then pass=$((pass + 1)); echo "PASS $1"; else fail=$((fail + 1)); echo "FAIL $1"; fi; }

sandbox() {  # fresh project dir with the real bootstrap.sh and fake /proc files
  D=$(mktemp -d)
  mkdir -p "$D/vm"
  cp "$ROOT/vm/bootstrap.sh" "$D/vm/"
  echo "${1:-100.0} 0.0" > "$D/uptime"
  echo "${2:-boot-b}" > "$D/boot_id"
  export UPTIME_FILE="$D/uptime" BOOT_ID_FILE="$D/boot_id" POWEROFF_CMD="touch $D/poweroff.called"
  export BOOTSTRAP_SETUP=true BOOTSTRAP_EVAL=true BOOTSTRAP_ANALYZE=true
  export SELF_POWEROFF=1 POWEROFF_GRACE_MIN=0 METER_INTERVAL_S=1 RATE_PER_HR=1.80 BUDGET_USD=14.40
}
run() { bash "$D/vm/bootstrap.sh" > "$D/log" 2>&1; }

# 1. A normal run ends: ALL_DONE written, VM powers itself off, this boot is metered.
sandbox; run; rc=$?
check "normal run exits 0" '[ $rc -eq 0 ]'
check "normal run writes ALL_DONE" '[ "$(cat $D/results/ALL_DONE)" = "eval-exit-0" ]'
check "normal run powers off" '[ -f $D/poweroff.called ]'
check "boot is metered" '[ "$(cat $D/results/.meter/boot-b)" = "100.0" ]'

# 2. Preemption: SIGTERM mid-eval leaves no ALL_DONE and no poweroff, so the next boot resumes.
sandbox; export BOOTSTRAP_EVAL="sleep 3"
bash "$D/vm/bootstrap.sh" > "$D/log" 2>&1 & pid=$!
sleep 1; kill -TERM "$pid"; wait "$pid"; rc=$?
check "SIGTERM exits 143" '[ $rc -eq 143 ]'
check "SIGTERM leaves the run resumable" '[ ! -f $D/results/ALL_DONE ]'
check "SIGTERM does not power off" '[ ! -f $D/poweroff.called ]'

# 3. A later boot after ALL_DONE does nothing (setup is not run again).
sandbox; mkdir -p "$D/results"; echo "eval-exit-0" > "$D/results/ALL_DONE"
export BOOTSTRAP_SETUP="touch $D/setup.ran"; run; rc=$?
check "boot after ALL_DONE exits 0" '[ $rc -eq 0 ]'
check "boot after ALL_DONE skips setup" '[ ! -f $D/setup.ran ]'

# 4. Setup failure ends the run.
sandbox; export BOOTSTRAP_SETUP=false; run
check "setup failure writes ALL_DONE" '[ "$(cat $D/results/ALL_DONE)" = "setup-failed-1" ]'

# 5. The eval dying on its own (e.g. OOM kill, 137) ends the run instead of idling.
sandbox; export BOOTSTRAP_EVAL="bash -c 'exit 137'"; run
check "eval crash writes ALL_DONE" '[ "$(cat $D/results/ALL_DONE)" = "eval-exit-137" ]'

# 6. Spend is summed across boots: 1 h on an earlier boot + 0.5 h now at $1.80 = $2.70 >= $2.00 cap.
sandbox 1800.0 boot-new; mkdir -p "$D/results/.meter"; echo "3600.0" > "$D/results/.meter/boot-old"
export BUDGET_USD=2.00 BOOTSTRAP_EVAL="sleep 3"; run
check "cap uses spend from earlier boots" 'grep -q "metered spend \$2.70 reached the cap \$2.00" $D/log'
check "cap powers off" '[ -f $D/poweroff.called ]'

# 7. Without SELF_POWEROFF the VM never powers itself off (unsafe on RECOVER VMs).
sandbox; export SELF_POWEROFF=0; run
check "no self-poweroff when disabled" '[ ! -f $D/poweroff.called ] && [ -f $D/results/ALL_DONE ]'

echo
echo "$pass passed, $fail failed"
[ "$fail" -eq 0 ]
