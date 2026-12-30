#!/usr/bin/env bash
# Deletes the eval VM and its VM-managed boot disk. Anything not copied off the VM is lost.
set -euo pipefail
cd "$(dirname "$0")"
VM_ID=$(cat .vm_id)
read -r -p "Delete VM $VM_ID and its boot disk? Results not copied to ../results are lost. [y/N] " answer
[ "$answer" = "y" ] || { echo "Not deleted."; exit 1; }
nebius compute instance delete --id "$VM_ID"
rm -f .vm_id .vm_ip .vm_created_at
echo "Deleted. Check the console's Compute > Disks page: no '${VM_NAME:-sarvam-loop-eval}-boot' disk should remain."
