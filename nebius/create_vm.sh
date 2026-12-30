#!/usr/bin/env bash
# Creates one NVIDIA RTX PRO 6000 Blackwell VM (96 GB) for the eval. Billing starts now.
# Needs: Nebius CLI with a profile (nebius profile create), jq, an SSH key.
# Run from WSL, Linux or macOS.
set -euo pipefail
cd "$(dirname "$0")"

VM_NAME=${VM_NAME:-sarvam-loop-eval}
PLATFORM=${PLATFORM:-gpu-rtx6000}   # us-central1. In eu-south1 or uk-south2 use gpu-rtx6000-a
PRESET=${PRESET:-1gpu-24vcpu-218gb}
DISK_GB=${DISK_GB:-200}             # 65 GB weights + venv + datasets
IMAGE_FAMILY=${IMAGE_FAMILY:-ubuntu24.04-cuda13.0}
SSH_PUBKEY=${SSH_PUBKEY:-$HOME/.ssh/id_ed25519.pub}

if [ -f .vm_id ]; then
  echo "A VM is already recorded in nebius/.vm_id ($(cat .vm_id)). Run ./delete_vm.sh first."
  exit 1
fi
[ -f "$SSH_PUBKEY" ] || { echo "No SSH public key at $SSH_PUBKEY (create one: ssh-keygen -t ed25519)"; exit 1; }
command -v jq >/dev/null || { echo "jq is required (sudo apt install jq)"; exit 1; }

USER_DATA=$(jq -Rrs '.' <<EOF
#cloud-config
users:
  - name: user
    sudo: ALL=(ALL) NOPASSWD:ALL
    shell: /bin/bash
    ssh_authorized_keys:
      - $(cat "$SSH_PUBKEY")
EOF
)

echo "Creating $VM_NAME: $PLATFORM / $PRESET, ${DISK_GB} GiB boot disk, image $IMAGE_FAMILY"
VM_ID=$(nebius compute instance create \
  --name "$VM_NAME" \
  --resources-platform "$PLATFORM" \
  --resources-preset "$PRESET" \
  --boot-disk-managed-disk-name "$VM_NAME-boot" \
  --boot-disk-managed-disk-type network_ssd \
  --boot-disk-managed-disk-size-gibibytes "$DISK_GB" \
  --boot-disk-managed-disk-block-size-bytes 4096 \
  --boot-disk-managed-disk-source-image-family-image-family "$IMAGE_FAMILY" \
  --boot-disk-attach-mode READ_WRITE \
  --cloud-init-user-data "$USER_DATA" \
  --network-interfaces '[{"name": "eth0", "ip_address": {}, "public_ip_address": {}}]' \
  --format jsonpath='{.metadata.id}')
echo "$VM_ID" > .vm_id
date +%s > .vm_created_at
echo "VM id $VM_ID (billing has started)"

IP=""
for _ in $(seq 1 60); do
  IP=$(nebius compute instance get --id "$VM_ID" --format json \
    | jq -r '(.status.network_interfaces[0].public_ip_address.address // empty) | split("/")[0]')
  [ -n "$IP" ] && break
  sleep 10
done
[ -n "$IP" ] || { echo "No public IP after 10 min; check the Nebius console."; exit 1; }
echo "$IP" > .vm_ip

echo "Waiting for SSH on $IP ..."
for _ in $(seq 1 60); do
  if ssh -o StrictHostKeyChecking=accept-new -o ConnectTimeout=5 -o BatchMode=yes "user@$IP" true 2>/dev/null; then
    echo "Ready: ssh user@$IP"
    exit 0
  fi
  sleep 10
done
echo "SSH did not come up after 10 min. The VM is still billing: check it or run ./delete_vm.sh"
exit 1
