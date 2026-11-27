#!/usr/bin/env bash
# Run on your own machine (or a tiny always-on VM) in tmux while a batch runs.
# Every 5 minutes: show each VM, and restart any spot VM that Azure evicted.
# VMs tagged done/failed/setup are left alone.
set -uo pipefail
cd "$(dirname "$0")"
source ./azure.env
az account set --subscription "$SUBSCRIPTION"
while true; do
  echo "== $(date '+%F %T')"
  az vm list -d -g "$RG" --query "[?tags.mm=='1'].[name, powerState, tags.\"mm-state\"]" -o tsv |
  while IFS=$'\t' read -r name power state; do
    echo "$name | $power | $state"
    if [ "$state" = "running" ] && [ "$power" = "VM deallocated" ]; then
      echo "   evicted -> starting $name"
      az vm start -g "$RG" -n "$name" --no-wait || echo "   no capacity yet; will retry"
    fi
  done
  [ "${1:-}" = "--once" ] && break
  sleep 300
done
