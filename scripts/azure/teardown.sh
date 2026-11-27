#!/usr/bin/env bash
# Delete the VMs (results stay in the storage account). Use --all to delete everything.
set -euo pipefail
cd "$(dirname "$0")"
source ./azure.env
if [ "${1:-}" = "--all" ]; then
  read -r -p "Delete resource group $RG and ALL results in it? [y/N] " a
  [ "$a" = "y" ] && az group delete -n "$RG" --yes --no-wait
  exit 0
fi
for n in $(az vm list -g "$RG" --query "[?tags.mm=='1'].name" -o tsv); do
  echo "deleting $n"
  az vm delete -g "$RG" -n "$n" --yes -o none
done
echo "VMs deleted. Disks and public IPs: check the portal (or use --all)."
