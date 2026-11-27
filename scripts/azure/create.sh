#!/usr/bin/env bash
# Create the resource group, a storage account for results, and N GPU VMs.
# Each VM gets a managed identity that can (a) write results to the storage account and
# (b) deallocate itself when its shards finish, so an idle VM never bills.
set -euo pipefail
cd "$(dirname "$0")"
source ./azure.env
az account set --subscription "$SUBSCRIPTION"
az group create -n "$RG" -l "$LOCATION" -o none
if ! az storage account show -n "$STORAGE" -g "$RG" -o none 2>/dev/null; then
  az storage account create -n "$STORAGE" -g "$RG" -l "$LOCATION" --sku Standard_LRS \
    --allow-blob-public-access false -o none
fi
KEY=$(az storage account keys list -g "$RG" -n "$STORAGE" --query "[0].value" -o tsv)
az storage container create --account-name "$STORAGE" --account-key "$KEY" -n "$CONTAINER" -o none
RG_ID=$(az group show -n "$RG" --query id -o tsv)
ST_ID=$(az storage account show -n "$STORAGE" -g "$RG" --query id -o tsv)
TOTAL=$((N_VMS * GPUS_PER_VM))
SPOT=()
if [ "$PRIORITY" = "Spot" ]; then SPOT=(--priority Spot --eviction-policy Deallocate --max-price -1); fi
for k in $(seq 0 $((N_VMS - 1))); do
  NAME="mm-$k"
  echo "creating $NAME ($VM_SIZE, $PRIORITY) ..."
  az vm create -g "$RG" -n "$NAME" --size "$VM_SIZE" --image "$IMAGE" --os-disk-size-gb "$OS_DISK_GB" \
    --admin-username "$ADMIN" --ssh-key-values "$SSH_KEY" --public-ip-sku Standard \
    --assign-identity --role "Virtual Machine Contributor" --scope "$RG_ID" \
    --tags mm=1 mm-state=setup "mm-shard-base=$((k * GPUS_PER_VM))" "mm-shard-total=$TOTAL" \
           "mm-gpus=$GPUS_PER_VM" "mm-batch=$BATCH" "mm-profile=$PROFILE" \
           "mm-blob=https://$STORAGE.blob.core.windows.net/$CONTAINER" \
    "${SPOT[@]}" -o none
  PID=$(az vm show -g "$RG" -n "$NAME" --query identity.principalId -o tsv)
  az role assignment create --assignee-object-id "$PID" --assignee-principal-type ServicePrincipal \
    --role "Storage Blob Data Contributor" --scope "$ST_ID" -o none
  IP=$(az vm show -d -g "$RG" -n "$NAME" --query publicIps -o tsv)
  echo "$NAME ready: ssh $ADMIN@$IP   (shards $((k * GPUS_PER_VM))..$((k * GPUS_PER_VM + GPUS_PER_VM - 1)) of $TOTAL)"
done
echo
echo "Next, for each VM: copy the repo, then run scripts/azure/vm_setup.sh on it (see README, Azure section)."
