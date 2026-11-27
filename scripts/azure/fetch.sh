#!/usr/bin/env bash
# On your own machine: download all shards' results and build the bundle for the chat.
# Needs: az CLI (logged in), python with numpy + pyyaml.
set -euo pipefail
cd "$(dirname "$0")"
source ./azure.env
cd ../..
KEY=$(az storage account keys list -g "$RG" -n "$STORAGE" --query "[0].value" -o tsv)
mkdir -p results
az storage blob download-batch -d results -s "$CONTAINER" --pattern "$BATCH/*" \
  --account-name "$STORAGE" --account-key "$KEY" --overwrite -o none
az storage blob download-batch -d results -s "$CONTAINER" --pattern "bench/*" \
  --account-name "$STORAGE" --account-key "$KEY" --overwrite -o none 2>/dev/null || true
cp results/bench/*.json results/ 2>/dev/null || true
python -m mm bundle "batches/$BATCH.yaml" --profile "$PROFILE"
echo "Upload results/${BATCH}_bundle.zip to the chat."
