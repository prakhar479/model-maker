#!/usr/bin/env bash
# systemd ExecStart. Runs this VM's shards (one process per GPU), syncs results to Blob
# every 5 minutes, and deallocates the VM when the shards finish.
# After a spot eviction, the watcher restarts the VM; systemd starts this script again
# and every shard resumes from its ledger.
set -uo pipefail
source "$MM_VENV/bin/activate"
export AZCOPY_AUTO_LOGIN_TYPE=MSI
cd "$REPO"
mkdir -p results logs
META="http://169.254.169.254/metadata/instance/compute"
NAME=$(curl -s -H Metadata:true "$META/name?api-version=2021-02-01&format=text")
RGN=$(curl -s -H Metadata:true "$META/resourceGroupName?api-version=2021-02-01&format=text")
RES="results/$BATCH"
DEST="$BLOB_URL/$BATCH"
az login --identity -o none || echo "az login --identity failed: the VM cannot tag or deallocate itself"
az vm update -g "$RGN" -n "$NAME" --set tags.mm-state=running -o none 2>/dev/null || true

sync_up() {
  azcopy sync "$RES" "$DEST" --recursive --delete-destination=false --log-level=ERROR >> logs/sync.log 2>&1
  for f in results/bench_*.json; do [ -f "$f" ] && azcopy copy "$f" "$BLOB_URL/bench/" --overwrite=true >> logs/sync.log 2>&1; done
  azcopy copy "logs/*" "$DEST/logs/$NAME/" --overwrite=true >> logs/sync.log 2>&1
}

# Restore earlier results if this disk is new (other shards' files are harmless).
mkdir -p "$RES"
azcopy copy "$DEST/*" "$RES/" --recursive --overwrite=false --log-level=ERROR >> logs/sync.log 2>&1 || true
( while true; do sleep 300; sync_up; done ) &
SYNC=$!

export MM_CPUS=$(( $(nproc) / GPUS ))
pids=()
for g in $(seq 0 $((GPUS - 1))); do
  S=$((SHARD_BASE + g))
  CUDA_VISIBLE_DEVICES=$g python -m mm run "batches/$BATCH.yaml" --profile "$PROFILE" --shard "$S/$SHARD_TOTAL" \
    --status-file "logs/status_s$S.json" >> "logs/run_s$S.log" 2>&1 &
  pids+=($!)
done
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=1; done
kill "$SYNC" 2>/dev/null
sync_up

if [ "$rc" -ne 0 ]; then
  n=$(( $(cat logs/fail_count 2>/dev/null || echo 0) + 1 )); echo "$n" > logs/fail_count
  if [ "$n" -ge 5 ]; then
    echo "5 failed starts: marking failed and deallocating" | tee -a logs/run_vm.log
    az vm update -g "$RGN" -n "$NAME" --set tags.mm-state=failed -o none
    az vm deallocate -g "$RGN" -n "$NAME" --no-wait
    exit 0
  fi
  exit 1  # systemd restarts in 2 minutes
fi
echo "shards finished: deallocating $NAME" | tee -a logs/run_vm.log
az vm update -g "$RGN" -n "$NAME" --set tags.mm-state=done -o none
az vm deallocate -g "$RGN" -n "$NAME" --no-wait
