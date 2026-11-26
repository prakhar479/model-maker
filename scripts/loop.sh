#!/usr/bin/env bash
# One full loop for batch $1 (default b00): env -> bench (once) -> smoke -> run -> bundle.
# Run inside tmux so it survives a dropped SSH session:  tmux new -s mm 'bash scripts/loop.sh b00'
set -uo pipefail
B="${1:-b00}"
CFG="batches/$B.yaml"
mkdir -p results logs
python -m mm env | tee "logs/${B}_env.txt"
[ -f results/bench.json ] || python -m mm bench "$CFG" 2>&1 | tee "logs/${B}_bench.txt"
if ! python -m mm smoke "$CFG" 2>&1 | tee "logs/${B}_smoke.txt"; then
  echo "Smoke test failed. Send logs/${B}_smoke.txt and results/${B}_smoke/summary.md back to the chat."
  exit 1
fi
python -m mm run "$CFG" 2>&1 | tee -a "logs/${B}_run.txt"
python -m mm bundle "$CFG"
echo "Upload results/${B}_bundle.zip to the chat."
