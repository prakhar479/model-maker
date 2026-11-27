#!/usr/bin/env bash
# Run ONCE on each VM, from inside the repo:  bash scripts/azure/vm_setup.sh
# Installs the Python env (vLLM brings a matching CUDA torch), azcopy, Azure CLI, and the
# systemd service `mm`. The service is NOT started here: run bench and smoke first.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
nvidia-smi >/dev/null || { echo "No NVIDIA driver. Use the Ubuntu-HPC image (see azure.env)."; exit 1; }
sudo apt-get update -y -q && sudo apt-get install -y -q python3-venv python3-dev tmux git unzip jq curl
if [ ! -d "$HOME/mmenv" ]; then python3 -m venv "$HOME/mmenv"; fi
source "$HOME/mmenv/bin/activate"
pip install -q -U pip
pip install -q vllm || { echo "vLLM install failed; installing plain torch (maker falls back to HF)"; pip install -q torch; }
pip install -q -e "$REPO[test]"
if ! command -v azcopy >/dev/null; then
  curl -sL https://aka.ms/downloadazcopy-v10-linux | tar xz -C /tmp
  sudo cp /tmp/azcopy_linux_amd64_*/azcopy /usr/local/bin/
fi
command -v az >/dev/null || curl -sL https://aka.ms/InstallAzureCLIDeb | sudo bash

# Read this VM's settings from its Azure tags (set by create.sh).
TAGS=$(curl -s -H Metadata:true "http://169.254.169.254/metadata/instance/compute/tagsList?api-version=2021-02-01")
tag() { echo "$TAGS" | jq -r --arg k "$1" '.[] | select(.name==$k) | .value'; }
sudo tee /etc/mm.env >/dev/null <<ENV
REPO=$REPO
MM_VENV=$HOME/mmenv
BATCH=$(tag mm-batch)
PROFILE=$(tag mm-profile)
SHARD_BASE=$(tag mm-shard-base)
SHARD_TOTAL=$(tag mm-shard-total)
GPUS=$(tag mm-gpus)
BLOB_URL=$(tag mm-blob)
HF_HOME=$HOME/.cache/huggingface
ENV
sudo tee /etc/systemd/system/mm.service >/dev/null <<UNIT
[Unit]
Description=Model-Maker batch runner (resumes after spot eviction)
After=network-online.target
Wants=network-online.target
StartLimitIntervalSec=0

[Service]
Type=simple
User=$USER
WorkingDirectory=$REPO
EnvironmentFile=/etc/mm.env
ExecStart=/bin/bash $REPO/scripts/azure/run_vm.sh
Restart=on-failure
RestartSec=120

[Install]
WantedBy=multi-user.target
UNIT
sudo systemctl daemon-reload
cat /etc/mm.env
echo
echo "Setup done. Next (inside: source ~/mmenv/bin/activate):"
echo "  python -m mm env"
echo "  python -m mm bench batches/\$BATCH.yaml --profile \$PROFILE     # once per GPU type"
echo "  python -m mm smoke batches/\$BATCH.yaml --profile \$PROFILE"
echo "  sudo systemctl enable --now mm      # start the batch; it survives reboots and evictions"
