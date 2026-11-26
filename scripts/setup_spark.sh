#!/usr/bin/env bash
# Start a dev container on the DGX Spark with the repo and the HF cache mounted.
#
# Use an NVIDIA PyTorch image that has native sm_121 (GB10) kernels. Check the newest
# tag at https://catalog.ngc.nvidia.com/orgs/nvidia/containers/pytorch and set IMAGE.
# `python -m mm env` prints "native_kernels_for_this_gpu": true when the image is right.
#
# Never `pip install torch` inside the container: PyPI has no CUDA 13 aarch64 build
# and it would replace the container's working one.
set -euo pipefail
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:25.10-py3}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$HOME/.cache/huggingface"
docker run --gpus all -it --rm \
  --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 \
  -v "$REPO":/workspace/modelmaker \
  -v "$HOME/.cache/huggingface":/root/.cache/huggingface \
  -e HF_TOKEN="${HF_TOKEN:-}" \
  -w /workspace/modelmaker \
  "$IMAGE" bash -lc 'pip install --no-deps -e . && pip install "transformers>=4.56" tokenizers huggingface_hub pyyaml pytest && exec bash'
