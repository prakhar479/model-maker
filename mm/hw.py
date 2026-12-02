"""Runtime setup, environment report and micro-benchmarks.

Tuned for the NVIDIA DGX Spark (GB10, sm_121, 128 GB unified LPDDR5X, 273 GB/s):
- bf16 weights, TF32 matmuls, PyTorch SDPA attention (no flash-attn / bitsandbytes,
  which often lack aarch64 + sm_121 builds).
- expandable_segments allocator to limit fragmentation when many small jobs share one GPU.
- torch.compile stays OFF by default: Triton support for sm_121 is still patchy.
  `mm bench` tests it and reports whether it works on your image.
"""
from __future__ import annotations

import importlib
import json
import os
import platform
import subprocess
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def setup_runtime(num_threads: int | None = None):
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    import torch

    if num_threads:
        torch.set_num_threads(int(num_threads))
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    return torch


def get_device():
    import torch

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def model_dtype():
    import torch

    return torch.bfloat16 if torch.cuda.is_available() else torch.float32


def git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT,
                             capture_output=True, text=True, timeout=5)
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=REPO_ROOT,
                               capture_output=True, text=True, timeout=5).stdout.strip()
        return (out.stdout.strip() or "unknown") + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def _version(mod: str):
    try:
        m = importlib.import_module(mod)
        return getattr(m, "__version__", "installed")
    except Exception as e:  # noqa: BLE001
        return f"missing ({type(e).__name__})"


def env_report() -> dict:
    import torch

    r = {
        "python": platform.python_version(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "transformers": _version("transformers"),
        "vllm": _version("vllm"),
        "numpy": _version("numpy"),
        "git_commit": git_commit(),
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        cap = torch.cuda.get_device_capability(0)
        arch_list = torch.cuda.get_arch_list()
        r.update({
            "gpu_name": p.name,
            "capability": f"{cap[0]}.{cap[1]}",
            "gpu_total_mem_gb": round(p.total_memory / 2**30, 1),
            "sm_count": p.multi_processor_count,
            "torch_arch_list": arch_list,
            "native_kernels_for_this_gpu": f"sm_{cap[0]}{cap[1]}" in arch_list,
        })
        try:
            smi = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                 capture_output=True, text=True, timeout=10)
            r["driver"] = smi.stdout.strip()
        except Exception:
            r["driver"] = "unknown"
    return r


def microbench() -> dict:
    """Measure what this box actually delivers: bf16 matmul, memory copy bandwidth,
    SDPA, and whether torch.compile works."""
    import torch
    import torch.nn.functional as F

    dev = get_device()
    cuda = dev.type == "cuda"
    res: dict = {}

    def sync():
        if cuda:
            torch.cuda.synchronize()

    # Matmul throughput.
    n = 8192 if cuda else 512
    dt = torch.bfloat16 if cuda else torch.float32
    a = torch.randn(n, n, device=dev, dtype=dt)
    b = torch.randn(n, n, device=dev, dtype=dt)
    for _ in range(3):
        a @ b
    sync()
    iters = 20 if cuda else 3
    t = time.perf_counter()
    for _ in range(iters):
        a @ b
    sync()
    res["matmul_tflops"] = round(2 * n**3 * iters / (time.perf_counter() - t) / 1e12, 2)
    res["matmul_dtype"] = str(dt)
    del a, b

    # Copy bandwidth (read + write).
    nbytes = 2 * 2**30 if cuda else 64 * 2**20
    x = torch.empty(nbytes // 4, device=dev, dtype=torch.float32)
    y = torch.empty_like(x)
    y.copy_(x)
    sync()
    iters = 10 if cuda else 3
    t = time.perf_counter()
    for _ in range(iters):
        y.copy_(x)
    sync()
    res["copy_bandwidth_gbs"] = round(2 * nbytes * iters / (time.perf_counter() - t) / 1e9, 1)
    del x, y

    # SDPA.
    try:
        q = torch.randn(8, 8, 256, 64, device=dev, dtype=dt)
        F.scaled_dot_product_attention(q, q, q, is_causal=True)
        sync()
        res["sdpa"] = "ok"
    except Exception as e:  # noqa: BLE001
        res["sdpa"] = f"fail: {type(e).__name__}: {str(e)[:200]}"

    # torch.compile (Triton). Expected to be fragile on sm_121.
    try:
        f = torch.compile(lambda z: F.gelu(z) * 2.0)
        t = time.perf_counter()
        f(torch.randn(4096, device=dev))
        sync()
        res["torch_compile"] = f"ok ({time.perf_counter() - t:.1f}s first call)"
    except Exception as e:  # noqa: BLE001
        res["torch_compile"] = f"fail: {type(e).__name__}: {str(e)[:200]}"
    if cuda:
        torch.cuda.empty_cache()
    return res


def write_json(path: str, obj) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=str)
