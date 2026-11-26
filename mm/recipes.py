"""Arm A0 action space: a LoRA fine-tuning recipe."""
from __future__ import annotations

import math
import random

SPACE = {
    "lr": ("log", 1e-5, 3e-3),
    "steps": [50, 100, 200, 400],
    "batch_size": [8, 16, 32],
    "rank": [4, 8, 16, 32],
    "alpha_ratio": [0.5, 1.0, 2.0],
    "modules": ["attn", "mlp", "all"],
    "n_train": [64, 256, 1024, 2000],
    "selection": ["random", "short", "long"],
    "warmup_frac": [0.0, 0.05, 0.1],
    "weight_decay": [0.0, 0.01, 0.1],
    "schedule": ["constant", "cosine"],
}
R_MAX = max(SPACE["rank"])

DEFAULT = {
    "lr": 2e-4, "steps": 200, "batch_size": 16, "rank": 16, "alpha_ratio": 2.0,
    "modules": "all", "n_train": 1024, "selection": "random", "warmup_frac": 0.05,
    "weight_decay": 0.0, "schedule": "cosine",
}


def sample(rng: random.Random) -> dict:
    r = {}
    for k, v in SPACE.items():
        if isinstance(v, tuple):
            _, lo, hi = v
            r[k] = float(f"{math.exp(rng.uniform(math.log(lo), math.log(hi))):.3g}")
        else:
            r[k] = rng.choice(v)
    return r


def random_recipes(n: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    return [sample(rng) for _ in range(n)]


def clip(raw: dict) -> tuple[dict, int]:
    """Map a (possibly malformed) maker output into the space. Returns (recipe, n_fixed)."""
    out, fixed = {}, 0
    raw = raw if isinstance(raw, dict) else {}
    for k, v in SPACE.items():
        val = raw.get(k, None)
        if isinstance(v, tuple):
            _, lo, hi = v
            try:
                x = float(val)
                if not math.isfinite(x):
                    raise ValueError
                y = min(max(x, lo), hi)
                fixed += y != x
                out[k] = float(f"{y:.3g}")
            except (TypeError, ValueError):
                out[k], fixed = DEFAULT[k], fixed + 1
        elif val in v:
            out[k] = val
        elif all(isinstance(o, (int, float)) for o in v) and isinstance(val, (int, float)):
            out[k] = min(v, key=lambda o: abs(math.log(max(o, 1e-9)) - math.log(max(float(val), 1e-9))))
            fixed += 1
        else:
            out[k], fixed = DEFAULT[k], fixed + 1
    return out, fixed


def describe_space() -> str:
    lines = []
    for k, v in SPACE.items():
        if isinstance(v, tuple):
            lines.append(f'- "{k}": float, log-scale, {v[1]:g} to {v[2]:g}')
        else:
            lines.append(f'- "{k}": one of {v}')
    return "\n".join(lines)
