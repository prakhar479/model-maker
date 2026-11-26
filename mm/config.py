"""Batch config loading, smoke-test overrides and stable hashing."""
from __future__ import annotations

import copy
import hashlib
import json

import yaml

DEFAULTS = {
    "results_dir": "results",
    "deadline_hours": 40,
    "workers": "auto",           # "auto" = use results/bench.json recommendation, else int
    "max_attempts": 2,           # failed jobs are retried once on the next `mm run`
    "time_cap_s": 900,           # hard cap on one inner training run
    "lora_r_max": 32,
    "data": {"train_pool": 2000, "dev_n": 64, "test_n": 256, "seed": 1234},
    "eval": {"batch_size": 128, "max_new_tokens_cap": 48},
    "llm": {"backend": "hf", "batch_size": 32, "vllm": {"quantization": None,
                                                         "gpu_memory_utilization": 0.35}},
}


def stable_hash(obj, n: int = 16) -> str:
    s = json.dumps(obj, sort_keys=True, default=str)
    return hashlib.sha1(s.encode()).hexdigest()[:n]


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def load_batch(path: str) -> dict:
    with open(path) as f:
        raw = yaml.safe_load(f)
    cfg = _merge(DEFAULTS, raw)
    cfg["_path"] = path
    if "name" not in cfg:
        raise ValueError("batch config needs a `name`")
    for e in cfg.get("experiments", []):
        if "id" not in e or "kind" not in e:
            raise ValueError(f"experiment needs id and kind: {e}")
    return cfg


def smoke_overrides(cfg: dict) -> dict:
    """Shrink every experiment so the whole batch runs in minutes, end to end,
    with the real models. Catches download, memory and code errors before a 40 h run."""
    c = copy.deepcopy(cfg)
    c["name"] = cfg["name"] + "_smoke"
    c["deadline_hours"] = 0.75
    c["data"] = {**c["data"], "train_pool": 96, "dev_n": 8, "test_n": 16}
    c["smoke"] = True
    exps = []
    for e in c.get("experiments", []):
        e = copy.deepcopy(e)
        if "tasks" in e:
            e["tasks"] = {"spread": 2}
        if "targets" in e:
            e["targets"] = e["targets"][:1]
        if "random_recipes" in e:
            e["random_recipes"] = min(1, e["random_recipes"])
        if "seeds" in e:
            e["seeds"] = e["seeds"][:2] if e["kind"] == "noise" else e["seeds"][:1]
        e["budget_scale"] = 0.05   # 400 steps -> 20 steps
        if e["kind"] == "weight_write":
            e["makers"] = e["makers"][:1]
            e["functions"] = ["linear", "sum2"]
            e["samples"] = 2
            e["max_new_tokens"] = min(e.get("max_new_tokens", 700), 400)
        if e["kind"] == "prompted_recipe":
            e["samples"] = 1
        exps.append(e)
    c["experiments"] = exps
    return c
