"""Batch config loading, smoke-test overrides and stable hashing."""
from __future__ import annotations

import copy
import hashlib
import json
import os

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
    "profile_name": "default",
    # Cost guard. price is per GPU-hour (VM price / GPUs). Each shard stops starting new
    # jobs once its share of max_cost_usd is spent. Azure budget alerts stay the real guard.
    "cloud": {"price_per_gpu_hour": 0.0, "max_cost_usd": None},
    "shard": {"i": 0, "n": 1},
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


def load_batch(path: str, profile: str | None = None) -> dict:
    """defaults < batch file < hardware profile (profiles/<name>.yaml)."""
    with open(path) as f:
        raw = yaml.safe_load(f)
    cfg = _merge(DEFAULTS, raw)
    if profile:
        ppath = profile if profile.endswith(".yaml") else os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "profiles", f"{profile}.yaml")
        with open(ppath) as f:
            cfg = _merge(cfg, yaml.safe_load(f))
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
    c["shard"] = {"i": 0, "n": 1}
    c["cloud"] = {**c.get("cloud", {}), "max_cost_usd": None}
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


def shard_suffix(cfg: dict) -> str:
    sh = cfg.get("shard") or {"i": 0, "n": 1}
    return "" if sh["n"] == 1 else f".s{sh['i']}of{sh['n']}"


def parse_shard(text: str | None) -> dict:
    if not text:
        return {"i": 0, "n": 1}
    i, n = (int(x) for x in text.split("/"))
    if not (0 <= i < n):
        raise ValueError(f"bad shard {text}: need 0 <= i < n")
    return {"i": i, "n": n}
