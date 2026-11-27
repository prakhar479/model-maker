"""Expand experiment specs into concrete jobs.

A job is one (task, target, recipe, seed, budget) evaluation. Identical jobs from
different experiments are merged and run once; the row lists every experiment
that uses it (`exps`). The job id hashes only what changes the result.
"""
from __future__ import annotations

import json
import os

from .. import SCHEMA, recipes
from ..config import stable_hash
from ..tasks.suite import select_tasks

TRAIN_KINDS = {"noise", "proxy", "sweep"}


def _job(kind, task, target, recipe, tag, seed, budget, exp, priority, params_m, own_run=False):
    spec = {"schema": SCHEMA, "kind": kind, "task": task, "target": target,
            "recipe": recipe, "seed": seed, "budget_mult": budget}
    if own_run:  # maker outputs are never merged with search/default runs, even if identical
        spec["origin"] = tag
    steps = (recipe["steps"] * budget) if recipe else 0
    bs = recipe["batch_size"] if recipe else 0
    est = params_m * (steps * bs * 60 * 6 + 320 * 40 * 2) / 1e6  # rough relative cost
    return {**spec, "id": stable_hash(spec), "recipe_tag": tag, "exps": [exp],
            "priority": priority, "est_cost": round(est, 3)}


def _artifacts_path(cfg, exp_id):
    return os.path.join(cfg["results_dir"], cfg["name"], "artifacts", f"{exp_id}.jsonl")


def expand(cfg: dict) -> list[dict]:
    jobs: dict[str, dict] = {}
    tparams = {k: v.get("params_m", 500) if isinstance(v, dict) else 500 for k, v in cfg["targets"].items()}

    def add(j):
        if j["id"] in jobs:
            old = jobs[j["id"]]
            old["exps"] = sorted(set(old["exps"]) | set(j["exps"]))
            old["priority"] = min(old["priority"], j["priority"])
        else:
            jobs[j["id"]] = j

    for e in cfg.get("experiments", []):
        kind, eid, pr = e["kind"], e["id"], e.get("priority", 5)
        scale = e.get("budget_scale", 1.0)
        if kind == "weight_write":
            continue
        tasks = select_tasks(e.get("tasks", "all"))
        targets = e.get("targets", [])
        seeds = e.get("seeds", [0])
        if kind == "base_default":
            for t in tasks:
                for tg in targets:
                    add(_job("base_eval", t, tg, None, "base", 0, 0.0, eid, pr, tparams[tg]))
                    add(_job("train_eval", t, tg, recipes.DEFAULT, "default", 0, scale, eid, pr, tparams[tg]))
        elif kind in TRAIN_KINDS:
            rs = [("default", recipes.DEFAULT)] if e.get("include_default", False) else []
            rseed = e.get("recipe_seed", int(stable_hash(eid, 8), 16))
            rs += [(f"rand{i:02d}", r) for i, r in
                   enumerate(recipes.random_recipes(e.get("random_recipes", 0), rseed))]
            for t in tasks:
                for tg in targets:
                    for tag, r in rs:
                        for b in e.get("budgets", [1.0]):
                            for s in seeds:
                                add(_job("train_eval", t, tg, r, tag, s, b * scale, eid, pr, tparams[tg]))
        elif kind == "prompted_recipe":
            path = _artifacts_path(cfg, eid)
            if not os.path.exists(path):
                continue  # LLM phase has not produced artifacts (or failed); report says so
            for line in open(path):
                a = json.loads(line)
                tag = f"maker:{a['maker']}#{a['sample']}" + ("" if a["parse_ok"] else "-fallback")
                for s in seeds:
                    add(_job("train_eval", a["task"], a["target"], a["recipe"], tag, s, scale, eid, pr,
                             tparams[a["target"]], own_run=True))
        else:
            raise ValueError(f"unknown experiment kind {kind}")
    return sorted(jobs.values(), key=lambda j: (j["priority"], j["est_cost"]))


def shard_of(job: dict, n: int) -> int:
    """Maker-output jobs stay on shard 0, which ran the LLM phase and holds the artifacts.
    Everything else is spread by job id, so the split is stable across restarts."""
    if n == 1 or "origin" in job:
        return 0
    return int(job["id"], 16) % n
