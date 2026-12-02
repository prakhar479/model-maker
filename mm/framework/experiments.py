"""Configuration-driven Level 0 (H1) experiment runner with logging, checkpointing, and reporting."""
from __future__ import annotations

import json
import os
import statistics
import time
from typing import Any

import torch
import yaml

from .arms import (
    ArmAExecutor,
    ArmAPolicy,
    ArmBExecutor,
    ArmBHypernetPolicy,
    ArmBTextWeightAdapter,
    ArmBWeightTokenPolicy,
)
from .baselines import (
    ConventionalLoRAImprover,
    PromptedHeuristicArmAImprover,
    RandomArmAImprover,
    RandomArmBImprover,
)
from .interfaces import EvalResult, Improver, IsolatedEvaluator, TaskBundle
from .level0_env import (
    SEEN_ARCHS,
    SEEN_FAMILIES,
    UNSEEN_ARCHS,
    UNSEEN_FAMILIES,
    TinyMLPTarget,
    build_level0_task,
    build_target_model,
)
from .rl import GRPOConfig, GRPOTrainer


def build_level0_splits(cfg: dict[str, Any]) -> dict[str, list[tuple[TinyMLPTarget, TaskBundle]]]:
    """Construct strictly disjoint train, val, and 4 held-out test regimes."""
    env = cfg["env"]
    d_in = int(env.get("input_dim", 4))
    seen_archs = list(SEEN_ARCHS.keys())
    unseen_archs = list(UNSEEN_ARCHS.keys())

    def _pairs(families, archs, task_seeds, model_seed_offset=0):
        out = []
        for fi, fam in enumerate(families):
            for ts in task_seeds:
                task = build_level0_task(fam, task_seed=ts * 100 + fi, input_dim=d_in)
                for ai, arch in enumerate(archs):
                    m_seed = model_seed_offset + ts * 31 + ai * 7 + fi
                    target = build_target_model(arch, seed=m_seed, input_dim=d_in, output_dim=1)
                    out.append((target, task))
        return out

    return {
        "train": _pairs(SEEN_FAMILIES, seen_archs, env["train_task_seeds"], model_seed_offset=0),
        "val": _pairs(SEEN_FAMILIES, seen_archs, env["val_task_seeds"], model_seed_offset=500),
        "test_seen_fam_seen_arch": _pairs(SEEN_FAMILIES, seen_archs, env["test_task_seeds"], model_seed_offset=1000),
        "test_unseen_fam_seen_arch": _pairs(UNSEEN_FAMILIES, seen_archs, env["test_task_seeds"], model_seed_offset=2000),
        "test_seen_fam_unseen_arch": _pairs(SEEN_FAMILIES, unseen_archs, env["test_task_seeds"], model_seed_offset=3000),
        "test_unseen_fam_unseen_arch": _pairs(UNSEEN_FAMILIES, unseen_archs, env["test_task_seeds"], model_seed_offset=4000),
    }


def evaluate_improver_on_splits(
    improver: Improver,
    executor,
    test_splits: dict[str, list[tuple[TinyMLPTarget, TaskBundle]]],
    eval_seed: int = 0,
    base_cache: dict[tuple[str, str], float] | None = None,
) -> list[EvalResult]:
    evaluator = IsolatedEvaluator()
    rows: list[EvalResult] = []
    for split_name, pairs in test_splits.items():
        for idx, (target, task) in enumerate(pairs):
            key = (target.model_id, task.task_id)
            b_score = base_cache.get(key) if base_cache is not None else None
            interv = improver.propose(target, task.view(), seed=eval_seed * 1000 + idx, deterministic=True)
            res = evaluator.evaluate(
                target, task, interv, executor,
                split="test", seed=eval_seed * 1000 + idx, base_score_cache=b_score,
            )
            res.extra["regime"] = split_name
            rows.append(res)
    return rows


def run_level0_h1(config_path: str) -> dict[str, Any]:
    """Run the full Level 0 H1 experiment from a YAML config."""
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    out_dir = cfg["results_dir"]
    os.makedirs(out_dir, exist_ok=True)
    ckpt_dir = os.path.join(out_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)

    t0 = time.perf_counter()
    splits = build_level0_splits(cfg)
    test_splits = {k: v for k, v in splits.items() if k.startswith("test_")}

    # Pre-compute base test scores once per (target, task) for fast, exact reward calculation
    base_cache: dict[tuple[str, str], float] = {}
    for pairs in test_splits.values():
        for target, task in pairs:
            key = (target.model_id, task.task_id)
            if key not in base_cache:
                base_cache[key] = target.score(task.test_data, task.task_type)

    arm_a_exec = ArmAExecutor()
    arm_b_exec = ArmBExecutor(warm_start_steps=0)
    arm_b_warm_exec = ArmBExecutor(warm_start_steps=15, warm_lr=1e-2)

    all_eval_rows: list[dict[str, Any]] = []
    all_curves: list[dict[str, Any]] = []

    # 1. Non-RL Baselines
    baselines = [
        (RandomArmAImprover(), arm_a_exec),
        (ConventionalLoRAImprover(), arm_a_exec),
        (PromptedHeuristicArmAImprover(), arm_a_exec),
        (RandomArmBImprover(), arm_b_exec),
    ]
    for imp, exc in baselines:
        for seed in cfg["rl_seeds"]:
            rows = evaluate_improver_on_splits(imp, exc, test_splits, eval_seed=seed, base_cache=base_cache)
            for r in rows:
                d = r.to_dict()
                d["rl_seed"] = seed
                d["regime"] = r.extra.get("regime", "")
                all_eval_rows.append(d)

    # 2. RL-Trained Model-Makers across seeds
    rl_specs = [
        ("arm_a_rl", ArmAPolicy, arm_a_exec, "rl_arm_a"),
        ("arm_b_hypernet_rl", ArmBHypernetPolicy, arm_b_exec, "rl_arm_b_hypernet"),
        ("arm_b_tokens_rl", ArmBWeightTokenPolicy, arm_b_exec, "rl_arm_b_tokens"),
    ]
    for cfg_key, pol_cls, exc, name in rl_specs:
        rcfg = cfg[cfg_key]
        for seed in cfg["rl_seeds"]:
            torch.manual_seed(seed)
            policy = pol_cls(name=f"{name}_s{seed}")
            grpo_cfg = GRPOConfig(
                iterations=int(rcfg["iterations"]),
                tasks_per_iter=int(rcfg["tasks_per_iter"]),
                group_size=int(rcfg["group_size"]),
                lr=float(rcfg["lr"]),
                entropy_coef=float(rcfg["entropy_coef"]),
                seed=int(seed),
                eval_every=int(rcfg["eval_every"]),
                checkpoint_dir=ckpt_dir,
                log_path=os.path.join(out_dir, f"{name}_s{seed}_train.jsonl"),
            )
            trainer = GRPOTrainer(policy, grpo_cfg)
            hist = trainer.train(splits["train"], val_pairs=splits["val"])
            for h in hist:
                all_curves.append({"method": name, "rl_seed": seed, **h})

            # Load best validation checkpoint if available
            best_ckpt = os.path.join(ckpt_dir, f"{policy.name}_best.pt")
            if os.path.exists(best_ckpt):
                state = torch.load(best_ckpt, weights_only=True)
                policy.load_state_dict(state["state_dict"])
            policy.name = name

            rows = evaluate_improver_on_splits(policy, exc, test_splits, eval_seed=seed, base_cache=base_cache)
            for r in rows:
                d = r.to_dict()
                d["rl_seed"] = seed
                d["regime"] = r.extra.get("regime", "")
                all_eval_rows.append(d)

            # Also evaluate Arm B1 warm-start synergy (zero-shot LoRA + 15 steps)
            if name == "rl_arm_b_hypernet":
                policy.name = "rl_arm_b_hypernet_warm15"
                w_rows = evaluate_improver_on_splits(
                    policy, arm_b_warm_exec, test_splits, eval_seed=seed, base_cache=base_cache
                )
                for r in w_rows:
                    d = r.to_dict()
                    d["rl_seed"] = seed
                    d["regime"] = r.extra.get("regime", "")
                    all_eval_rows.append(d)

    # 3. Arm B3 text-weight verification on mm/weightspace/tiny.py
    b3 = ArmBTextWeightAdapter(sgd_steps=150, n_seeds=2)
    W1 = [[0.0]] * 8
    W1[0] = [0.5]
    W1[1] = [-0.5]
    sample_json = json.dumps({"W1": W1, "b1": [0.0] * 8, "W2": [1.0, -1.0] + [0.0] * 6, "b2": 1.0})
    b3_check = b3.evaluate_text_weights("linear", sample_json)

    # Aggregate summary by method x regime
    summary = _summarize(all_eval_rows)
    elapsed_s = round(time.perf_counter() - t0, 2)

    with open(os.path.join(out_dir, "eval_rows.jsonl"), "w", encoding="utf-8") as f:
        for row in all_eval_rows:
            f.write(json.dumps(row) + "\n")
    with open(os.path.join(out_dir, "train_curves.jsonl"), "w", encoding="utf-8") as f:
        for row in all_curves:
            f.write(json.dumps(row) + "\n")

    report = {
        "name": cfg["name"],
        "elapsed_s": elapsed_s,
        "n_train_pairs": len(splits["train"]),
        "n_val_pairs": len(splits["val"]),
        "n_test_pairs": sum(len(v) for v in test_splits.values()),
        "rl_seeds": cfg["rl_seeds"],
        "summary": summary,
        "arm_b3_text_check": b3_check,
    }
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report


def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    methods = sorted({r["maker_name"] for r in rows})
    regimes = sorted({r["regime"] for r in rows})
    out: dict[str, Any] = {}
    for m in methods:
        m_rows = [r for r in rows if r["maker_name"] == m]
        # Per-seed means for std across RL seeds
        seeds = sorted({r["rl_seed"] for r in m_rows})
        seed_means = [
            sum(r["reward"] for r in m_rows if r["rl_seed"] == s)
            / max(len([r for r in m_rows if r["rl_seed"] == s]), 1)
            for s in seeds
        ]
        by_regime = {}
        for reg in regimes:
            rr = [r for r in m_rows if r["regime"] == reg]
            reg_seed_means = [
                sum(r["reward"] for r in rr if r["rl_seed"] == s)
                / max(len([r for r in rr if r["rl_seed"] == s]), 1)
                for s in seeds
            ]
            by_regime[reg] = {
                "mean_reward": round(statistics.mean(reg_seed_means), 4),
                "std_reward": round(statistics.stdev(reg_seed_means), 4) if len(reg_seed_means) > 1 else 0.0,
                "mean_new_score": round(statistics.mean([r["new_score"] for r in rr]), 4),
                "mean_base_score": round(statistics.mean([r["base_score"] for r in rr]), 4),
            }
        # Unseen aggregate (any split with unseen_fam or unseen_arch)
        unseen_rr = [r for r in m_rows if "unseen" in r["regime"]]
        unseen_seed_means = [
            sum(r["reward"] for r in unseen_rr if r["rl_seed"] == s)
            / max(len([r for r in unseen_rr if r["rl_seed"] == s]), 1)
            for s in seeds
        ]
        out[m] = {
            "overall_mean_reward": round(statistics.mean(seed_means), 4),
            "overall_std_reward": round(statistics.stdev(seed_means), 4) if len(seed_means) > 1 else 0.0,
            "unseen_mean_reward": round(statistics.mean(unseen_seed_means), 4),
            "unseen_std_reward": round(statistics.stdev(unseen_seed_means), 4) if len(unseen_seed_means) > 1 else 0.0,
            "overall_mean_new_score": round(statistics.mean([r["new_score"] for r in m_rows]), 4),
            "overall_mean_base_score": round(statistics.mean([r["base_score"] for r in m_rows]), 4),
            "valid_rate": round(sum(1 for r in m_rows if r["valid"]) / max(len(m_rows), 1), 4),
            "by_regime": by_regime,
        }
    return out
