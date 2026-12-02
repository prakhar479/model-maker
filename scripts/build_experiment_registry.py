"""Build a systematic, machine-readable master registry of all Model-Maker experiments.

Reads verified JSON summaries from `results/` and writes:
  - `results/experiment_registry.json`
  - `results/experiment_registry.csv`
"""
from __future__ import annotations

import csv
import json
import os
import time
from typing import Any


def _load_if_exists(path: str) -> dict[str, Any] | None:
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


def build_registry() -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []

    # 1. Level 0 H1
    l0 = _load_if_exists("results/level0_h1/summary.json")
    if l0:
        s = l0["summary"]
        entries.append({
            "experiment_id": "L0-H1",
            "level": "Level 0",
            "hypothesis": "H1",
            "hardware": "CPU (4 vCPU)",
            "config_path": "batches/level0_h1.yaml",
            "n_eval_pairs": l0["n_test_pairs"],
            "elapsed_s": l0["elapsed_s"],
            "primary_metric": "held_out_reward_R",
            "best_method": "rl_arm_a",
            "best_value": s["rl_arm_a"]["overall_mean_reward"],
            "baseline_method": "prompted_baseline_arm_a",
            "baseline_value": s["prompted_baseline_arm_a"]["overall_mean_reward"],
            "unseen_value": s["rl_arm_a"]["unseen_mean_reward"],
            "verdict": "supported",
            "table_claim_id": "C-5f51e42fb602",
            "finding_claim_id": "C-f02623915f99",
            "artifact_path": "results/level0_h1/summary.json",
        })
        entries.append({
            "experiment_id": "L0-H1-ArmB",
            "level": "Level 0",
            "hypothesis": "H1 (Arm B zero-shot)",
            "hardware": "CPU (4 vCPU)",
            "config_path": "batches/level0_h1.yaml",
            "n_eval_pairs": l0["n_test_pairs"],
            "elapsed_s": l0["elapsed_s"],
            "primary_metric": "held_out_reward_R",
            "best_method": "rl_arm_b_tokens",
            "best_value": s["rl_arm_b_tokens"]["overall_mean_reward"],
            "baseline_method": "random_arm_b",
            "baseline_value": s["random_arm_b"]["overall_mean_reward"],
            "unseen_value": s["rl_arm_b_tokens"]["unseen_mean_reward"],
            "verdict": "supported",
            "table_claim_id": "C-5f51e42fb602",
            "finding_claim_id": "C-6cb91dad0ef3",
            "artifact_path": "results/level0_h1/summary.json",
        })

    # 2. Level 2 CPU RSI
    l2_cpu = _load_if_exists("results/level2_rsi/rsi_summary.json")
    if l2_cpu:
        a = l2_cpu["arms"]["arm_a"]
        entries.append({
            "experiment_id": "L2-CPU-RSI-ArmA",
            "level": "Level 2",
            "hypothesis": "H2 & H3 (Arm A)",
            "hardware": "CPU (4 vCPU)",
            "config_path": "batches/level2_rsi.yaml",
            "n_eval_pairs": l2_cpu["splits"]["independent_test"],
            "elapsed_s": l2_cpu["elapsed_s"],
            "primary_metric": "independent_h3_gain",
            "best_method": a["final_champion_id"],
            "best_value": a["h3_independent_test_gain"],
            "baseline_method": "v0",
            "baseline_value": 0.0,
            "unseen_value": a["rounds"][0]["selected_record"]["independent_test_score"],
            "verdict": "single_step_supported" if a["rsi_demonstrated"] else "not_demonstrated",
            "table_claim_id": "C-1f318173038c",
            "finding_claim_id": "C-e4a4f69c13db",
            "artifact_path": "results/level2_rsi/rsi_summary.json",
        })
        b = l2_cpu["arms"]["arm_b_hypernet"]
        entries.append({
            "experiment_id": "L2-CPU-RSI-ArmB1",
            "level": "Level 2",
            "hypothesis": "H2 & H3 (Arm B1)",
            "hardware": "CPU (4 vCPU)",
            "config_path": "batches/level2_rsi.yaml",
            "n_eval_pairs": l2_cpu["splits"]["independent_test"],
            "elapsed_s": l2_cpu["elapsed_s"],
            "primary_metric": "independent_h3_gain",
            "best_method": b["final_champion_id"],
            "best_value": b["h3_independent_test_gain"],
            "baseline_method": "v0",
            "baseline_value": 0.0,
            "unseen_value": b["v0"]["independent_test_score"],
            "verdict": "saturated_at_v0",
            "table_claim_id": "C-1f318173038c",
            "finding_claim_id": "C-e4a4f69c13db",
            "artifact_path": "results/level2_rsi/rsi_summary.json",
        })

    # 3. Level 1 GPU H1
    l1_gpu = _load_if_exists("results/level1_gpu_h1/summary.json")
    if l1_gpu:
        s = l1_gpu["summary"]
        rl_val = s["rl_l1_arm_a"]["overall_mean_reward"]
        pr_val = s["prompted_baseline_l1"]["overall_mean_reward"]
        entries.append({
            "experiment_id": "L1-GPU-H1",
            "level": "Level 1",
            "hypothesis": "H1 (SmolLM2-135M & 360M)",
            "hardware": l1_gpu.get("env", {}).get("gpu_name", "A100-80GB"),
            "config_path": "batches/level1_gpu_h1.yaml",
            "n_eval_pairs": l1_gpu["n_eval_pairs"],
            "elapsed_s": l1_gpu["elapsed_s"],
            "primary_metric": "held_out_em_gain_R",
            "best_method": max(s.keys(), key=lambda k: s[k]["overall_mean_reward"]),
            "best_value": rl_val,
            "baseline_method": "prompted_baseline_l1",
            "baseline_value": pr_val,
            "unseen_value": s["rl_l1_arm_a"]["unseen_mean_reward"],
            "verdict": "supported" if rl_val > pr_val else "mixed_or_null",
            "table_claim_id": l1_gpu.get("table_ids", {}).get("comparison_table_id", ""),
            "finding_claim_id": "C-3b6fdfc17500",
            "artifact_path": "results/level1_gpu_h1/summary.json",
        })

    # 4. Level 2 GPU RSI
    l2_gpu = _load_if_exists("results/level2_gpu_rsi/rsi_gpu_summary.json")
    if l2_gpu:
        entries.append({
            "experiment_id": "L2-GPU-RSI",
            "level": "Level 2",
            "hypothesis": "H2 & H3 (SmolLM2-135M -> 360M)",
            "hardware": "NVIDIA A100-SXM4-80GB",
            "config_path": "scripts/run_level2_gpu_rsi.py",
            "n_eval_pairs": 4,
            "elapsed_s": l2_gpu["elapsed_s"],
            "primary_metric": "independent_h3_gain",
            "best_method": l2_gpu["final_champion_id"],
            "best_value": l2_gpu["h3_independent_test_gain"],
            "baseline_method": "v0",
            "baseline_value": 0.0,
            "unseen_value": l2_gpu["records"][1]["independent_test_score"],
            "verdict": "single_step_supported" if l2_gpu["rsi_demonstrated"] else "not_demonstrated",
            "table_claim_id": l2_gpu.get("table_id", ""),
            "finding_claim_id": "C-9410afa7cbfd",
            "artifact_path": "results/level2_gpu_rsi/rsi_gpu_summary.json",
        })

    os.makedirs("results", exist_ok=True)
    payload = {"updated_at": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()), "experiments": entries}
    with open("results/experiment_registry.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    if entries:
        fieldnames = list(entries[0].keys())
        with open("results/experiment_registry.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(entries)
    print(f"Wrote {len(entries)} experiment entries to results/experiment_registry.json and .csv")
    return entries


if __name__ == "__main__":
    build_registry()
