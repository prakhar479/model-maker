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
            "experiment_id": "L0-H1-ArmA",
            "level": "Level 0",
            "hypothesis": "H1 (Arm A)",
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
            "table_claim_id": "C-48bfc7cec0b9",
            "finding_claim_id": "C-6bfc408acc61",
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
            "table_claim_id": "C-48bfc7cec0b9",
            "finding_claim_id": "C-6bfc408acc61",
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
            "table_claim_id": "C-69725ec3c21d",
            "finding_claim_id": "C-700bfab9cd12",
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
            "table_claim_id": "C-69725ec3c21d",
            "finding_claim_id": "C-700bfab9cd12",
            "artifact_path": "results/level2_rsi/rsi_summary.json",
        })

    # 3. G1 Deep Level 1 (72 pairs, 3 LLMs)
    g1 = _load_if_exists("results/g1_deep_l1/summary.json")
    if g1:
        s = g1["summary"]
        entries.append({
            "experiment_id": "G1-Deep-L1-ArmA",
            "level": "Level 1",
            "hypothesis": "H1 (24 tasks x 3 LLMs)",
            "hardware": g1.get("env", {}).get("gpu_name", "NVIDIA A100-SXM4-80GB"),
            "config_path": "batches/level1_g1_deep.yaml",
            "n_eval_pairs": g1["n_eval_pairs"],
            "elapsed_s": g1["elapsed_s"],
            "primary_metric": "held_out_em_gain_R",
            "best_method": max(s.keys(), key=lambda k: s[k]["overall_mean_reward"]),
            "best_value": s["rl_g1_arm_a"]["overall_mean_reward"],
            "baseline_method": "heuristic_arm_a",
            "baseline_value": s["heuristic_arm_a"]["overall_mean_reward"],
            "unseen_value": s["rl_g1_arm_a"]["unseen_mean_reward"],
            "verdict": "mixed_cross_arch_gap",
            "table_claim_id": g1.get("table_ids", {}).get("comparison_table_id", "C-62f3410d9b56"),
            "finding_claim_id": "C-989751ebb593",
            "artifact_path": "results/g1_deep_l1/summary.json",
        })

    # 4. G2 RL Arm B on SmolLM2-135M
    g2 = _load_if_exists("results/g2_arm_b_llm/summary.json")
    if g2:
        s = g2["summary"]
        entries.append({
            "experiment_id": "G2-ArmB-135M",
            "level": "Level 1",
            "hypothesis": "H1 (Arm B zero-shot & warm-start)",
            "hardware": g2.get("env", {}).get("gpu_name", "NVIDIA L4"),
            "config_path": "scripts/run_g2_arm_b_llm.py",
            "n_eval_pairs": 24,
            "elapsed_s": g2["elapsed_s"],
            "primary_metric": "held_out_em_gain_R",
            "best_method": "rl_arm_b_warm20",
            "best_value": s["rl_arm_b_warm20"]["overall_mean_reward"],
            "baseline_method": "cold_lora_20",
            "baseline_value": s["cold_lora_20"]["overall_mean_reward"],
            "unseen_value": s["rl_arm_b_zeroshot"]["unseen_mean_reward"],
            "verdict": "supported",
            "table_claim_id": g2.get("table_ids", {}).get("comparison_table_id", "C-fb023428e8b0"),
            "finding_claim_id": "C-28685cd3c2a1",
            "artifact_path": "results/g2_arm_b_llm/summary.json",
        })

    # 5. G2-Transfer (Zero-shot cross-model transfer)
    g2t = _load_if_exists("results/g2_arm_b_transfer/summary.json")
    if g2t:
        s = g2t["summary"]
        entries.append({
            "experiment_id": "G2-Transfer-ArmB",
            "level": "Level 1",
            "hypothesis": "H1 (Single-arch Arm B transfer)",
            "hardware": "NVIDIA L4",
            "config_path": "scripts/run_g2_transfer.py",
            "n_eval_pairs": g2t["n_pairs"],
            "elapsed_s": g2t["elapsed_s"],
            "primary_metric": "held_out_em_gain_R",
            "best_method": "rl_arm_b_zeroshot",
            "best_value": s["rl_arm_b_zeroshot"]["overall_mean_reward"],
            "baseline_method": "naive_1step_lora",
            "baseline_value": s["naive_1step_lora"]["overall_mean_reward"],
            "unseen_value": s["rl_arm_b_zeroshot"]["overall_mean_reward"],
            "verdict": "negative_vs_naive_1step",
            "table_claim_id": g2t.get("table_ids", {}).get("comparison_table_id", "C-8584391437cc"),
            "finding_claim_id": "C-a845c88029a0",
            "artifact_path": "results/g2_arm_b_transfer/summary.json",
        })

    # 6. G4 Multi-Architecture RL Arm B
    g4 = _load_if_exists("results/g4_multimodel_arm_b/summary.json")
    if g4:
        s = g4["summary"]
        entries.append({
            "experiment_id": "G4-MultiArch-ArmB",
            "level": "Level 1",
            "hypothesis": "H1 (Multi-arch Arm B transfer)",
            "hardware": "NVIDIA L4",
            "config_path": "scripts/run_g4_multimodel_arm_b.py",
            "n_eval_pairs": g4["n_pairs"],
            "elapsed_s": g4["elapsed_s"],
            "primary_metric": "held_out_em_gain_R",
            "best_method": "rl_arm_b_multimodel_zeroshot",
            "best_value": s["rl_arm_b_multimodel_zeroshot"]["overall_mean_reward"],
            "baseline_method": "naive_1step_lora",
            "baseline_value": s["naive_1step_lora"]["overall_mean_reward"],
            "unseen_value": s["rl_arm_b_multimodel_zeroshot"]["by_model"]["smollm2-360m"]["mean_reward"],
            "verdict": "supported",
            "table_claim_id": g4.get("table_ids", {}).get("comparison_table_id", "C-39523e9994c8"),
            "finding_claim_id": "C-26a9d2db43a3",
            "artifact_path": "results/g4_multimodel_arm_b/summary.json",
        })

    # 7. G3 4-Round Curriculum Level 2 GPU RSI
    g3 = _load_if_exists("results/g3_deep_rsi/summary.json")
    if g3:
        entries.append({
            "experiment_id": "G3-Deep-L2-RSI",
            "level": "Level 2",
            "hypothesis": "H2 & H3 (4-round GPU RSI)",
            "hardware": "NVIDIA A100-SXM4-80GB",
            "config_path": "scripts/run_g3_deep_rsi.py",
            "n_eval_pairs": 16,
            "elapsed_s": g3["elapsed_s"],
            "primary_metric": "independent_h3_gain",
            "best_method": g3["final_champion_id"],
            "best_value": g3["h3_independent_test_gain"],
            "baseline_method": "v0",
            "baseline_value": 0.0,
            "unseen_value": g3["records"][0]["independent_test_score"],
            "verdict": "zero_promotions_high_v0_val",
            "table_claim_id": "C-16a507d769ac",
            "finding_claim_id": "C-f3036b96ba8d",
            "artifact_path": "results/g3_deep_rsi/summary.json",
        })

    # 8. G5 Part A (Qwen3-4B Prompted Maker) & Part B (E09 Arm B3)
    g5 = _load_if_exists("results/g5_prompted_e09/summary.json")
    if g5:
        pa = g5["part_a"]
        entries.append({
            "experiment_id": "G5-PartA-Qwen3-4B",
            "level": "Level 1",
            "hypothesis": "Prompted LLM Maker Scaling",
            "hardware": "NVIDIA A100-SXM4-80GB",
            "config_path": "scripts/run_g5_prompted_and_e09.py",
            "n_eval_pairs": pa["n_pairs"],
            "elapsed_s": None,
            "primary_metric": "held_out_em_gain_R",
            "best_method": "qwen3_4b_prompted",
            "best_value": pa["overall"]["mean_reward"],
            "baseline_method": "rl_g1_arm_a",
            "baseline_value": 0.6832,
            "unseen_value": pa["unseen_tasks_all_models"]["mean_reward"],
            "verdict": "qwen3_4b_leads_clean_72p",
            "table_claim_id": g5.get("table_ids", {}).get("part_a_table_id", "C-c812781fce56"),
            "finding_claim_id": "C-8ea90b84f45e",
            "artifact_path": "results/g5_prompted_e09/summary.json",
        })
        pb = g5["part_b"]
        entries.append({
            "experiment_id": "G5-PartB-E09-ArmB3",
            "level": "Level 0/1",
            "hypothesis": "E09 Text Weight Writing (Arm B3)",
            "hardware": "NVIDIA A100-SXM4-80GB",
            "config_path": "scripts/run_g5_prompted_and_e09.py",
            "n_eval_pairs": pb["overall_n_samples"],
            "elapsed_s": None,
            "primary_metric": "beats_rand_rate_of_parsed",
            "best_method": "qwen3-4b",
            "best_value": pb["by_maker"]["qwen3-4b"]["beats_rand_rate_of_parsed"],
            "baseline_method": "qwen3-1.7b",
            "baseline_value": pb["by_maker"]["qwen3-1.7b"]["beats_rand_rate_of_parsed"],
            "unseen_value": pb["by_maker"]["qwen3-4b"]["parse_rate"],
            "verdict": "gate_passed_4b_only",
            "table_claim_id": g5.get("table_ids", {}).get("part_b_table_id", "C-877b6a56d2a5"),
            "finding_claim_id": "C-d01ce472cc27",
            "artifact_path": "results/g5_prompted_e09/summary.json",
        })

    # 9. G6 Noisy/Hard Level 1 Stress Test
    g6 = _load_if_exists("results/g6_noisy_hard_l1/summary.json")
    if g6:
        s = g6["summary"]
        entries.append({
            "experiment_id": "G6-Noisy-Hard-L1",
            "level": "Level 1",
            "hypothesis": "H1 (Noisy/scarce non-saturating)",
            "hardware": "NVIDIA A100-SXM4-80GB",
            "config_path": "scripts/run_g6_noisy_hard_l1.py",
            "n_eval_pairs": g6["n_pairs"],
            "elapsed_s": g6["elapsed_s"],
            "primary_metric": "noisy_subset_em_gain_R",
            "best_method": "rl_noisy_arm_a",
            "best_value": s["rl_noisy_arm_a"]["noisy_subset_reward"],
            "baseline_method": "heuristic_arm_a",
            "baseline_value": s["heuristic_arm_a"]["noisy_subset_reward"],
            "unseen_value": s["rl_noisy_arm_a"]["unseen_reward"],
            "verdict": "supported_trim_unablated",
            "table_claim_id": g6.get("table_ids", {}).get("comparison_table_id", "C-a55e9d94c15b"),
            "finding_claim_id": "C-7e4e21798f0d",
            "artifact_path": "results/g6_noisy_hard_l1/summary.json",
        })

    # 10. G7 Multi-Architecture RL Arm A + Geometry Ablation
    g7 = _load_if_exists("results/g7_multimodel_arm_a/summary.json")
    if g7:
        s = g7["summary"]
        entries.append({
            "experiment_id": "G7-MultiArch-ArmA",
            "level": "Level 1",
            "hypothesis": "H1 (Multi-arch Arm A + geometry ablation)",
            "hardware": g7.get("env", {}).get("gpu_name", "NVIDIA A100-SXM4-80GB"),
            "config_path": "scripts/run_g7_multimodel_arm_a.py",
            "n_eval_pairs": g7["n_eval_pairs"],
            "elapsed_s": g7["elapsed_s"],
            "primary_metric": "held_out_em_gain_R",
            "best_method": "rl_g7_multimodel_geom",
            "best_value": s["rl_g7_multimodel_geom"]["overall_mean_reward"],
            "baseline_method": "rl_g7_multimodel_nogeom",
            "baseline_value": s["rl_g7_multimodel_nogeom"]["overall_mean_reward"],
            "unseen_value": s["rl_g7_multimodel_geom"]["by_model"]["smollm2-360m"]["mean_reward"],
            "verdict": "geom_ablation_supported_no_sig_diff_vs_heuristic",
            "table_claim_id": g7.get("table_ids", {}).get("comparison_table_id", ""),
            "finding_claim_id": "C-551a57b5cf23",
            "artifact_path": "results/g7_multimodel_arm_a/summary.json",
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
