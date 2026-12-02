"""Experiment G2-Transfer: Zero-Shot Cross-Model Transfer of RL Arm B Hypernet to Unseen LLMs.

Takes the `Level1ArmBHypernet` trained strictly on `SmolLM2-135M` x 12 seen tasks
(`results/g2_arm_b_llm/rl_arm_b_hypernet_135m.pt`) and evaluates it WITHOUT ANY RETRAINING on:
  - Unseen `SmolLM2-360M` (32 layers, 2.7x larger) x 24 tasks
  - Unseen `Qwen/Qwen3-0.6B-Base` (28 layers, 4.4x larger, unseen architecture/tokenizer) x 24 tasks
Total: 48 cross-model held-out test pairs!
"""
from __future__ import annotations

import asyncio
import json
import os
import statistics
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
import torch
import yaml
from tqdm import tqdm

import qualia
from qualia import colors

from mm import data as mm_data
from mm import lora, recipes
from mm.evaluate import evaluate as lm_evaluate
from mm.executors.recipe_lora import train as lm_train
from mm.framework.level1_llm import apply_level1_arm_b_lora_delta, extract_lm_task_features
from mm.hw import get_device, setup_runtime
from mm.targets import LoadedTarget
from mm.tasks.suite import build_task
from scripts.run_g2_arm_b_llm import (
    Level1ArmBHypernet,
    METHOD_META,
    apply_synthesized_lora,
    compute_train_gradient_sketch,
    eval_dev_nll,
    warm_finetune_from_current_lora,
)


def plot_g2_transfer(summary: dict, out_dir: str) -> tuple[str, str]:
    groups = [
        ("smollm2-360m|seen", "SmolLM2-360M\nSeen (12)"),
        ("smollm2-360m|unseen", "SmolLM2-360M\nUnseen (12)"),
        ("qwen3-0.6b|seen", "Qwen3-0.6B\nSeen (12)"),
        ("qwen3-0.6b|unseen", "Qwen3-0.6B\nUnseen (12)"),
    ]
    x = np.arange(len(groups))
    width = 0.80 / len(METHOD_META)
    fig, ax = plt.subplots(figsize=(10.5, 4.6), constrained_layout=True)
    for i, (m_key, m_lbl, col) in enumerate(METHOD_META):
        vals = [summary[m_key]["by_group"][gk]["mean_reward"] for gk, _ in groups]
        offset = (i - (len(METHOD_META) - 1) / 2.0) * width
        ax.bar(x + offset, vals, width * 0.9, label=m_lbl, color=col, edgecolor="none")
    ax.axhline(0.0, color="#666666", linewidth=0.9, linestyle="--")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in groups])
    ax.set_ylabel("Mean held-out exact-match gain  R = Acc(T', τ) − Acc(T, τ)")
    ax.set_title("Experiment G2-Transfer: Zero-Shot Arm B Transfer from 135M to Unseen 360M & Qwen3-0.6B")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, frameon=False, fontsize=8.8)
    qualia.style(fig)

    svg_path = os.path.join(out_dir, "fig_g2_transfer.svg")
    png_path = os.path.join(out_dir, "fig_g2_transfer.png")
    qualia.save_figure(fig, svg_path)
    fig.savefig(png_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return svg_path, png_path


async def record_transfer_tables(summary: dict, paired: dict) -> dict[str, str]:
    tbl = qualia.table(
        "g2-arm-b-transfer-comparison",
        title="Experiment G2-Transfer zero-shot Arm B transfer to SmolLM2-360M and Qwen3-0.6B",
        replace_own=True,
    )
    recs, rids = [], []
    for m_key, m_lbl, _ in METHOD_META:
        s = summary[m_key]
        bg = s["by_group"]
        recs.append({
            "method": m_key,
            "label": m_lbl,
            "overall_reward": float(s["overall_mean_reward"]),
            "smollm2_360m_seen": float(bg["smollm2-360m|seen"]["mean_reward"]),
            "smollm2_360m_unseen": float(bg["smollm2-360m|unseen"]["mean_reward"]),
            "qwen3_06b_seen": float(bg["qwen3-0.6b|seen"]["mean_reward"]),
            "qwen3_06b_unseen": float(bg["qwen3-0.6b|unseen"]["mean_reward"]),
            "mean_nll_drop": float(s["mean_nll_drop"]),
        })
        rids.append(f"g2t:{m_key}")
    r1 = await tbl.write(recs, row_ids=rids)
    await tbl.flush()

    ptbl = qualia.table(
        "g2-arm-b-transfer-paired",
        title="Experiment G2-Transfer paired statistical tests (48 unseen-model pairs)",
        replace_own=True,
    )
    precs, prids = [], []
    for k, v in paired.items():
        precs.append({"comparison": k, **{kk: float(vv) for kk, vv in v.items()}})
        prids.append(f"g2tp:{k}")
    r2 = await ptbl.write(precs, row_ids=prids)
    await ptbl.flush()
    return {"comparison_table_id": r1.get("table_id", ""), "paired_table_id": r2.get("table_id", "")}


def main():
    setup_runtime()
    with open("batches/level1_g1_deep.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    out_dir = "results/g2_arm_b_transfer"
    os.makedirs(out_dir, exist_ok=True)
    dev = get_device()
    seed = 42
    t0 = time.perf_counter()

    seen_tids = list(cfg["tasks"]["seen"])
    unseen_tids = list(cfg["tasks"]["unseen"])
    all_tids = seen_tids + unseen_tids
    dcfg = cfg["data"]
    tasks = {
        tid: build_task(tid, dcfg["train_pool"], dcfg["dev_n"], dcfg["test_n"], dcfg["seed"])
        for tid in all_tids
    }

    policy = Level1ArmBHypernet(context_dim=28, hidden_dim=64)
    policy.load_state_dict(torch.load("results/g2_arm_b_llm/rl_arm_b_hypernet_135m.pt", weights_only=True)["state_dict"])
    policy.eval()

    eval_rows = []
    for tname in ("smollm2-360m", "qwen3-0.6b"):
        target = LoadedTarget(tname, cfg["targets"][tname]["hf"], recipes.R_MAX)
        pools_tr = {tid: mm_data.encode(target.tok, tasks[tid], tasks[tid].train) for tid in all_tids}
        pools_te = {tid: mm_data.encode(target.tok, tasks[tid], tasks[tid].test) for tid in all_tids}

        for tid in tqdm(all_tids, desc=f"G2-Transfer-{tname}"):
            task = tasks[tid]
            split_tag = "unseen" if tid in unseen_tids else "seen"
            gkey = f"{tname}|{split_tag}"
            lora.disable(target.handles)
            b_acc, _ = lm_evaluate(target, task, task.test, 64, 32, dev)
            b_nll = eval_dev_nll(target, pools_te[tid], dev)
            t_feat = extract_lm_task_features(target, task.view())
            sk = compute_train_gradient_sketch(target, pools_tr[tid], rank=8, seed=seed, dev=dev, n_sketch=48)
            ctx = torch.cat([t_feat, sk["norm_feats"]], dim=0)

            # 1. Random Arm B
            apply_level1_arm_b_lora_delta(target, rank=8, scale=0.5, seed=seed + hash(tid) % 1000, modules="all")
            acc, _ = lm_evaluate(target, task, task.test, 64, 32, dev)
            nll = eval_dev_nll(target, pools_te[tid], dev)
            eval_rows.append({"method": "random_arm_b", "target": tname, "task": tid, "group": gkey, "base_acc": b_acc, "new_acc": acc, "reward": acc - b_acc, "nll_drop": b_nll - nll})

            # 2. Naive 1-step LoRA
            apply_synthesized_lora(target, sk, torch.full((12,), -2.2))
            acc, _ = lm_evaluate(target, task, task.test, 64, 32, dev)
            nll = eval_dev_nll(target, pools_te[tid], dev)
            eval_rows.append({"method": "naive_1step_lora", "target": tname, "task": tid, "group": gkey, "base_acc": b_acc, "new_acc": acc, "reward": acc - b_acc, "nll_drop": b_nll - nll})

            # 3. RL Arm B Hypernet (zero-shot transferred from 135M!)
            with torch.no_grad():
                code_rl, _, _ = policy.sample_code(ctx, deterministic=True)
            apply_synthesized_lora(target, sk, code_rl)
            acc, _ = lm_evaluate(target, task, task.test, 64, 32, dev)
            nll = eval_dev_nll(target, pools_te[tid], dev)
            eval_rows.append({"method": "rl_arm_b_zeroshot", "target": tname, "task": tid, "group": gkey, "base_acc": b_acc, "new_acc": acc, "reward": acc - b_acc, "nll_drop": b_nll - nll})

            # 4. RL Arm B + 20 LoRA steps
            warm_finetune_from_current_lora(target, pools_tr[tid], steps=20, lr=5e-4, seed=seed, dev=dev)
            acc, _ = lm_evaluate(target, task, task.test, 64, 32, dev)
            nll = eval_dev_nll(target, pools_te[tid], dev)
            eval_rows.append({"method": "rl_arm_b_warm20", "target": tname, "task": tid, "group": gkey, "base_acc": b_acc, "new_acc": acc, "reward": acc - b_acc, "nll_drop": b_nll - nll})

            # 5. Cold-start LoRA (20 steps)
            rec20 = dict(recipes.DEFAULT, steps=20, lr=5e-4, rank=8, alpha_ratio=2.0, modules="all", n_train=256, batch_size=16, weight_decay=0.01)
            lm_train(target, pools_tr[tid], rec20, seed=seed, budget_mult=1.0, time_cap_s=30.0, device=dev)
            acc, _ = lm_evaluate(target, task, task.test, 64, 32, dev)
            nll = eval_dev_nll(target, pools_te[tid], dev)
            eval_rows.append({"method": "cold_lora_20", "target": tname, "task": tid, "group": gkey, "base_acc": b_acc, "new_acc": acc, "reward": acc - b_acc, "nll_drop": b_nll - nll})

        del target, pools_tr, pools_te
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    groups = sorted({r["group"] for r in eval_rows})
    summary = {}
    for m_key, _, _ in METHOD_META:
        mr = [r for r in eval_rows if r["method"] == m_key]
        bg = {g: {"mean_reward": round(statistics.mean([x["reward"] for x in mr if x["group"] == g]), 4)} for g in groups}
        summary[m_key] = {
            "overall_mean_reward": round(statistics.mean([x["reward"] for x in mr]), 4),
            "mean_nll_drop": round(statistics.mean([x["nll_drop"] for x in mr]), 4),
            "by_group": bg,
        }

    by_m = {m: {(r["target"], r["task"]): r["reward"] for r in eval_rows if r["method"] == m} for m, _, _ in METHOD_META}
    keys = sorted(by_m["rl_arm_b_zeroshot"].keys())
    paired = {}
    for a, b in [
        ("rl_arm_b_zeroshot", "random_arm_b"),
        ("rl_arm_b_zeroshot", "naive_1step_lora"),
        ("rl_arm_b_warm20", "cold_lora_20"),
    ]:
        xa = np.array([by_m[a][k] for k in keys])
        xb = np.array([by_m[b][k] for k in keys])
        diff = xa - xb
        _, p_t = stats.ttest_rel(xa, xb)
        try:
            _, p_w = stats.wilcoxon(diff)
        except ValueError:
            p_w = 1.0
        paired[f"{a}_vs_{b}"] = {
            "n_pairs": len(keys),
            "mean_diff": round(float(diff.mean()), 4),
            "win_rate": round(float((diff > 0).mean()), 4),
            "p_ttest": round(float(p_t), 6) if np.isfinite(p_t) else 1.0,
            "p_wilcoxon": round(float(p_w), 6),
        }

    with open(os.path.join(out_dir, "eval_rows.jsonl"), "w", encoding="utf-8") as f:
        for r in eval_rows:
            f.write(json.dumps(r) + "\n")
    svg, png = plot_g2_transfer(summary, out_dir)
    table_ids = asyncio.run(record_transfer_tables(summary, paired))

    report = {
        "name": "g2_arm_b_transfer",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "n_pairs": len(keys),
        "summary": summary,
        "paired_tests": paired,
        "table_ids": table_ids,
        "figures": [svg, png],
    }
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n=== EXPERIMENT G2-TRANSFER (48 UNSEEN-MODEL PAIRS: 360M & QWEN3-0.6B) ===")
    print(f"Elapsed: {report['elapsed_s']}s | Tables: {table_ids}")
    for m_key, m_lbl, _ in METHOD_META:
        s = summary[m_key]
        print(f"  {m_lbl:30s} | all48 R={s['overall_mean_reward']:+.4f} | nll_drop={s['mean_nll_drop']:+.4f}")
    for k, v in paired.items():
        print(f"  {k:38s} | diff={v['mean_diff']:+.4f} win={v['win_rate']:.1%} p_t={v['p_ttest']:.5f} p_w={v['p_wilcoxon']:.5f}")


if __name__ == "__main__":
    main()
