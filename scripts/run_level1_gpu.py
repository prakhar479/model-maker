"""Level 1 GPU Experiment: RL Model-Maker (Arm A) + Arm B on Real Pretrained Small LLMs.

Trains `Level1ArmAPolicy` via GRPO strictly on seen tasks x SmolLM2-135M using `Task.dev`
exact-match reward R_dev = Acc_dev(T') - Acc_dev(T) (never seeing `Task.test`).
Evaluates H1 generalization on strictly held-out `Task.test` across 4 regimes:
  1. Seen tasks x Seen model (SmolLM2-135M)
  2. Unseen task families (math/*, tool/*) x Seen model (SmolLM2-135M)
  3. Seen tasks x Unseen model (SmolLM2-360M, 2.7x larger)
  4. Unseen task families x Unseen model (SmolLM2-360M, double generalization)

Baselines compared on the exact same held-out test splits:
  - Base model (no LoRA, R = 0)
  - Random Arm A (random LoRA recipe from L1_SPACE)
  - Conventional LoRA (mm.recipes.DEFAULT)
  - Prompted/Heuristic Arm A (rule-based non-RL recipe selector)
  - Random Arm B (random LoRA weight delta, 0 gradient steps)
  - RL Model-Maker (Level 1 Arm A, trained with GRPO)
"""
from __future__ import annotations

import asyncio
import json
import os
import random
import statistics
import time
from typing import Any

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
from mm.framework.level1_llm import (
    L1_KEYS,
    L1_SPACE,
    Level1ArmAPolicy,
    apply_level1_arm_b_lora_delta,
    extract_lm_task_features,
)
from mm.hw import env_report, get_device, setup_runtime
from mm.targets import LoadedTarget, prefetch
from mm.tasks.suite import Task, build_task


METHOD_META = [
    ("random_arm_b", "Random Arm B (0 steps)", colors.theme_brown),
    ("random_arm_a", "Random Arm A", colors.theme_gray),
    ("conventional_lora", "Conventional LoRA", colors.theme_orange),
    ("prompted_baseline_l1", "Prompted Heuristic (Arm A)", colors.theme_purple),
    ("rl_l1_arm_a", "RL Model-Maker (Arm A)", colors.theme_blue),
]


def sample_random_l1_recipe(rng: random.Random, n_train: int = 256, batch_size: int = 16) -> dict[str, Any]:
    rec = dict(recipes.DEFAULT)
    rec["n_train"] = n_train
    rec["batch_size"] = batch_size
    rec["warmup_frac"] = 0.05
    for k in L1_KEYS:
        rec[k] = rng.choice(L1_SPACE[k])
    return rec


def prompted_heuristic_l1_recipe(task: Task, n_train: int = 256, batch_size: int = 16) -> dict[str, Any]:
    """Reasonable non-RL heuristic mimicking a prompted LLM recipe selector."""
    rec = dict(recipes.DEFAULT)
    rec["n_train"] = n_train
    rec["batch_size"] = batch_size
    rec["warmup_frac"] = 0.05
    rec["steps"] = 80
    rec["rank"] = 8
    rec["alpha_ratio"] = 2.0
    rec["modules"] = "all"
    rec["schedule"] = "cosine"
    rec["weight_decay"] = 0.01
    if task.family in ("cls", "ext"):
        rec["lr"] = 3e-4
        rec["selection"] = "random"
    elif task.family in ("fmt", "tool"):
        rec["lr"] = 3e-4
        rec["selection"] = "short"
    else:  # alg, math
        rec["lr"] = 1e-3
        rec["selection"] = "short"
    return rec


def conventional_lora_recipe(n_train: int = 256, batch_size: int = 16) -> dict[str, Any]:
    rec = dict(recipes.DEFAULT)
    rec["n_train"] = n_train
    rec["batch_size"] = batch_size
    rec["steps"] = 80
    return rec


def plot_l1_comparison(summary: dict[str, Any], out_dir: str) -> tuple[str, str]:
    regimes = [
        ("seen_tasks_seen_model", "Seen tasks\nSmolLM2-135M"),
        ("unseen_tasks_seen_model", "Unseen tasks\nSmolLM2-135M"),
        ("seen_tasks_unseen_model", "Seen tasks\nSmolLM2-360M"),
        ("unseen_tasks_unseen_model", "Unseen tasks\nSmolLM2-360M"),
    ]
    present = [(k, lbl, col) for k, lbl, col in METHOD_META if k in summary]
    x = np.arange(len(regimes))
    width = 0.80 / max(len(present), 1)

    fig, ax = plt.subplots(figsize=(10.2, 4.6), constrained_layout=True)
    for i, (m_key, m_lbl, col) in enumerate(present):
        means = [summary[m_key]["by_regime"][rk]["mean_reward"] for rk, _ in regimes]
        offset = (i - (len(present) - 1) / 2.0) * width
        ax.bar(x + offset, means, width * 0.9, label=m_lbl, color=col, edgecolor="none")

    ax.axhline(0.0, color="#666666", linewidth=0.9, linestyle="--")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in regimes])
    ax.set_ylabel("Mean held-out exact-match gain  R = Acc(T', τ) − Acc(T, τ)")
    ax.set_title("Level 1 GPU (H1): Held-Out Improvement on Pretrained SmolLM2-135M & 360M")
    ax.set_ylim(bottom=min(-0.05, ax.get_ylim()[0]))
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, frameon=False, fontsize=9)
    qualia.style(fig)

    svg_path = os.path.join(out_dir, "fig_level1_h1_comparison.svg")
    png_path = os.path.join(out_dir, "fig_level1_h1_comparison.png")
    qualia.save_figure(fig, svg_path)
    fig.savefig(png_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return svg_path, png_path


def plot_l1_learning_curve(history: list[dict[str, Any]], out_dir: str) -> tuple[str, str]:
    iters = [h["iter"] for h in history]
    mean_r = [h["mean_reward"] for h in history]
    best_r = [h["best_reward"] for h in history]
    # Moving average (window=4) for clarity
    ma = [statistics.mean(mean_r[max(0, i - 3): i + 1]) for i in range(len(mean_r))]

    fig, ax = plt.subplots(figsize=(7.5, 3.8), constrained_layout=True)
    ax.plot(iters, mean_r, color=colors.theme_blue, alpha=0.35, marker="o", markersize=3.5, label="Iter mean reward")
    ax.plot(iters, ma, color=colors.theme_blue, linewidth=2.2, label="4-iter moving avg")
    ax.plot(iters, best_r, color=colors.theme_green, linestyle="--", linewidth=1.6, label="Iter best-of-group")
    ax.axhline(0.0, color="#666666", linewidth=0.8, linestyle="--")
    ax.set_xlabel("GRPO iteration")
    ax.set_ylabel("Dev exact-match gain  R_dev")
    ax.set_title("Level 1 GPU: GRPO Training Curve on SmolLM2-135M (8 Seen Tasks)")
    ax.set_xlim(left=0)
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", frameon=True, fontsize=8.5)
    qualia.style(fig)

    svg_path = os.path.join(out_dir, "fig_level1_rl_curve.svg")
    png_path = os.path.join(out_dir, "fig_level1_rl_curve.png")
    qualia.save_figure(fig, svg_path)
    fig.savefig(png_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return svg_path, png_path


async def record_l1_tables(summary: dict, paired: dict) -> dict[str, str]:
    tbl = qualia.table(
        "level1-gpu-h1-comparison",
        title="Level 1 GPU H1 held-out exact-match gain on SmolLM2-135M and 360M",
        replace_own=True,
    )
    recs, rids = [], []
    for m_key, m_lbl, _ in METHOD_META:
        if m_key not in summary:
            continue
        s = summary[m_key]
        br = s["by_regime"]
        recs.append({
            "method": m_key,
            "label": m_lbl,
            "overall_reward": float(s["overall_mean_reward"]),
            "overall_new_acc": float(s["overall_mean_new_acc"]),
            "unseen_reward": float(s["unseen_mean_reward"]),
            "seen_tasks_135m": float(br["seen_tasks_seen_model"]["mean_reward"]),
            "unseen_tasks_135m": float(br["unseen_tasks_seen_model"]["mean_reward"]),
            "seen_tasks_360m": float(br["seen_tasks_unseen_model"]["mean_reward"]),
            "unseen_tasks_360m": float(br["unseen_tasks_unseen_model"]["mean_reward"]),
        })
        rids.append(f"l1gpu:{m_key}")
    rec1 = await tbl.write(recs, row_ids=rids)
    await tbl.flush()

    ptbl = qualia.table(
        "level1-gpu-h1-paired",
        title="Level 1 GPU H1 paired statistical comparisons",
        replace_own=True,
    )
    precs, prids = [], []
    for k, v in paired.items():
        precs.append({"comparison": k, **{kk: float(vv) for kk, vv in v.items()}})
        prids.append(f"l1pair:{k}")
    rec2 = await ptbl.write(precs, row_ids=prids)
    await ptbl.flush()
    return {"comparison_table_id": rec1.get("table_id", ""), "paired_table_id": rec2.get("table_id", "")}


def run_level1_gpu(config_path: str = "batches/level1_gpu_h1.yaml") -> dict[str, Any]:
    setup_runtime()
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    out_dir = cfg["results_dir"]
    os.makedirs(out_dir, exist_ok=True)
    dev = get_device()
    seed = int(cfg["seed"])
    rng = random.Random(seed)
    torch.manual_seed(seed)
    t0 = time.perf_counter()

    # Prefetch both HF models once
    seen_hf = cfg["targets"]["seen"]["hf"]
    unseen_hf = cfg["targets"]["unseen"]["hf"]
    print(f"[level1_gpu] Device={dev} | Prefetching {seen_hf} & {unseen_hf}...")
    pf = prefetch([seen_hf, unseen_hf])
    print("[level1_gpu] Prefetch:", pf)

    # Build all tasks (strictly disjoint train / dev / test)
    dcfg = cfg["data"]
    seen_tids = list(cfg["tasks"]["seen"])
    unseen_tids = list(cfg["tasks"]["unseen"])
    all_tids = seen_tids + unseen_tids
    tasks: dict[str, Task] = {
        tid: build_task(tid, dcfg["train_pool"], dcfg["dev_n"], dcfg["test_n"], dcfg["seed"])
        for tid in all_tids
    }

    # Load seen target (SmolLM2-135M)
    t_seen = LoadedTarget(cfg["targets"]["seen"]["name"], seen_hf, recipes.R_MAX)
    pools_seen = {tid: mm_data.encode(t_seen.tok, tasks[tid], tasks[tid].train) for tid in all_tids}

    rl_cfg = cfg["rl"]
    eval_bs = int(rl_cfg["eval_batch_size"])
    max_new = int(rl_cfg["max_new_tokens_cap"])
    time_cap = float(rl_cfg["time_cap_s"])

    # Compute base dev & test scores on SmolLM2-135M
    lora.disable(t_seen.handles)
    base_dev_seen: dict[str, float] = {}
    base_test_seen: dict[str, float] = {}
    ctx_seen: dict[str, torch.Tensor] = {}
    for tid in all_tids:
        base_dev_seen[tid], _ = lm_evaluate(t_seen, tasks[tid], tasks[tid].dev, eval_bs, max_new, dev)
        base_test_seen[tid], _ = lm_evaluate(t_seen, tasks[tid], tasks[tid].test, eval_bs, max_new, dev)
        ctx_seen[tid] = extract_lm_task_features(t_seen, tasks[tid].view())
    print("[level1_gpu] SmolLM2-135M base test accs:", {k: round(v, 3) for k, v in base_test_seen.items()})

    # Train Level1ArmAPolicy via GRPO on seen tasks x SmolLM2-135M (using dev exact-match reward ONLY!)
    policy = Level1ArmAPolicy(name="rl_l1_arm_a")
    opt = torch.optim.Adam(policy.parameters(), lr=float(rl_cfg["lr"]))
    history: list[dict[str, Any]] = []
    train_log_path = os.path.join(out_dir, "train_curve.jsonl")
    if os.path.exists(train_log_path):
        os.remove(train_log_path)

    iters = int(rl_cfg["iterations"])
    tpi = int(rl_cfg["tasks_per_iter"])
    gsize = int(rl_cfg["group_size"])
    ent_coef = float(rl_cfg["entropy_coef"])
    proxy_mult = float(rl_cfg["proxy_budget_mult"])

    for it in tqdm(range(1, iters + 1), desc="Level1-GRPO"):
        policy.train()
        batch_tids = rng.sample(seen_tids, k=min(tpi, len(seen_tids)))
        pg_losses, ent_terms, iter_rews, best_rews = [], [], [], []
        for tid in batch_tids:
            task = tasks[tid]
            ctx = ctx_seen[tid]
            lps, ents, rews = [], [], []
            for g_idx in range(gsize):
                rec, lp, ent = policy.sample_recipe(ctx, deterministic=False, n_train=dcfg["train_pool"], batch_size=16)
                lm_train(t_seen, pools_seen[tid], rec, seed=it * 100 + g_idx, budget_mult=proxy_mult, time_cap_s=time_cap, device=dev)
                acc_dev, _ = lm_evaluate(t_seen, task, task.dev, eval_bs, max_new, dev)
                r_val = float(acc_dev - base_dev_seen[tid])
                lps.append(lp)
                ents.append(ent)
                rews.append(r_val)
            iter_rews.extend(rews)
            best_rews.append(max(rews))
            r_t = torch.tensor(rews, dtype=torch.float32)
            std = r_t.std(unbiased=False)
            adv = (r_t - r_t.mean()) / (std + 1e-6) if float(std.item()) > 1e-6 else (r_t - r_t.mean())
            for lp, ent, a in zip(lps, ents, adv):
                pg_losses.append(-lp * a)
                ent_terms.append(ent)

        loss = torch.stack(pg_losses).mean() - ent_coef * torch.stack(ent_terms).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()

        rec_log = {
            "iter": it,
            "mean_reward": round(statistics.mean(iter_rews), 5),
            "best_reward": round(statistics.mean(best_rews), 5),
            "entropy": round(float(torch.stack(ent_terms).mean().item()), 4),
            "elapsed_s": round(time.perf_counter() - t0, 1),
        }
        history.append(rec_log)
        with open(train_log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec_log) + "\n")

    ckpt_path = os.path.join(out_dir, "rl_l1_arm_a_v0.pt")
    torch.save({"state_dict": policy.state_dict(), "config": cfg}, ckpt_path)
    policy.eval()

    # Evaluate all methods on held-out TEST splits across SmolLM2-135M (seen) and SmolLM2-360M (unseen)
    eval_mult = float(rl_cfg["eval_budget_mult"])
    eval_rows: list[dict[str, Any]] = []

    def eval_on_target(target_obj: LoadedTarget, pools_map, base_test_map, ctx_map, is_unseen_model: bool):
        for tid in tqdm(all_tids, desc=f"Eval-{target_obj.name}"):
            task = tasks[tid]
            is_unseen_task = tid in unseen_tids
            regime = (
                ("unseen_tasks_" if is_unseen_task else "seen_tasks_")
                + ("unseen_model" if is_unseen_model else "seen_model")
            )
            b_acc = base_test_map[tid]
            ctx = ctx_map[tid]

            # 1. Random Arm B (direct LoRA delta, 0 steps)
            apply_level1_arm_b_lora_delta(target_obj, rank=8, scale=0.5, seed=seed + hash(tid) % 1000, modules="all")
            acc_rb, _ = lm_evaluate(target_obj, task, task.test, eval_bs, max_new, dev)
            eval_rows.append({
                "method": "random_arm_b", "target": target_obj.name, "task": tid, "regime": regime,
                "base_acc": round(b_acc, 4), "new_acc": round(acc_rb, 4), "reward": round(acc_rb - b_acc, 4),
            })

            # 2-5. Arm A methods
            with torch.no_grad():
                rec_rl, _, _ = policy.sample_recipe(ctx, deterministic=True, n_train=dcfg["train_pool"], batch_size=16)
            method_recipes = [
                ("random_arm_a", sample_random_l1_recipe(random.Random(seed + hash(tid) % 10000), dcfg["train_pool"], 16)),
                ("conventional_lora", conventional_lora_recipe(dcfg["train_pool"], 16)),
                ("prompted_baseline_l1", prompted_heuristic_l1_recipe(task, dcfg["train_pool"], 16)),
                ("rl_l1_arm_a", rec_rl),
            ]
            for m_name, rec in method_recipes:
                info = lm_train(target_obj, pools_map[tid], rec, seed=seed, budget_mult=eval_mult, time_cap_s=time_cap, device=dev)
                acc_te, _ = lm_evaluate(target_obj, task, task.test, eval_bs, max_new, dev)
                eval_rows.append({
                    "method": m_name, "target": target_obj.name, "task": tid, "regime": regime,
                    "base_acc": round(b_acc, 4), "new_acc": round(acc_te, 4), "reward": round(acc_te - b_acc, 4),
                    "recipe": {k: rec[k] for k in L1_KEYS}, "train_s": info["train_s"],
                })
        lora.disable(target_obj.handles)

    eval_on_target(t_seen, pools_seen, base_test_seen, ctx_seen, is_unseen_model=False)

    # Free 135M before loading 360M
    del t_seen, pools_seen
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    t_unseen = LoadedTarget(cfg["targets"]["unseen"]["name"], unseen_hf, recipes.R_MAX)
    pools_unseen = {tid: mm_data.encode(t_unseen.tok, tasks[tid], tasks[tid].train) for tid in all_tids}
    lora.disable(t_unseen.handles)
    base_test_unseen, ctx_unseen = {}, {}
    for tid in all_tids:
        base_test_unseen[tid], _ = lm_evaluate(t_unseen, tasks[tid], tasks[tid].test, eval_bs, max_new, dev)
        ctx_unseen[tid] = extract_lm_task_features(t_unseen, tasks[tid].view())
    print("[level1_gpu] SmolLM2-360M base test accs:", {k: round(v, 3) for k, v in base_test_unseen.items()})

    eval_on_target(t_unseen, pools_unseen, base_test_unseen, ctx_unseen, is_unseen_model=True)

    # Aggregate summary & paired statistical tests
    methods = [m for m, _, _ in METHOD_META]
    regimes = sorted({r["regime"] for r in eval_rows})
    summary: dict[str, Any] = {}
    for m in methods:
        mr = [r for r in eval_rows if r["method"] == m]
        unseen_r = [r for r in mr if "unseen" in r["regime"]]
        by_reg = {}
        for reg in regimes:
            rr = [r for r in mr if r["regime"] == reg]
            by_reg[reg] = {
                "mean_reward": round(statistics.mean([x["reward"] for x in rr]), 4),
                "mean_new_acc": round(statistics.mean([x["new_acc"] for x in rr]), 4),
                "mean_base_acc": round(statistics.mean([x["base_acc"] for x in rr]), 4),
            }
        summary[m] = {
            "overall_mean_reward": round(statistics.mean([x["reward"] for x in mr]), 4),
            "overall_mean_new_acc": round(statistics.mean([x["new_acc"] for x in mr]), 4),
            "overall_mean_base_acc": round(statistics.mean([x["base_acc"] for x in mr]), 4),
            "unseen_mean_reward": round(statistics.mean([x["reward"] for x in unseen_r]), 4),
            "by_regime": by_reg,
        }

    # Paired tests across the 24 (model, task) held-out pairs
    by_m_key = {m: {(r["target"], r["task"]): r["reward"] for r in eval_rows if r["method"] == m} for m in methods}
    paired = {}
    for a, b in [
        ("rl_l1_arm_a", "prompted_baseline_l1"),
        ("rl_l1_arm_a", "conventional_lora"),
        ("rl_l1_arm_a", "random_arm_a"),
        ("rl_l1_arm_a", "random_arm_b"),
    ]:
        keys = sorted(set(by_m_key[a]) & set(by_m_key[b]))
        xa = np.array([by_m_key[a][k] for k in keys])
        xb = np.array([by_m_key[b][k] for k in keys])
        diff = xa - xb
        t_stat, p_t = stats.ttest_rel(xa, xb)
        try:
            _, p_w = stats.wilcoxon(diff)
        except ValueError:
            p_w = 1.0
        paired[f"{a}_vs_{b}"] = {
            "n_pairs": len(keys),
            "mean_diff": round(float(diff.mean()), 4),
            "win_rate": round(float((diff > 0).mean()), 4),
            "tie_rate": round(float((diff == 0).mean()), 4),
            "p_ttest": round(float(p_t), 6) if np.isfinite(p_t) else 1.0,
            "p_wilcoxon": round(float(p_w), 6),
        }

    with open(os.path.join(out_dir, "eval_rows.jsonl"), "w", encoding="utf-8") as f:
        for r in eval_rows:
            f.write(json.dumps(r) + "\n")

    svg1, png1 = plot_l1_comparison(summary, out_dir)
    svg2, png2 = plot_l1_learning_curve(history, out_dir)
    table_ids = asyncio.run(record_l1_tables(summary, paired))

    report = {
        "name": cfg["name"],
        "env": env_report(),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "n_eval_pairs": len(all_tids) * 2,
        "checkpoint": ckpt_path,
        "summary": summary,
        "paired_tests": paired,
        "table_ids": table_ids,
        "figures": {"comparison": [svg1, png1], "curve": [svg2, png2]},
    }
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n=== LEVEL 1 GPU H1 SUMMARY ===")
    print(f"Elapsed: {report['elapsed_s']}s | Eval pairs: {report['n_eval_pairs']} | Tables: {table_ids}")
    for m_key, m_lbl, _ in METHOD_META:
        s = summary[m_key]
        print(
            f"  {m_lbl:28s} | overall R={s['overall_mean_reward']:+.4f} (acc={s['overall_mean_new_acc']:.4f}) "
            f"| unseen R={s['unseen_mean_reward']:+.4f}"
        )
    print("\n=== PAIRED TESTS ===")
    for k, v in paired.items():
        print(f"  {k:40s} | diff={v['mean_diff']:+.4f} win={v['win_rate']:.1%} tie={v['tie_rate']:.1%} p_w={v['p_wilcoxon']:.5f}")
    return report


if __name__ == "__main__":
    run_level1_gpu()
