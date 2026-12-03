"""Experiment G7: Multi-Architecture RL Arm A & Model-Geometry Conditioning Ablation.

Controlled comparison on the 72 held-out (target_model, task) pairs from
`batches/level1_g1_deep.yaml` (SmolLM2-135M, SmolLM2-360M, Qwen3-0.6B-Base x 24 tasks):

  1. rl_g7_multimodel_geom   : Multi-Arch GRPO Arm A WITH 4 explicit model-geometry features
                               (context_dim=20), trained jointly on SmolLM2-135M + Qwen3-0.6B-Base
                               across 2 seeds (42, 43).
  2. rl_g7_multimodel_nogeom : Multi-Arch GRPO Arm A WITHOUT model-geometry features
                               (context_dim=16, ablation), trained with identical budget, splits,
                               seeds, and task/model sampling sequence.

Compares against the exact G1 and G5 baselines on the same 72 held-out pairs:
  - rl_g1_arm_a       (+0.6832, single-arch RL Arm A trained on SmolLM2-135M)
  - conventional_lora (+0.7192)
  - heuristic_arm_a   (+0.7329)
  - qwen3_4b_prompted (+0.7500)
"""
from __future__ import annotations

import asyncio
import gc
import json
import math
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
import torch.nn as nn
import yaml
from tqdm import tqdm

import qualia
from qualia import colors

from mm import data as mm_data
from mm import lora, recipes
from mm.evaluate import evaluate as lm_evaluate
from mm.executors.recipe_lora import train as lm_train
from mm.framework.arms import LoRABackboneMLP
from mm.framework.level1_llm import extract_lm_task_features
from mm.hw import env_report, get_device, setup_runtime
from mm.targets import LoadedTarget, prefetch
from mm.tasks.suite import Task, build_task

G1_SPACE: dict[str, list[Any]] = {
    "lr": [1e-4, 3e-4, 8e-4, 2e-3, 4e-3],
    "steps": [40, 80, 160],
    "rank": [4, 8, 16, 32],
    "alpha_ratio": [1.0, 2.0],
    "modules": ["attn", "mlp", "all"],
    "selection": ["random", "short", "long"],
    "weight_decay": [0.0, 0.01],
    "schedule": ["constant", "cosine"],
    "batch_size": [8, 16, 32],
    "n_train": [128, 256, 384],
}
G1_KEYS = list(G1_SPACE.keys())

TRAIN_MODELS = ("smollm2-135m", "qwen3-0.6b")
ALL_MODELS = ("smollm2-135m", "smollm2-360m", "qwen3-0.6b")
SEEDS = (42, 43)

COMPARE_META = [
    ("rl_g1_arm_a", "G1 Single-Arch RL", colors.theme_gray),
    ("conventional_lora", "Conventional LoRA", colors.theme_orange),
    ("heuristic_arm_a", "Heuristic Arm A", colors.theme_purple),
    ("qwen3_4b_prompted", "Prompted Qwen3-4B", colors.theme_red),
    ("rl_g7_multimodel_nogeom", "G7 Multi-Arch RL (No Geom)", colors.theme_green),
    ("rl_g7_multimodel_geom", "G7 Multi-Arch RL (+Geom)", colors.theme_blue),
]


def model_geometry_features(target: LoadedTarget) -> torch.Tensor:
    """4 explicit model-geometry features: log10(n_params)/9, hidden_dim/1024, n_layers/32, is_qwen."""
    cfg = target.model.config
    log_params = math.log10(max(target.n_params, 1000)) / 9.0
    hidden_dim = float(getattr(cfg, "hidden_size", 576)) / 1024.0
    n_layers = float(getattr(cfg, "num_hidden_layers", 30)) / 32.0
    is_qwen = 1.0 if ("qwen" in target.hf_id.lower() or "qwen" in target.name.lower()) else 0.0
    return torch.tensor([log_params, hidden_dim, n_layers, is_qwen], dtype=torch.float32)


class G7ArmAPolicy(nn.Module):
    """Multi-architecture Level 1 RL policy over the 10-hyperparameter G1 LoRA recipe space."""

    def __init__(self, context_dim: int, hidden_dim: int = 64, name: str = "rl_g7"):
        super().__init__()
        self.name = name
        self.context_dim = context_dim
        self.backbone = LoRABackboneMLP(context_dim, hidden_dim, r_max=8)
        self.heads = nn.ModuleDict(
            {f"h_{k}": nn.Linear(hidden_dim, len(vals)) for k, vals in G1_SPACE.items()}
        )

    def sample_recipe(
        self,
        ctx: torch.Tensor,
        deterministic: bool = False,
    ) -> tuple[dict[str, Any], torch.Tensor, torch.Tensor]:
        h = self.backbone(ctx.unsqueeze(0) if ctx.dim() == 1 else ctx)
        rec = dict(recipes.DEFAULT)
        rec["warmup_frac"] = 0.05
        lp = torch.zeros((), dtype=torch.float32)
        ent = torch.zeros((), dtype=torch.float32)
        for k in G1_KEYS:
            dist = torch.distributions.Categorical(logits=self.heads[f"h_{k}"](h).squeeze(0))
            idx = dist.probs.argmax() if deterministic else dist.sample()
            rec[k] = G1_SPACE[k][int(idx.item())]
            lp = lp + dist.log_prob(idx)
            ent = ent + dist.entropy()
        return rec, lp, ent


def load_baseline_rows() -> dict[str, dict[tuple[str, str], dict[str, Any]]]:
    """Load exact held-out 72-pair baseline rows from G1 and G5."""
    out: dict[str, dict[tuple[str, str], dict[str, Any]]] = {}
    with open("results/g1_deep_l1/eval_rows.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            m = r["method"]
            if m in ("rl_g1_arm_a", "conventional_lora", "heuristic_arm_a", "random_arm_a"):
                out.setdefault(m, {})[(r["target"], r["task"])] = r
    with open("results/g5_prompted_e09/qwen4b_eval_rows.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            out.setdefault("qwen3_4b_prompted", {})[(r["target"], r["task"])] = r
    for m in ("rl_g1_arm_a", "conventional_lora", "heuristic_arm_a", "qwen3_4b_prompted"):
        assert len(out.get(m, {})) == 72, f"Expected 72 baseline rows for {m}, got {len(out.get(m, {}))}"
    return out


def train_multimodel_policy(
    arm_name: str,
    use_geom: bool,
    seed: int,
    train_targets: dict[str, LoadedTarget],
    train_pools: dict[str, dict[str, mm_data.EncodedPool]],
    base_dev: dict[str, dict[str, float]],
    ctx_maps: dict[str, dict[str, torch.Tensor]],
    tasks: dict[str, Task],
    seen_tids: list[str],
    out_dir: str,
    dev,
    iterations: int = 24,
    group_size: int = 4,
    lr: float = 0.006,
    entropy_coef: float = 0.015,
    proxy_mult: float = 0.25,
    eval_bs: int = 64,
    max_new: int = 32,
    time_cap: float = 25.0,
) -> tuple[G7ArmAPolicy, list[dict[str, Any]]]:
    """Train one multi-architecture GRPO Arm A policy on SmolLM2-135M + Qwen3-0.6B-Base."""
    ckpt_path = os.path.join(out_dir, f"{arm_name}_s{seed}.pt")
    curve_path = os.path.join(out_dir, f"train_curve_{arm_name}_s{seed}.jsonl")
    ctx_dim = 20 if use_geom else 16
    policy = G7ArmAPolicy(context_dim=ctx_dim, hidden_dim=64, name=f"{arm_name}_s{seed}")

    if os.path.exists(ckpt_path) and os.path.exists(curve_path):
        print(f"[G7] Loading cached checkpoint {ckpt_path}")
        state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        policy.load_state_dict(state["state_dict"])
        policy.eval()
        with open(curve_path, "r", encoding="utf-8") as f:
            hist = [json.loads(line) for line in f if line.strip()]
        return policy, hist

    rng = random.Random(seed)
    torch.manual_seed(seed)
    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    history: list[dict[str, Any]] = []
    if os.path.exists(curve_path):
        os.remove(curve_path)

    t0 = time.perf_counter()
    desc = f"G7-{'Geom' if use_geom else 'NoGeom'}-s{seed}"
    for it in tqdm(range(1, iterations + 1), desc=desc):
        policy.train()
        # Balanced multi-arch batch: 1 task on smollm2-135m + 1 task on qwen3-0.6b per iter
        pair_batch = [
            ("smollm2-135m", rng.choice(seen_tids)),
            ("qwen3-0.6b", rng.choice(seen_tids)),
        ]
        pg_losses, ent_terms, iter_rews, best_rews = [], [], [], []
        by_m_rews: dict[str, list[float]] = {m: [] for m in TRAIN_MODELS}

        for tname, tid in pair_batch:
            target = train_targets[tname]
            task = tasks[tid]
            ctx = ctx_maps[tname][tid]
            lps, ents, rews = [], [], []
            for g_idx in range(group_size):
                rec, lp, ent = policy.sample_recipe(ctx, deterministic=False)
                lm_train(
                    target,
                    train_pools[tname][tid],
                    rec,
                    seed=seed * 10000 + it * 100 + g_idx,
                    budget_mult=proxy_mult,
                    time_cap_s=time_cap,
                    device=dev,
                )
                acc_d, _ = lm_evaluate(target, task, task.dev, eval_bs, max_new, dev)
                r_val = float(acc_d - base_dev[tname][tid])
                lps.append(lp)
                ents.append(ent)
                rews.append(r_val)
            iter_rews.extend(rews)
            by_m_rews[tname].extend(rews)
            best_rews.append(max(rews))
            r_t = torch.tensor(rews, dtype=torch.float32)
            std = r_t.std(unbiased=False)
            adv = (r_t - r_t.mean()) / (std + 1e-6) if float(std.item()) > 1e-6 else (r_t - r_t.mean())
            for lp, ent, a in zip(lps, ents, adv):
                pg_losses.append(-lp * a)
                ent_terms.append(ent)

        loss = torch.stack(pg_losses).mean() - entropy_coef * torch.stack(ent_terms).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()

        row = {
            "iter": it,
            "mean_reward": round(statistics.mean(iter_rews), 5),
            "best_reward": round(statistics.mean(best_rews), 5),
            "r_135m": round(statistics.mean(by_m_rews["smollm2-135m"]), 5),
            "r_qwen": round(statistics.mean(by_m_rews["qwen3-0.6b"]), 5),
            "entropy": round(float(torch.stack(ent_terms).mean().item()), 4),
            "elapsed_s": round(time.perf_counter() - t0, 1),
        }
        history.append(row)
        with open(curve_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

    torch.save({"state_dict": policy.state_dict(), "use_geom": use_geom, "seed": seed}, ckpt_path)
    policy.eval()
    return policy, history


def summarize_method(
    rows: list[dict[str, Any]],
    hard_keys: set[tuple[str, str]],
) -> dict[str, Any]:
    """Compute overall, per-model, per-group, unseen, and hard-subset metrics."""
    groups = sorted({r["group"] for r in rows})
    by_group = {}
    for g in groups:
        gr = [r for r in rows if r["group"] == g]
        by_group[g] = {
            "mean_reward": round(statistics.mean([x["reward"] for x in gr]), 4),
            "mean_new_acc": round(statistics.mean([x["new_acc"] for x in gr]), 4),
        }
    by_model = {}
    for m in ALL_MODELS:
        mr = [r for r in rows if r["target"] == m]
        by_model[m] = {
            "mean_reward": round(statistics.mean([x["reward"] for x in mr]), 4),
            "mean_new_acc": round(statistics.mean([x["new_acc"] for x in mr]), 4),
        }
    unseen_r = [r for r in rows if (r["task_split"] == "unseen" or r["target"] == "smollm2-360m")]
    hard_r = [r for r in rows if (r["target"], r["task"]) in hard_keys]
    return {
        "overall_mean_reward": round(statistics.mean([x["reward"] for x in rows]), 4),
        "overall_mean_new_acc": round(statistics.mean([x["new_acc"] for x in rows]), 4),
        "unseen_mean_reward": round(statistics.mean([x["reward"] for x in unseen_r]), 4),
        "hard_subset_mean_reward": round(statistics.mean([x["reward"] for x in hard_r]), 4) if hard_r else 0.0,
        "by_model": by_model,
        "by_group": by_group,
    }


def paired_test(a_map: dict[tuple[str, str], float], b_map: dict[tuple[str, str], float], keys: list[tuple[str, str]]) -> dict[str, Any]:
    xa = np.array([a_map[k] for k in keys], dtype=np.float64)
    xb = np.array([b_map[k] for k in keys], dtype=np.float64)
    diff = xa - xb
    _, p_t = stats.ttest_rel(xa, xb)
    try:
        _, p_w = stats.wilcoxon(diff)
    except ValueError:
        p_w = 1.0
    return {
        "n_pairs": len(keys),
        "mean_a": round(float(xa.mean()), 4),
        "mean_b": round(float(xb.mean()), 4),
        "mean_diff": round(float(diff.mean()), 4),
        "win_rate": round(float((diff > 0).mean()), 4),
        "tie_rate": round(float((diff == 0).mean()), 4),
        "p_ttest": round(float(p_t), 6) if np.isfinite(p_t) else 1.0,
        "p_wilcoxon": round(float(p_w), 6),
    }


def plot_g7_comparison(summary: dict[str, Any], out_dir: str) -> tuple[str, str]:
    """Two-panel comparison: (A) Per-model held-out gain, (B) Overall & unseen-model summary."""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.2, 4.9), gridspec_kw={"width_ratios": [1.55, 1.0]}, constrained_layout=True
    )

    # Panel A: By target model (24 tasks each)
    models = [
        ("smollm2-135m", "SmolLM2-135M\n(G7 Seen, 24)"),
        ("smollm2-360m", "SmolLM2-360M\n(G7 Unseen, 24)"),
        ("qwen3-0.6b", "Qwen3-0.6B\n(G7 Seen, 24)"),
    ]
    x = np.arange(len(models))
    width = 0.82 / len(COMPARE_META)
    for i, (m_key, m_lbl, col) in enumerate(COMPARE_META):
        vals = [summary[m_key]["by_model"][mk]["mean_reward"] for mk, _ in models]
        offset = (i - (len(COMPARE_META) - 1) / 2.0) * width
        bars = ax1.bar(x + offset, vals, width * 0.9, label=m_lbl, color=col, edgecolor="none")
        for b, v in zip(bars, vals):
            if m_key in ("rl_g1_arm_a", "rl_g7_multimodel_nogeom", "rl_g7_multimodel_geom"):
                ax1.text(
                    b.get_x() + b.get_width() / 2.0,
                    v + 0.012,
                    f"{v:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.2,
                    rotation=90,
                )
    ax1.axhline(0.0, color="#666666", linewidth=0.8, linestyle="--")
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in models], fontsize=9)
    ax1.set_ylabel("Mean held-out exact-match gain  R = Acc(T', τ) − Acc(T, τ)")
    ax1.set_title("A. Held-Out Gain by Target Model")
    ax1.set_ylim(0.0, 0.96)
    ax1.grid(axis="y", alpha=0.25)

    # Panel B: Overall 72-pair horizontal bar chart
    y = np.arange(len(COMPARE_META))
    overall_vals = [summary[m_key]["overall_mean_reward"] for m_key, _, _ in COMPARE_META]
    bar_cols = [col for _, _, col in COMPARE_META]
    bar_lbls = [m_lbl for _, m_lbl, _ in COMPARE_META]
    bars2 = ax2.barh(y, overall_vals, height=0.62, color=bar_cols, edgecolor="none")
    for b, v in zip(bars2, overall_vals):
        ax2.text(v + 0.008, b.get_y() + b.get_height() / 2.0, f"+{v:.4f}", va="center", ha="left", fontsize=8.5)
    ax2.set_yticks(y)
    ax2.set_yticklabels(bar_lbls, fontsize=8.8)
    ax2.set_xlabel("Overall 72-pair mean exact-match gain")
    ax2.set_title("B. Overall 72-Pair Comparison")
    ax2.set_xlim(0.0, 0.88)
    ax2.grid(axis="x", alpha=0.25)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.09), ncol=3, frameon=False, fontsize=8.8)
    fig.suptitle("Experiment G7: Multi-Architecture RL Arm A & Model-Geometry Ablation (72 Held-Out Pairs)", fontsize=11.5)
    qualia.style(fig)

    svg_path = os.path.join(out_dir, "fig_g7_comparison.svg")
    png_path = os.path.join(out_dir, "fig_g7_comparison.png")
    qualia.save_figure(fig, svg_path)
    fig.savefig(png_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return svg_path, png_path


async def record_g7_tables(summary: dict[str, Any], paired: dict[str, Any]) -> dict[str, str]:
    tbl = qualia.table(
        "g7-multimodel-arm-a-comparison",
        title="Experiment G7 multi-architecture RL Arm A comparison (72 held-out pairs)",
        replace_own=True,
    )
    recs, rids = [], []
    for m_key, m_lbl, _ in COMPARE_META:
        s = summary[m_key]
        bm = s["by_model"]
        recs.append({
            "method": m_key,
            "label": m_lbl,
            "overall_reward": float(s["overall_mean_reward"]),
            "overall_new_acc": float(s["overall_mean_new_acc"]),
            "smollm2_135m_reward": float(bm["smollm2-135m"]["mean_reward"]),
            "smollm2_360m_reward": float(bm["smollm2-360m"]["mean_reward"]),
            "qwen3_06b_reward": float(bm["qwen3-0.6b"]["mean_reward"]),
            "hard_subset_reward": float(s["hard_subset_mean_reward"]),
        })
        rids.append(f"g7:{m_key}")
    r1 = await tbl.write(recs, row_ids=rids)
    await tbl.flush()

    ptbl = qualia.table(
        "g7-multimodel-arm-a-paired",
        title="Experiment G7 paired statistical tests across 72 held-out pairs",
        replace_own=True,
    )
    precs, prids = [], []
    for k, v in paired.items():
        precs.append({"comparison": k, **{kk: float(vv) for kk, vv in v.items()}})
        prids.append(f"g7p:{k}")
    r2 = await ptbl.write(precs, row_ids=prids)
    await ptbl.flush()
    return {"comparison_table_id": r1.get("table_id", ""), "paired_table_id": r2.get("table_id", "")}


def main(config_path: str = "batches/level1_g1_deep.yaml"):
    setup_runtime()
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    out_dir = "results/g7_multimodel_arm_a"
    os.makedirs(out_dir, exist_ok=True)
    dev = get_device()
    seed_eval = int(cfg["seed"])
    t0 = time.perf_counter()

    all_hf = [cfg["targets"][m]["hf"] for m in ALL_MODELS]
    print(f"[G7] Device={dev} | Prefetching {len(all_hf)} target models...")
    prefetch(all_hf)

    dcfg = cfg["data"]
    seen_tids = list(cfg["tasks"]["seen"])
    unseen_tids = list(cfg["tasks"]["unseen"])
    all_tids = seen_tids + unseen_tids
    tasks: dict[str, Task] = {
        tid: build_task(tid, dcfg["train_pool"], dcfg["dev_n"], dcfg["test_n"], dcfg["seed"])
        for tid in all_tids
    }

    rl_cfg = cfg["rl"]
    eval_bs = int(rl_cfg["eval_batch_size"])
    max_new = int(rl_cfg["max_new_tokens_cap"])
    time_cap = float(rl_cfg["time_cap_s"])

    # Phase 1: Load both training models simultaneously (SmolLM2-135M + Qwen3-0.6B-Base)
    print("[G7] Phase 1: Loading training targets (smollm2-135m + qwen3-0.6b)...")
    train_targets: dict[str, LoadedTarget] = {}
    train_pools: dict[str, dict[str, mm_data.EncodedPool]] = {}
    base_dev: dict[str, dict[str, float]] = {}
    ctx_nogeom: dict[str, dict[str, torch.Tensor]] = {}
    ctx_geom: dict[str, dict[str, torch.Tensor]] = {}

    for tname in TRAIN_MODELS:
        t_obj = LoadedTarget(tname, cfg["targets"][tname]["hf"], recipes.R_MAX)
        train_targets[tname] = t_obj
        train_pools[tname] = {tid: mm_data.encode(t_obj.tok, tasks[tid], tasks[tid].train) for tid in all_tids}
        lora.disable(t_obj.handles)
        g_feat = model_geometry_features(t_obj)
        base_dev[tname] = {}
        ctx_nogeom[tname] = {}
        ctx_geom[tname] = {}
        for tid in all_tids:
            if tid in seen_tids:
                base_dev[tname][tid], _ = lm_evaluate(t_obj, tasks[tid], tasks[tid].dev, eval_bs, max_new, dev)
            f16 = extract_lm_task_features(t_obj, tasks[tid].view())
            ctx_nogeom[tname][tid] = f16
            ctx_geom[tname][tid] = torch.cat([f16, g_feat], dim=0)

    # Phase 2: Train 2 arms x 2 seeds = 4 multi-arch policies
    print("[G7] Phase 2: Training Multi-Arch RL Arm A (+Geom vs No-Geom, 2 seeds each)...")
    policies: dict[tuple[str, int], G7ArmAPolicy] = {}
    histories: dict[str, list[dict[str, Any]]] = {}
    for arm_name, use_geom, cmap in [
        ("rl_g7_multimodel_geom", True, ctx_geom),
        ("rl_g7_multimodel_nogeom", False, ctx_nogeom),
    ]:
        for s in SEEDS:
            pol, hist = train_multimodel_policy(
                arm_name=arm_name,
                use_geom=use_geom,
                seed=s,
                train_targets=train_targets,
                train_pools=train_pools,
                base_dev=base_dev,
                ctx_maps=cmap,
                tasks=tasks,
                seen_tids=seen_tids,
                out_dir=out_dir,
                dev=dev,
            )
            policies[(arm_name, s)] = pol
            histories[f"{arm_name}_s{s}"] = hist

    # Phase 3: Evaluate all 4 policies across all 3 models x 24 tasks = 72 held-out pairs
    print("[G7] Phase 3: Evaluating all 4 policies on 72 held-out pairs...")
    eval_path = os.path.join(out_dir, "eval_rows.jsonl")
    eval_rows: list[dict[str, Any]] = []
    done_keys: set[tuple[str, int, str, str]] = set()
    if os.path.exists(eval_path):
        with open(eval_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    eval_rows.append(r)
                    done_keys.add((r["method"], int(r["seed"]), r["target"], r["task"]))

    def eval_one_target(
        tname: str,
        target_obj: LoadedTarget,
        pools_map: dict[str, mm_data.EncodedPool],
        c_geom: dict[str, torch.Tensor],
        c_nogeom: dict[str, torch.Tensor],
    ):
        lora.disable(target_obj.handles)
        base_test = {}
        for tid in all_tids:
            base_test[tid], _ = lm_evaluate(target_obj, tasks[tid], tasks[tid].test, eval_bs, max_new, dev)

        for tid in tqdm(all_tids, desc=f"G7-Eval-{tname}"):
            task = tasks[tid]
            split_tag = "unseen" if tid in unseen_tids else "seen"
            group_key = f"{tname}|{split_tag}"
            b_acc = base_test[tid]
            for arm_name, c_map in [("rl_g7_multimodel_geom", c_geom), ("rl_g7_multimodel_nogeom", c_nogeom)]:
                for s in SEEDS:
                    if (arm_name, s, tname, tid) in done_keys:
                        continue
                    pol = policies[(arm_name, s)]
                    with torch.no_grad():
                        rec, _, _ = pol.sample_recipe(c_map[tid], deterministic=True)
                    info = lm_train(
                        target_obj,
                        pools_map[tid],
                        rec,
                        seed=seed_eval,
                        budget_mult=1.0,
                        time_cap_s=time_cap,
                        device=dev,
                    )
                    acc_te, _ = lm_evaluate(target_obj, task, task.test, eval_bs, max_new, dev)
                    row = {
                        "method": arm_name,
                        "seed": s,
                        "target": tname,
                        "task": tid,
                        "family": task.family,
                        "task_split": split_tag,
                        "model_seen_in_g7": tname in TRAIN_MODELS,
                        "group": group_key,
                        "base_acc": round(b_acc, 4),
                        "new_acc": round(acc_te, 4),
                        "reward": round(acc_te - b_acc, 4),
                        "train_s": info["train_s"],
                        "recipe": {k: rec.get(k) for k in G1_KEYS},
                    }
                    eval_rows.append(row)
                    done_keys.add((arm_name, s, tname, tid))
                    with open(eval_path, "a", encoding="utf-8") as f:
                        f.write(json.dumps(row) + "\n")
        lora.disable(target_obj.handles)

    for tname in TRAIN_MODELS:
        eval_one_target(tname, train_targets[tname], train_pools[tname], ctx_geom[tname], ctx_nogeom[tname])
    del train_targets, train_pools
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # Load unseen SmolLM2-360M
    t360 = LoadedTarget("smollm2-360m", cfg["targets"]["smollm2-360m"]["hf"], recipes.R_MAX)
    pools360 = {tid: mm_data.encode(t360.tok, tasks[tid], tasks[tid].train) for tid in all_tids}
    lora.disable(t360.handles)
    g360 = model_geometry_features(t360)
    c360_nogeom = {tid: extract_lm_task_features(t360, tasks[tid].view()) for tid in all_tids}
    c360_geom = {tid: torch.cat([c360_nogeom[tid], g360], dim=0) for tid in all_tids}
    eval_one_target("smollm2-360m", t360, pools360, c360_geom, c360_nogeom)
    del t360, pools360
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # Phase 4: Aggregate seed-averaged G7 results and compare with G1/G5 baselines
    baselines = load_baseline_rows()
    hard_keys = {
        k for k, r in baselines["conventional_lora"].items() if r["new_acc"] < 0.90
    }

    # Build seed-averaged 72-pair rows for each G7 arm
    g7_avg_rows: dict[str, list[dict[str, Any]]] = {}
    g7_per_seed_summary: dict[str, dict[str, Any]] = {}
    learned_recipes_by_model: dict[str, dict[str, Any]] = {}

    for arm_name in ("rl_g7_multimodel_geom", "rl_g7_multimodel_nogeom"):
        arm_rows = [r for r in eval_rows if r["method"] == arm_name]
        for s in SEEDS:
            s_rows = [r for r in arm_rows if int(r["seed"]) == s]
            g7_per_seed_summary[f"{arm_name}_s{s}"] = summarize_method(s_rows, hard_keys)

        # Average across seeds per (target, task) pair
        by_pair: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for r in arm_rows:
            by_pair.setdefault((r["target"], r["task"]), []).append(r)
        avg_list = []
        for (tname, tid), grp in sorted(by_pair.items()):
            avg_list.append({
                "method": arm_name,
                "target": tname,
                "task": tid,
                "family": grp[0]["family"],
                "task_split": grp[0]["task_split"],
                "group": grp[0]["group"],
                "base_acc": round(statistics.mean([x["base_acc"] for x in grp]), 4),
                "new_acc": round(statistics.mean([x["new_acc"] for x in grp]), 4),
                "reward": round(statistics.mean([x["reward"] for x in grp]), 4),
            })
        g7_avg_rows[arm_name] = avg_list

        # Recipe statistics per target model
        rec_stats = {}
        for m in ALL_MODELS:
            mr = [r["recipe"] for r in arm_rows if r["target"] == m]
            rec_stats[m] = {
                "mean_lr": round(statistics.mean([float(x["lr"]) for x in mr]), 6),
                "mean_steps": round(statistics.mean([float(x["steps"]) for x in mr]), 2),
                "mean_rank": round(statistics.mean([float(x["rank"]) for x in mr]), 2),
                "mean_n_train": round(statistics.mean([float(x["n_train"]) for x in mr]), 2),
                "modules_all_frac": round(statistics.mean([1.0 if x["modules"] == "all" else 0.0 for x in mr]), 3),
            }
        learned_recipes_by_model[arm_name] = rec_stats

    summary: dict[str, Any] = {}
    for b_key in ("rl_g1_arm_a", "conventional_lora", "heuristic_arm_a", "qwen3_4b_prompted"):
        summary[b_key] = summarize_method(list(baselines[b_key].values()), hard_keys)
    for arm_name in ("rl_g7_multimodel_geom", "rl_g7_multimodel_nogeom"):
        summary[arm_name] = summarize_method(g7_avg_rows[arm_name], hard_keys)

    # Paired tests
    reward_maps: dict[str, dict[tuple[str, str], float]] = {}
    for b_key in ("rl_g1_arm_a", "conventional_lora", "heuristic_arm_a", "qwen3_4b_prompted"):
        reward_maps[b_key] = {k: float(v["reward"]) for k, v in baselines[b_key].items()}
    for arm_name in ("rl_g7_multimodel_geom", "rl_g7_multimodel_nogeom"):
        reward_maps[arm_name] = {(r["target"], r["task"]): float(r["reward"]) for r in g7_avg_rows[arm_name]}

    all72_keys = sorted(reward_maps["rl_g7_multimodel_geom"].keys())
    qwen24_keys = [k for k in all72_keys if k[0] == "qwen3-0.6b"]
    unseen360_keys = [k for k in all72_keys if k[0] == "smollm2-360m"]
    hard20_keys = sorted(hard_keys)

    paired: dict[str, Any] = {}
    for scope, kset in [
        ("all72", all72_keys),
        ("qwen24", qwen24_keys),
        ("unseen360", unseen360_keys),
        ("hard20", hard20_keys),
    ]:
        paired[f"geom_vs_nogeom_{scope}"] = paired_test(
            reward_maps["rl_g7_multimodel_geom"], reward_maps["rl_g7_multimodel_nogeom"], kset
        )
        paired[f"geom_vs_g1_{scope}"] = paired_test(
            reward_maps["rl_g7_multimodel_geom"], reward_maps["rl_g1_arm_a"], kset
        )
        paired[f"nogeom_vs_g1_{scope}"] = paired_test(
            reward_maps["rl_g7_multimodel_nogeom"], reward_maps["rl_g1_arm_a"], kset
        )
        for comp in ("conventional_lora", "heuristic_arm_a", "qwen3_4b_prompted"):
            paired[f"geom_vs_{comp}_{scope}"] = paired_test(
                reward_maps["rl_g7_multimodel_geom"], reward_maps[comp], kset
            )

    svg_path, png_path = plot_g7_comparison(summary, out_dir)
    table_ids = asyncio.run(record_g7_tables(summary, paired))

    report = {
        "name": "g7_multimodel_arm_a",
        "env": env_report(),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "seeds": list(SEEDS),
        "train_models": list(TRAIN_MODELS),
        "unseen_model": "smollm2-360m",
        "n_eval_pairs": 72,
        "n_hard_pairs": len(hard_keys),
        "summary": summary,
        "per_seed_summary": g7_per_seed_summary,
        "learned_recipes_by_model": learned_recipes_by_model,
        "paired_tests": paired,
        "table_ids": table_ids,
        "figures": {"comparison": [svg_path, png_path]},
    }
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n=== EXPERIMENT G7 SUMMARY (72 HELD-OUT PAIRS, 2-SEED MEAN) ===")
    print(f"Elapsed: {report['elapsed_s']}s | Tables: {table_ids}")
    for m_key, m_lbl, _ in COMPARE_META:
        s = summary[m_key]
        bm = s["by_model"]
        print(
            f"  {m_lbl:28s} | all72={s['overall_mean_reward']:+.4f} "
            f"| 135M={bm['smollm2-135m']['mean_reward']:+.4f} "
            f"| 360M(unseen)={bm['smollm2-360m']['mean_reward']:+.4f} "
            f"| Qwen0.6B={bm['qwen3-0.6b']['mean_reward']:+.4f} "
            f"| hard20={s['hard_subset_mean_reward']:+.4f}"
        )
    print("\n=== KEY PAIRED TESTS ===")
    for k in (
        "geom_vs_nogeom_all72", "geom_vs_nogeom_qwen24", "geom_vs_nogeom_unseen360",
        "geom_vs_g1_all72", "geom_vs_g1_qwen24", "geom_vs_g1_unseen360",
        "nogeom_vs_g1_all72", "nogeom_vs_g1_qwen24",
        "geom_vs_conventional_lora_all72", "geom_vs_heuristic_arm_a_all72", "geom_vs_qwen3_4b_prompted_all72",
    ):
        v = paired[k]
        print(
            f"  {k:34s} | diff={v['mean_diff']:+.4f} win={v['win_rate']:.1%} "
            f"p_t={v['p_ttest']:.5f} p_w={v['p_wilcoxon']:.5f}"
        )


if __name__ == "__main__":
    main()
