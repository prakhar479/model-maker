"""Experiment G6 Trim Ablation: Isolating RL Policy Selection vs. Loss Trimming (`loss_trim_frac=0.3`).

Controlled ablation on the exact 24 noisy/clean pairs from Experiment G6
(`SmolLM2-135M` and `SmolLM2-360M` x 12 tasks: 6 noisy with 25% label corruption & n_train=96,
6 clean with n_train=256):

  1. rl_noisy_arm_a      : Full RL Noisy-Aware Arm A (from G6, learned loss_trim_frac=0.3)
  2. rl_notrim_arm_a     : Ablated RL Arm A trained identically on SmolLM2-135M (30 GRPO iters,
                           22-dim context, same seeds/tasks) with `loss_trim_frac=0.0` FIXED
  3. heuristic_trim_03   : Heuristic Arm A with `loss_trim_frac=0.3` enabled on ALL tasks
  4. heuristic_trim_diag : Heuristic Arm A with `loss_trim_frac=0.3` gated by train-only
                           corruption diagnostic (`tail_ratio/2 > 0.35` or `outlier_frac > 0.06`)
  5. heuristic_arm_a     : Clean-regime Heuristic Arm A (`loss_trim_frac=0.0`, from G6)
  6. conventional_lora   : Conventional LoRA (`loss_trim_frac=0.0`, from G6)
"""
from __future__ import annotations

import asyncio
import gc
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
import torch.nn as nn
from tqdm import tqdm

import qualia
from qualia import colors

from mm import data as mm_data
from mm import lora, recipes
from mm.evaluate import evaluate as lm_evaluate
from mm.framework.arms import LoRABackboneMLP
from mm.framework.level1_llm import extract_lm_task_features
from mm.hw import env_report, get_device, setup_runtime
from mm.targets import LoadedTarget
from mm.tasks.suite import Task

from scripts.run_g6_noisy_hard_l1 import (
    ALL_TASKS,
    SEEN_TASKS,
    TARGETS,
    UNSEEN_TASKS,
    build_noisy_hard_task,
    extract_train_corruption_features,
    heuristic_g6,
    train_with_loss_trim,
)

G6_NOTRIM_SPACE: dict[str, list[Any]] = {
    "lr": [1e-4, 3e-4, 8e-4, 2e-3],
    "steps": [30, 60, 120],
    "rank": [4, 8, 16],
    "weight_decay": [0.0, 0.01, 0.05],
    "modules": ["attn", "mlp", "all"],
    "selection": ["random", "short", "long"],
}
G6_NOTRIM_KEYS = list(G6_NOTRIM_SPACE.keys())

COMPARE_META = [
    ("conventional_lora", "Conventional LoRA", colors.theme_orange),
    ("heuristic_arm_a", "Heuristic (trim=0.0)", colors.theme_purple),
    ("rl_notrim_arm_a", "RL Arm A (No-Trim, 0.0)", colors.theme_red),
    ("heuristic_trim_03", "Heuristic (trim=0.3)", colors.theme_green),
    ("heuristic_trim_diag", "Heuristic (Diag-Trim)", colors.theme_brown),
    ("rl_noisy_arm_a", "RL Noisy-Aware (Full)", colors.theme_blue),
]


class NoTrimArmAPolicy(nn.Module):
    """Ablated G6 RL Arm A policy with `loss_trim_frac=0.0` fixed."""

    def __init__(self, context_dim: int = 22, hidden_dim: int = 64, name: str = "rl_notrim_arm_a"):
        super().__init__()
        self.name = name
        self.backbone = LoRABackboneMLP(context_dim, hidden_dim, r_max=8)
        self.heads = nn.ModuleDict(
            {f"h_{k}": nn.Linear(hidden_dim, len(vals)) for k, vals in G6_NOTRIM_SPACE.items()}
        )

    def sample_recipe(
        self,
        ctx: torch.Tensor,
        deterministic: bool = False,
    ) -> tuple[dict[str, Any], torch.Tensor, torch.Tensor]:
        h = self.backbone(ctx.unsqueeze(0) if ctx.dim() == 1 else ctx)
        rec = dict(recipes.DEFAULT)
        rec["alpha_ratio"] = 2.0
        rec["schedule"] = "cosine"
        rec["batch_size"] = 16
        rec["n_train"] = 256
        rec["warmup_frac"] = 0.05
        rec["loss_trim_frac"] = 0.0
        lp = torch.zeros((), dtype=torch.float32)
        ent = torch.zeros((), dtype=torch.float32)
        for k in G6_NOTRIM_KEYS:
            dist = torch.distributions.Categorical(logits=self.heads[f"h_{k}"](h).squeeze(0))
            idx = dist.probs.argmax() if deterministic else dist.sample()
            rec[k] = G6_NOTRIM_SPACE[k][int(idx.item())]
            lp = lp + dist.log_prob(idx)
            ent = ent + dist.entropy()
        return rec, lp, ent


def load_g6_baseline_rows() -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    with open("results/g6_noisy_hard_l1/eval_rows.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["method"] in ("rl_noisy_arm_a", "heuristic_arm_a", "conventional_lora"):
                out.setdefault(r["method"], []).append(r)
    for m in ("rl_noisy_arm_a", "heuristic_arm_a", "conventional_lora"):
        assert len(out.get(m, [])) == 24, f"Expected 24 rows for {m}"
    return out


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    noisy = [r for r in rows if r["is_noisy"]]
    clean = [r for r in rows if not r["is_noisy"]]
    unseen = [r for r in rows if r["task_split"] == "unseen"]
    m135 = [r for r in rows if r["target"] == "smollm2-135m"]
    m360 = [r for r in rows if r["target"] == "smollm2-360m"]
    return {
        "overall_reward": round(statistics.mean([r["reward"] for r in rows]), 4),
        "noisy_subset_reward": round(statistics.mean([r["reward"] for r in noisy]), 4),
        "clean_subset_reward": round(statistics.mean([r["reward"] for r in clean]), 4),
        "unseen_reward": round(statistics.mean([r["reward"] for r in unseen]), 4),
        "smollm2_135m_reward": round(statistics.mean([r["reward"] for r in m135]), 4),
        "smollm2_360m_reward": round(statistics.mean([r["reward"] for r in m360]), 4),
        "overall_new_acc": round(statistics.mean([r["new_acc"] for r in rows]), 4),
    }


def paired_test(a_rows: list[dict[str, Any]], b_rows: list[dict[str, Any]], subset: str = "all24") -> dict[str, Any]:
    amap = {(r["target"], r["task"]): r for r in a_rows}
    bmap = {(r["target"], r["task"]): r for r in b_rows}
    keys = sorted(amap.keys())
    if subset == "noisy12":
        keys = [k for k in keys if amap[k]["is_noisy"]]
    elif subset == "clean12":
        keys = [k for k in keys if not amap[k]["is_noisy"]]
    xa = np.array([amap[k]["reward"] for k in keys], dtype=np.float64)
    xb = np.array([bmap[k]["reward"] for k in keys], dtype=np.float64)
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


def plot_ablation(summary: dict[str, Any], out_dir: str) -> tuple[str, str]:
    buckets = [
        ("noisy_subset_reward", "Noisy Subset\n(25% corrupt, n=96)"),
        ("clean_subset_reward", "Clean Subset\n(0% corrupt, n=256)"),
        ("unseen_reward", "Unseen Tasks\n(math + tool)"),
        ("overall_reward", "All 24 Pairs\n(135M + 360M)"),
    ]
    x = np.arange(len(buckets))
    width = 0.84 / len(COMPARE_META)
    fig, ax = plt.subplots(figsize=(11.8, 4.9), constrained_layout=True)
    for i, (m_key, m_lbl, col) in enumerate(COMPARE_META):
        vals = [summary[m_key][bk] for bk, _ in buckets]
        offset = (i - (len(COMPARE_META) - 1) / 2.0) * width
        bars = ax.bar(x + offset, vals, width * 0.9, label=m_lbl, color=col, edgecolor="none")
        for b, v in zip(bars, vals):
            ax.text(
                b.get_x() + b.get_width() / 2.0,
                v + 0.012,
                f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.2,
                rotation=90,
            )
    ax.axhline(0.0, color="#666666", linewidth=0.9, linestyle="--")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in buckets])
    ax.set_ylim(0.0, 0.92)
    ax.set_ylabel("Mean held-out exact-match gain  R = Acc(T', τ) − Acc(T, τ)")
    ax.set_title("Experiment G6 Trim Ablation: Isolating RL Policy Selection vs. Loss Trimming (24 Pairs)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, frameon=False, fontsize=8.8)
    qualia.style(fig)

    svg_path = os.path.join(out_dir, "fig_g6_ablation.svg")
    png_path = os.path.join(out_dir, "fig_g6_ablation.png")
    qualia.save_figure(fig, svg_path)
    fig.savefig(png_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return svg_path, png_path


async def record_tables(summary: dict[str, Any], paired: dict[str, Any]) -> dict[str, str]:
    tbl = qualia.table(
        "g6-trim-ablation-comparison",
        title="Experiment G6 loss-trimming ablation across 24 noisy/clean pairs",
        replace_own=True,
    )
    recs, rids = [], []
    for m_key, m_lbl, _ in COMPARE_META:
        s = summary[m_key]
        recs.append({"method": m_key, "label": m_lbl, **{k: float(v) for k, v in s.items()}})
        rids.append(f"g6a:{m_key}")
    r1 = await tbl.write(recs, row_ids=rids)
    await tbl.flush()

    ptbl = qualia.table(
        "g6-trim-ablation-paired",
        title="Experiment G6 trim ablation paired statistical tests",
        replace_own=True,
    )
    precs, prids = [], []
    for k, v in paired.items():
        precs.append({"comparison": k, **{kk: float(vv) for kk, vv in v.items()}})
        prids.append(f"g6ap:{k}")
    r2 = await ptbl.write(precs, row_ids=prids)
    await ptbl.flush()
    return {"comparison_table_id": r1.get("table_id", ""), "paired_table_id": r2.get("table_id", "")}


def main():
    setup_runtime()
    out_dir = "results/g6_ablation"
    os.makedirs(out_dir, exist_ok=True)
    dev = get_device()
    seed = 42
    rng = random.Random(seed)
    torch.manual_seed(seed)
    t0 = time.perf_counter()
    print(f"[G6-Ablation] Device={dev} | Starting on {env_report()}", flush=True)

    tasks: dict[str, Task] = {}
    task_meta: dict[str, dict[str, Any]] = {}
    for tid in ALL_TASKS:
        tasks[tid], task_meta[tid] = build_noisy_hard_task(tid, seed=seed)

    tgt_135 = LoadedTarget("smollm2-135m", TARGETS["smollm2-135m"], recipes.R_MAX)
    pools_tr_135 = {tid: mm_data.encode(tgt_135.tok, tasks[tid], tasks[tid].train) for tid in ALL_TASKS}

    base_dev_135: dict[str, float] = {}
    train_ctxs_135: dict[str, torch.Tensor] = {}
    for tid in tqdm(SEEN_TASKS, desc="G6Abl-TrainCtx-135M"):
        lora.disable(tgt_135.handles)
        base_dev_135[tid], _ = lm_evaluate(tgt_135, tasks[tid], tasks[tid].dev, 64, 32, dev)
        t_feat = extract_lm_task_features(tgt_135, tasks[tid].view())
        c_feat = extract_train_corruption_features(tgt_135, pools_tr_135[tid], dev)
        train_ctxs_135[tid] = torch.cat([t_feat, c_feat], dim=0)

    # Train NoTrimArmAPolicy (exact same GRPO loop as G6, with loss_trim_frac=0.0 fixed)
    ckpt_path = os.path.join(out_dir, "rl_notrim_arm_a.pt")
    policy = NoTrimArmAPolicy(context_dim=22, hidden_dim=64, name="rl_notrim_arm_a")
    if os.path.exists(ckpt_path):
        state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        policy.load_state_dict(state["state_dict"])
    else:
        opt = torch.optim.Adam(policy.parameters(), lr=5e-3)
        history = []
        for it in tqdm(range(1, 31), desc="G6Abl-NoTrim-GRPO"):
            policy.train()
            batch_tids = rng.sample(SEEN_TASKS, k=3)
            pg_losses, ent_terms, iter_rews = [], [], []
            for tid in batch_tids:
                ctx = train_ctxs_135[tid]
                task = tasks[tid]
                lps, ents, rews = [], [], []
                for g_idx in range(4):
                    rec, lp, ent = policy.sample_recipe(ctx, deterministic=False)
                    train_with_loss_trim(
                        tgt_135, pools_tr_135[tid], rec,
                        seed=seed + it * 17 + g_idx, budget_mult=0.5, time_cap_s=35.0, device=dev,
                    )
                    acc_d, _ = lm_evaluate(tgt_135, task, task.dev, 64, 32, dev)
                    lps.append(lp)
                    ents.append(ent)
                    rews.append(float(acc_d - base_dev_135[tid]))
                iter_rews.extend(rews)
                r_t = torch.tensor(rews, dtype=torch.float32)
                std = r_t.std(unbiased=False)
                adv = (r_t - r_t.mean()) / (std + 1e-6) if float(std.item()) > 1e-6 else (r_t - r_t.mean())
                for lp, ent, a in zip(lps, ents, adv):
                    pg_losses.append(-lp * a)
                    ent_terms.append(ent)

            loss = torch.stack(pg_losses).mean() - 0.012 * torch.stack(ent_terms).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()
            history.append({"iter": it, "mean_dev_reward": round(statistics.mean(iter_rews), 4)})
        torch.save({"state_dict": policy.state_dict(), "history": history}, ckpt_path)
    policy.eval()

    # Evaluate the 3 new ablation arms on all 24 held-out pairs
    eval_rows: list[dict[str, Any]] = []
    for mname in ("smollm2-135m", "smollm2-360m"):
        if mname == "smollm2-135m":
            tgt = tgt_135
            p_tr_map = pools_tr_135
        else:
            lora.disable(tgt_135.handles)
            del tgt_135, pools_tr_135
            gc.collect()
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            tgt = LoadedTarget(mname, TARGETS[mname], recipes.R_MAX)
            p_tr_map = {tid: mm_data.encode(tgt.tok, tasks[tid], tasks[tid].train) for tid in ALL_TASKS}

        for tid in tqdm(ALL_TASKS, desc=f"G6Abl-Eval-{mname}"):
            task = tasks[tid]
            is_noisy = task_meta[tid]["is_noisy"]
            split_tag = "unseen" if tid in UNSEEN_TASKS else "seen"
            lora.disable(tgt.handles)
            b_acc, _ = lm_evaluate(tgt, task, task.test, 64, 32, dev)
            t_feat = extract_lm_task_features(tgt, task.view())
            c_feat = extract_train_corruption_features(tgt, p_tr_map[tid], dev)
            ctx = torch.cat([t_feat, c_feat], dim=0)

            with torch.no_grad():
                rec_notrim, _, _ = policy.sample_recipe(ctx, deterministic=True)

            rec_htrim = heuristic_g6(task)
            rec_htrim["loss_trim_frac"] = 0.3

            # Diagnostic-gated heuristic: trim=0.3 when train corruption diagnostic indicates small/noisy pool
            # c_feat[2]=tail_ratio/2, c_feat[3]=outlier_frac, c_feat[5]=n_train/256
            diag_noisy = (float(c_feat[2].item()) > 0.35) or (float(c_feat[3].item()) > 0.06) or (float(c_feat[5].item()) < 0.6)
            rec_hdiag = heuristic_g6(task)
            rec_hdiag["loss_trim_frac"] = 0.3 if diag_noisy else 0.0

            for m_key, rec in [
                ("rl_notrim_arm_a", rec_notrim),
                ("heuristic_trim_03", rec_htrim),
                ("heuristic_trim_diag", rec_hdiag),
            ]:
                info = train_with_loss_trim(
                    tgt, p_tr_map[tid], rec,
                    seed=seed, budget_mult=1.0, time_cap_s=35.0, device=dev,
                )
                acc_te, _ = lm_evaluate(tgt, task, task.test, 64, 32, dev)
                eval_rows.append({
                    "method": m_key,
                    "target": mname,
                    "task": tid,
                    "family": task.family,
                    "task_split": split_tag,
                    "is_noisy": is_noisy,
                    "base_acc": round(b_acc, 4),
                    "new_acc": round(acc_te, 4),
                    "reward": round(acc_te - b_acc, 4),
                    "loss_trim_frac": float(rec["loss_trim_frac"]),
                    "diag_noisy": bool(diag_noisy),
                    "steps": int(info["steps_done"]),
                })
        lora.disable(tgt.handles)

    del tgt, p_tr_map
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    with open(os.path.join(out_dir, "eval_rows.jsonl"), "w", encoding="utf-8") as f:
        for r in eval_rows:
            f.write(json.dumps(r) + "\n")

    baselines = load_g6_baseline_rows()
    by_method: dict[str, list[dict[str, Any]]] = dict(baselines)
    for m_key in ("rl_notrim_arm_a", "heuristic_trim_03", "heuristic_trim_diag"):
        by_method[m_key] = [r for r in eval_rows if r["method"] == m_key]

    summary = {m_key: summarize(by_method[m_key]) for m_key, _, _ in COMPARE_META}

    paired = {}
    for scope in ("all24", "noisy12", "clean12"):
        paired[f"rl_full_vs_rl_notrim_{scope}"] = paired_test(by_method["rl_noisy_arm_a"], by_method["rl_notrim_arm_a"], scope)
        paired[f"rl_full_vs_htrim03_{scope}"] = paired_test(by_method["rl_noisy_arm_a"], by_method["heuristic_trim_03"], scope)
        paired[f"rl_full_vs_hdiag_{scope}"] = paired_test(by_method["rl_noisy_arm_a"], by_method["heuristic_trim_diag"], scope)
        paired[f"htrim03_vs_heuristic_{scope}"] = paired_test(by_method["heuristic_trim_03"], by_method["heuristic_arm_a"], scope)
        paired[f"hdiag_vs_heuristic_{scope}"] = paired_test(by_method["heuristic_trim_diag"], by_method["heuristic_arm_a"], scope)

    svg_path, png_path = plot_ablation(summary, out_dir)
    table_ids = asyncio.run(record_tables(summary, paired))

    report = {
        "name": "g6_trim_ablation",
        "env": env_report(),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "n_pairs": 24,
        "summary": summary,
        "paired_tests": paired,
        "table_ids": table_ids,
        "figures": [svg_path, png_path],
    }
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n=== EXPERIMENT G6 TRIM ABLATION (24 HELD-OUT PAIRS) ===")
    print(f"Elapsed: {report['elapsed_s']}s | Tables: {table_ids}")
    for m_key, m_lbl, _ in COMPARE_META:
        s = summary[m_key]
        print(
            f"  {m_lbl:26s} | all24={s['overall_reward']:+.4f} "
            f"| noisy12={s['noisy_subset_reward']:+.4f} "
            f"| clean12={s['clean_subset_reward']:+.4f} "
            f"| unseen={s['unseen_reward']:+.4f}"
        )
    print("\n=== KEY PAIRED TESTS ===")
    for k, v in paired.items():
        print(
            f"  {k:36s} | diff={v['mean_diff']:+.4f} win={v['win_rate']:.1%} "
            f"p_t={v['p_ttest']:.5f} p_w={v['p_wilcoxon']:.5f}"
        )


if __name__ == "__main__":
    main()
