"""Experiment G2: Level 1 Arm B — Black-Box RL LoRA Weight Generator on Real SmolLM2-135M.

Trains `Level1ArmBHypernet` via GRPO strictly from black-box rewards (no backprop through
the LLM!) to synthesize complete LoRA adapters `(A, B, scale)` for all 210 LoRA modules of
`SmolLM2-135M` from a fast 1-batch train-split gradient sketch (zero dev/test leakage).

Evaluates on all 24 held-out tasks (12 seen + 12 unseen, `test_n=64`), comparing:
  1. random_arm_b      (random LoRA weights, 0 target steps)
  2. naive_1step_lora  (unlearned 1-step LoRA update from same train batch)
  3. rl_arm_b_zeroshot (RL-synthesized LoRA weights, 0 target fine-tuning steps)
  4. cold_lora_20      (20-step cold-start conventional LoRA)
  5. rl_arm_b_warm20   (RL-synthesized LoRA + 20 AdamW fine-tuning steps)
"""
from __future__ import annotations

import asyncio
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
import torch.nn.functional as F
import yaml
from tqdm import tqdm

import qualia
from qualia import colors

from mm import data as mm_data
from mm import lora, recipes
from mm.evaluate import evaluate as lm_evaluate
from mm.executors.recipe_lora import _loss, train as lm_train
from mm.framework.arms import LoRABackboneMLP
from mm.framework.level1_llm import apply_level1_arm_b_lora_delta, extract_lm_task_features
from mm.hw import env_report, get_device, setup_runtime
from mm.targets import LoadedTarget
from mm.tasks.suite import Task, build_task

METHOD_META = [
    ("random_arm_b", "Random Arm B (0 steps)", colors.theme_brown),
    ("naive_1step_lora", "Naive 1-step LoRA (unlearned)", colors.theme_gray),
    ("rl_arm_b_zeroshot", "RL Arm B Hypernet (0 steps)", colors.theme_green),
    ("cold_lora_20", "Cold-Start LoRA (20 steps)", colors.theme_orange),
    ("rl_arm_b_warm20", "RL Arm B + 20 LoRA steps", colors.theme_blue),
]


def _layer_group(name: str, n_layers: int = 30) -> int:
    """Map a LoRA module name to one of 6 groups: (early/mid/late) x (attn/mlp)."""
    is_mlp = name.rsplit(".", 1)[-1] in lora.MLP
    parts = name.split(".")
    layer_idx = 0
    for p in parts:
        if p.isdigit():
            layer_idx = int(p)
            break
    bucket = 0 if layer_idx < n_layers // 3 else (1 if layer_idx < 2 * n_layers // 3 else 2)
    return bucket * 2 + (1 if is_mlp else 0)


def compute_train_gradient_sketch(
    target: LoadedTarget,
    pool: mm_data.EncodedPool,
    rank: int,
    seed: int,
    dev,
    n_sketch: int = 48,
) -> dict[str, Any]:
    """Compute a fast 1-batch LoRA gradient sketch strictly from TaskView.train (zero test leakage)."""
    model, handles, tok = target.model, target.handles, target.tok
    params = lora.configure(handles, rank, float(rank) * 2.0, "all", seed)
    idxs = mm_data.select(pool, min(n_sketch, len(pool.lengths)), "random", seed)
    src = mm_data.to_device(pool, idxs, tok.pad_token_id, dev)
    backbone = getattr(model, "model", None)
    head = model.get_output_embeddings()

    # Pass 1: gradient wrt B (with B=0, A=kaiming)
    L = max(src.lengths)
    loss1 = _loss(model, backbone, head, src.ids[:, :L], src.mask[:, :L], src.labels[:, :L])
    loss1.backward()

    gB_map: dict[str, torch.Tensor] = {}
    A0_map: dict[str, torch.Tensor] = {}
    group_b_norms = [[] for _ in range(6)]
    with torch.no_grad():
        for name, h in handles.items():
            if not h.active:
                continue
            gB = h.B.grad[:, :rank].detach().clone() if h.B.grad is not None else torch.zeros_like(h.B[:, :rank])
            nrm = float(gB.norm().item())
            group_b_norms[_layer_group(name)].append(nrm)
            gB_unit = -gB / (nrm + 1e-6)
            gB_map[name] = gB_unit.cpu()
            A0_map[name] = h.A[:rank].detach().cpu().clone()
            # Small probe step on B so Pass 2 yields non-zero gradient wrt A
            h.B[:, :rank].copy_(gB_unit * 0.02)
            if h.A.grad is not None:
                h.A.grad.zero_()
            if h.B.grad is not None:
                h.B.grad.zero_()

    # Pass 2: gradient wrt A
    loss2 = _loss(model, backbone, head, src.ids[:, :L], src.mask[:, :L], src.labels[:, :L])
    loss2.backward()
    gA_map: dict[str, torch.Tensor] = {}
    group_a_norms = [[] for _ in range(6)]
    with torch.no_grad():
        for name, h in handles.items():
            if not h.active:
                continue
            gA = h.A.grad[:rank].detach().clone() if h.A.grad is not None else torch.zeros_like(h.A[:rank])
            nrm = float(gA.norm().item())
            group_a_norms[_layer_group(name)].append(nrm)
            gA_map[name] = (-gA / (nrm + 1e-6)).cpu()
            if h.A.grad is not None:
                h.A.grad.zero_()
            if h.B.grad is not None:
                h.B.grad.zero_()

    lora.disable(handles)
    # 12-dim gradient norm summary (log1p mean norm per group for B and A)
    norm_feats = [
        math.log1p(sum(v) / max(len(v), 1)) for v in group_b_norms
    ] + [
        math.log1p(sum(v) / max(len(v), 1)) for v in group_a_norms
    ]
    return {
        "rank": rank,
        "A0": A0_map,
        "gA": gA_map,
        "gB": gB_map,
        "norm_feats": torch.tensor(norm_feats, dtype=torch.float32),
    }


def apply_synthesized_lora(
    target: LoadedTarget,
    sketch: dict[str, Any],
    code: torch.Tensor,
) -> None:
    """Write RL-synthesized LoRA weights directly into `target.handles` (0 target gradient steps)."""
    rank = int(sketch["rank"])
    # code[0:6] -> per-group B step magnitudes in [0, 0.30]
    # code[6:12] -> per-group A step magnitudes in [0, 0.15]
    b_scales = torch.sigmoid(code[:6]) * 0.30
    a_scales = torch.sigmoid(code[6:12]) * 0.15
    with torch.no_grad():
        for name, h in target.handles.items():
            if name not in sketch["A0"]:
                h.active, h.r, h.scale = False, 0, 0.0
                continue
            grp = _layer_group(name)
            bs = float(b_scales[grp].item())
            as_ = float(a_scales[grp].item())
            h.A.zero_()
            h.B.zero_()
            A_new = sketch["A0"][name] + as_ * sketch["gA"][name]
            B_new = bs * sketch["gB"][name]
            h.A[:rank].copy_(A_new.to(h.A.device, dtype=h.A.dtype))
            h.B[:, :rank].copy_(B_new.to(h.B.device, dtype=h.B.dtype))
            h.r = rank
            h.scale = 2.0  # alpha/r = 2.0
            h.active = True


def warm_finetune_from_current_lora(
    target: LoadedTarget,
    pool: mm_data.EncodedPool,
    steps: int,
    lr: float,
    seed: int,
    dev,
) -> dict[str, Any]:
    """Continue LoRA AdamW fine-tuning from the ALREADY-WRITTEN Arm B LoRA weights."""
    model, handles, tok = target.model, target.handles, target.tok
    params = [p for h in handles.values() if h.active for p in (h.A, h.B)]
    idxs = mm_data.select(pool, min(256, len(pool.lengths)), "random", seed)
    src = mm_data.to_device(pool, idxs, tok.pad_token_id, dev)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01, fused=(dev.type == "cuda"))
    backbone = getattr(model, "model", None)
    head = model.get_output_embeddings()
    g = torch.Generator().manual_seed(seed)
    order, ptr = torch.randperm(len(idxs), generator=g).tolist(), 0
    bs = min(16, len(idxs))
    losses = []
    for step in range(steps):
        if ptr + bs > len(order):
            order, ptr = torch.randperm(len(idxs), generator=g).tolist(), 0
        b = order[ptr: ptr + bs]
        ptr += bs
        L = max(src.lengths[j] for j in b)
        bi = torch.tensor(b, device=dev)
        loss = _loss(model, backbone, head, src.ids.index_select(0, bi)[:, :L],
                     src.mask.index_select(0, bi)[:, :L], src.labels.index_select(0, bi)[:, :L])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if step == 0 or step == steps - 1:
            losses.append(round(float(loss.detach().item()), 4))
    return {"loss_first": losses[0], "loss_last": losses[-1]}


@torch.no_grad()
def eval_dev_nll(target: LoadedTarget, pool_dev: mm_data.EncodedPool, dev) -> float:
    model, tok = target.model, target.tok
    model.eval()
    idxs = list(range(len(pool_dev.lengths)))
    src = mm_data.to_device(pool_dev, idxs, tok.pad_token_id, dev)
    L = max(src.lengths)
    backbone = getattr(model, "model", None)
    head = model.get_output_embeddings()
    return float(_loss(model, backbone, head, src.ids[:, :L], src.mask[:, :L], src.labels[:, :L]).item())


class Level1ArmBHypernet(nn.Module):
    """Black-box RL Gaussian hypernetwork synthesizing LoRA adapters for SmolLM2-135M."""

    CODE_DIM = 12

    def __init__(self, context_dim: int = 28, hidden_dim: int = 64, name: str = "rl_l1_arm_b_hypernet"):
        super().__init__()
        self.name = name
        self.backbone = LoRABackboneMLP(context_dim, hidden_dim, r_max=8)
        self.mean_head = nn.Linear(hidden_dim, self.CODE_DIM)
        self.log_std = nn.Parameter(torch.full((self.CODE_DIM,), -0.5))
        nn.init.normal_(self.mean_head.weight, std=0.05)
        nn.init.constant_(self.mean_head.bias, -1.5)  # starts with modest scales

    def distribution(self, ctx: torch.Tensor) -> torch.distributions.Normal:
        h = self.backbone(ctx.unsqueeze(0) if ctx.dim() == 1 else ctx)
        mean = self.mean_head(h).squeeze(0)
        std = torch.exp(self.log_std.clamp(-2.5, 0.5))
        return torch.distributions.Normal(mean, std)

    def sample_code(self, ctx: torch.Tensor, deterministic: bool = False):
        dist = self.distribution(ctx)
        # IMPORTANT: dist.sample() (detached) so log_prob gradient wrt mean is exact!
        code = dist.mean if deterministic else dist.sample()
        lp = dist.log_prob(code).sum()
        ent = dist.entropy().sum()
        return code.detach(), lp, ent


def plot_g2_comparison(summary: dict[str, Any], out_dir: str) -> tuple[str, str]:
    regimes = [("seen", "Seen Tasks (12)"), ("unseen", "Unseen Tasks (12)"), ("all", "All 24 Tasks")]
    x = np.arange(len(regimes))
    width = 0.80 / len(METHOD_META)
    fig, ax = plt.subplots(figsize=(9.8, 4.5), constrained_layout=True)
    for i, (m_key, m_lbl, col) in enumerate(METHOD_META):
        vals = [
            summary[m_key]["seen_mean_reward"],
            summary[m_key]["unseen_mean_reward"],
            summary[m_key]["overall_mean_reward"],
        ]
        offset = (i - (len(METHOD_META) - 1) / 2.0) * width
        ax.bar(x + offset, vals, width * 0.9, label=m_lbl, color=col, edgecolor="none")
    ax.axhline(0.0, color="#666666", linewidth=0.9, linestyle="--")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in regimes])
    ax.set_ylabel("Mean held-out exact-match gain  R = Acc(T', τ) − Acc(T, τ)")
    ax.set_title("Experiment G2 (Level 1 Arm B): RL LoRA Weight Synthesis on SmolLM2-135M")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, frameon=False, fontsize=8.8)
    qualia.style(fig)

    svg_path = os.path.join(out_dir, "fig_g2_arm_b_llm.svg")
    png_path = os.path.join(out_dir, "fig_g2_arm_b_llm.png")
    qualia.save_figure(fig, svg_path)
    fig.savefig(png_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return svg_path, png_path


async def record_g2_tables(summary: dict, paired: dict) -> dict[str, str]:
    tbl = qualia.table(
        "g2-arm-b-llm-comparison",
        title="Experiment G2 Arm B RL LoRA weight synthesis on SmolLM2-135M (24 tasks)",
        replace_own=True,
    )
    recs, rids = [], []
    for m_key, m_lbl, _ in METHOD_META:
        s = summary[m_key]
        recs.append({
            "method": m_key,
            "label": m_lbl,
            "overall_reward": float(s["overall_mean_reward"]),
            "seen_reward": float(s["seen_mean_reward"]),
            "unseen_reward": float(s["unseen_mean_reward"]),
            "overall_new_acc": float(s["overall_mean_new_acc"]),
            "mean_nll_drop": float(s["mean_nll_drop"]),
        })
        rids.append(f"g2:{m_key}")
    r1 = await tbl.write(recs, row_ids=rids)
    await tbl.flush()

    ptbl = qualia.table(
        "g2-arm-b-llm-paired",
        title="Experiment G2 Arm B paired statistical comparisons (24 tasks)",
        replace_own=True,
    )
    precs, prids = [], []
    for k, v in paired.items():
        precs.append({"comparison": k, **{kk: float(vv) for kk, vv in v.items()}})
        prids.append(f"g2p:{k}")
    r2 = await ptbl.write(precs, row_ids=prids)
    await ptbl.flush()
    return {"comparison_table_id": r1.get("table_id", ""), "paired_table_id": r2.get("table_id", "")}


def main():
    setup_runtime()
    with open("batches/level1_g1_deep.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    out_dir = "results/g2_arm_b_llm"
    os.makedirs(out_dir, exist_ok=True)
    dev = get_device()
    seed = 42
    rng = random.Random(seed)
    torch.manual_seed(seed)
    t0 = time.perf_counter()

    seen_tids = list(cfg["tasks"]["seen"])
    unseen_tids = list(cfg["tasks"]["unseen"])
    all_tids = seen_tids + unseen_tids
    dcfg = cfg["data"]
    tasks: dict[str, Task] = {
        tid: build_task(tid, dcfg["train_pool"], dcfg["dev_n"], dcfg["test_n"], dcfg["seed"])
        for tid in all_tids
    }

    target = LoadedTarget("smollm2-135m", cfg["targets"]["smollm2-135m"]["hf"], recipes.R_MAX)
    pools_tr = {tid: mm_data.encode(target.tok, tasks[tid], tasks[tid].train) for tid in all_tids}
    pools_dv = {tid: mm_data.encode(target.tok, tasks[tid], tasks[tid].dev) for tid in all_tids}
    pools_te = {tid: mm_data.encode(target.tok, tasks[tid], tasks[tid].test) for tid in all_tids}

    # Precompute base dev/test metrics and train-only gradient sketches for all 24 tasks
    lora.disable(target.handles)
    base_dev_acc, base_dev_nll, base_test_acc, base_test_nll = {}, {}, {}, {}
    sketches, contexts = {}, {}
    for tid in tqdm(all_tids, desc="G2-Sketches"):
        lora.disable(target.handles)
        base_dev_acc[tid], _ = lm_evaluate(target, tasks[tid], tasks[tid].dev, 64, 32, dev)
        base_dev_nll[tid] = eval_dev_nll(target, pools_dv[tid], dev)
        base_test_acc[tid], _ = lm_evaluate(target, tasks[tid], tasks[tid].test, 64, 32, dev)
        base_test_nll[tid] = eval_dev_nll(target, pools_te[tid], dev)
        t_feat = extract_lm_task_features(target, tasks[tid].view())
        sk = compute_train_gradient_sketch(target, pools_tr[tid], rank=8, seed=seed, dev=dev, n_sketch=48)
        sketches[tid] = sk
        contexts[tid] = torch.cat([t_feat, sk["norm_feats"]], dim=0)

    # Train Level1ArmBHypernet via black-box GRPO on 12 seen tasks (dev reward only!)
    policy = Level1ArmBHypernet(context_dim=28, hidden_dim=64)
    opt = torch.optim.Adam(policy.parameters(), lr=6e-3)
    history = []
    for it in tqdm(range(1, 41), desc="G2-ArmB-GRPO"):
        policy.train()
        batch_tids = rng.sample(seen_tids, k=3)
        pg_losses, ent_terms, iter_rews, iter_accs = [], [], [], []
        for tid in batch_tids:
            ctx = contexts[tid]
            sk = sketches[tid]
            lps, ents, rews = [], [], []
            for _ in range(6):
                code, lp, ent = policy.sample_code(ctx, deterministic=False)
                apply_synthesized_lora(target, sk, code)
                acc_d, _ = lm_evaluate(target, tasks[tid], tasks[tid].dev, 64, 32, dev)
                nll_d = eval_dev_nll(target, pools_dv[tid], dev)
                # Shaped black-box reward: dev exact-match gain + smooth dev NLL improvement
                nll_gain = max(-0.5, min(2.0, base_dev_nll[tid] - nll_d))
                r_val = float(acc_d - base_dev_acc[tid]) + 0.15 * nll_gain
                lps.append(lp)
                ents.append(ent)
                rews.append(r_val)
                iter_accs.append(float(acc_d - base_dev_acc[tid]))
            iter_rews.extend(rews)
            r_t = torch.tensor(rews, dtype=torch.float32)
            std = r_t.std(unbiased=False)
            adv = (r_t - r_t.mean()) / (std + 1e-6) if float(std.item()) > 1e-6 else (r_t - r_t.mean())
            for lp, ent, a in zip(lps, ents, adv):
                pg_losses.append(-lp * a)
                ent_terms.append(ent)
        loss = torch.stack(pg_losses).mean() - 0.005 * torch.stack(ent_terms).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
        history.append({
            "iter": it,
            "mean_shaped_reward": round(statistics.mean(iter_rews), 4),
            "mean_dev_em_gain": round(statistics.mean(iter_accs), 4),
        })

    torch.save({"state_dict": policy.state_dict()}, os.path.join(out_dir, "rl_arm_b_hypernet_135m.pt"))
    policy.eval()

    # Held-out test evaluation across all 24 tasks
    eval_rows = []
    for tid in tqdm(all_tids, desc="G2-Eval-24"):
        task = tasks[tid]
        split_tag = "unseen" if tid in unseen_tids else "seen"
        b_acc = base_test_acc[tid]
        b_nll = base_test_nll[tid]
        sk = sketches[tid]
        ctx = contexts[tid]

        # 1. Random Arm B (0 steps)
        apply_level1_arm_b_lora_delta(target, rank=8, scale=0.5, seed=seed + hash(tid) % 1000, modules="all")
        acc, _ = lm_evaluate(target, task, task.test, 64, 32, dev)
        nll = eval_dev_nll(target, pools_te[tid], dev)
        eval_rows.append({"method": "random_arm_b", "task": tid, "split": split_tag, "base_acc": b_acc, "new_acc": acc, "reward": acc - b_acc, "nll_drop": b_nll - nll})

        # 2. Naive 1-step unlearned LoRA (fixed uniform small scale code = -2.2 -> ~0.03)
        apply_synthesized_lora(target, sk, torch.full((12,), -2.2))
        acc, _ = lm_evaluate(target, task, task.test, 64, 32, dev)
        nll = eval_dev_nll(target, pools_te[tid], dev)
        eval_rows.append({"method": "naive_1step_lora", "task": tid, "split": split_tag, "base_acc": b_acc, "new_acc": acc, "reward": acc - b_acc, "nll_drop": b_nll - nll})

        # 3. RL Arm B Hypernet (zero-shot, 0 steps)
        with torch.no_grad():
            code_rl, _, _ = policy.sample_code(ctx, deterministic=True)
        apply_synthesized_lora(target, sk, code_rl)
        acc, _ = lm_evaluate(target, task, task.test, 64, 32, dev)
        nll = eval_dev_nll(target, pools_te[tid], dev)
        eval_rows.append({"method": "rl_arm_b_zeroshot", "task": tid, "split": split_tag, "base_acc": b_acc, "new_acc": acc, "reward": acc - b_acc, "nll_drop": b_nll - nll})

        # 4. RL Arm B + 20 LoRA warm-start steps
        warm_finetune_from_current_lora(target, pools_tr[tid], steps=20, lr=5e-4, seed=seed, dev=dev)
        acc, _ = lm_evaluate(target, task, task.test, 64, 32, dev)
        nll = eval_dev_nll(target, pools_te[tid], dev)
        eval_rows.append({"method": "rl_arm_b_warm20", "task": tid, "split": split_tag, "base_acc": b_acc, "new_acc": acc, "reward": acc - b_acc, "nll_drop": b_nll - nll})

        # 5. Cold-start Conventional LoRA (20 steps, same lr=5e-4, rank=8, all modules)
        rec20 = dict(recipes.DEFAULT, steps=20, lr=5e-4, rank=8, alpha_ratio=2.0, modules="all", n_train=256, batch_size=16, weight_decay=0.01)
        lm_train(target, pools_tr[tid], rec20, seed=seed, budget_mult=1.0, time_cap_s=30.0, device=dev)
        acc, _ = lm_evaluate(target, task, task.test, 64, 32, dev)
        nll = eval_dev_nll(target, pools_te[tid], dev)
        eval_rows.append({"method": "cold_lora_20", "task": tid, "split": split_tag, "base_acc": b_acc, "new_acc": acc, "reward": acc - b_acc, "nll_drop": b_nll - nll})

    lora.disable(target.handles)

    summary = {}
    for m_key, _, _ in METHOD_META:
        mr = [r for r in eval_rows if r["method"] == m_key]
        sr = [r for r in mr if r["split"] == "seen"]
        ur = [r for r in mr if r["split"] == "unseen"]
        summary[m_key] = {
            "overall_mean_reward": round(statistics.mean([r["reward"] for r in mr]), 4),
            "seen_mean_reward": round(statistics.mean([r["reward"] for r in sr]), 4),
            "unseen_mean_reward": round(statistics.mean([r["reward"] for r in ur]), 4),
            "overall_mean_new_acc": round(statistics.mean([r["new_acc"] for r in mr]), 4),
            "mean_nll_drop": round(statistics.mean([r["nll_drop"] for r in mr]), 4),
        }

    by_m = {m: {r["task"]: r["reward"] for r in eval_rows if r["method"] == m} for m, _, _ in METHOD_META}
    paired = {}
    for a, b in [
        ("rl_arm_b_zeroshot", "random_arm_b"),
        ("rl_arm_b_zeroshot", "naive_1step_lora"),
        ("rl_arm_b_warm20", "cold_lora_20"),
    ]:
        xa = np.array([by_m[a][t] for t in all_tids])
        xb = np.array([by_m[b][t] for t in all_tids])
        diff = xa - xb
        _, p_t = stats.ttest_rel(xa, xb)
        try:
            _, p_w = stats.wilcoxon(diff)
        except ValueError:
            p_w = 1.0
        paired[f"{a}_vs_{b}"] = {
            "n_pairs": len(all_tids),
            "mean_diff": round(float(diff.mean()), 4),
            "win_rate": round(float((diff > 0).mean()), 4),
            "p_ttest": round(float(p_t), 6) if np.isfinite(p_t) else 1.0,
            "p_wilcoxon": round(float(p_w), 6),
        }

    with open(os.path.join(out_dir, "eval_rows.jsonl"), "w", encoding="utf-8") as f:
        for r in eval_rows:
            f.write(json.dumps(r) + "\n")
    svg, png = plot_g2_comparison(summary, out_dir)
    table_ids = asyncio.run(record_g2_tables(summary, paired))

    report = {
        "name": "g2_arm_b_llm",
        "env": env_report(),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "history": history,
        "summary": summary,
        "paired_tests": paired,
        "table_ids": table_ids,
        "figures": [svg, png],
    }
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n=== EXPERIMENT G2 (ARM B ON SMOLLM2-135M, 24 TASKS) ===")
    print(f"Elapsed: {report['elapsed_s']}s | Tables: {table_ids}")
    for m_key, m_lbl, _ in METHOD_META:
        s = summary[m_key]
        print(
            f"  {m_lbl:30s} | all24 R={s['overall_mean_reward']:+.4f} (seen={s['seen_mean_reward']:+.4f}, "
            f"unseen={s['unseen_mean_reward']:+.4f}) | nll_drop={s['mean_nll_drop']:+.4f}"
        )
    for k, v in paired.items():
        print(f"  {k:38s} | diff={v['mean_diff']:+.4f} win={v['win_rate']:.1%} p_t={v['p_ttest']:.5f} p_w={v['p_wilcoxon']:.5f}")


if __name__ == "__main__":
    main()
