"""Experiment G4: Multi-Architecture RL Arm B LoRA Weight Synthesis.

Trains `Level1ArmBHypernet` (32-dim context with 4 explicit model-geometry features)
JOINTLY on BOTH `SmolLM2-135M` and `Qwen/Qwen3-0.6B-Base` across the 12 seen tasks in
`batches/level1_g1_deep.yaml` via black-box GRPO (40 iterations, 3 tasks/iter mixing both
model families, 6 rollouts/task, using `dist.sample()`).

Evaluates on ALL 24 tasks (12 seen + 12 unseen) across ALL 3 target models:
  - `smollm2-135m` (seen model)
  - `qwen3-0.6b`   (seen model)
  - `smollm2-360m` (completely UNSEEN model)
Total: 72 held-out (model, task) test pairs!

Compares:
  1. random_arm_b                  (random LoRA weights, 0 steps)
  2. naive_1step_lora              (unlearned 1-step LoRA update from same train batch)
  3. rl_arm_b_multimodel_zeroshot  (multi-arch RL-synthesized LoRA weights, 0 steps)
  4. cold_lora_20                  (20-step cold-start conventional LoRA)
  5. rl_arm_b_multimodel_warm20    (multi-arch RL-synthesized LoRA + 20 AdamW steps)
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
from mm.executors.recipe_lora import _loss, train as lm_train
from mm.framework.arms import LoRABackboneMLP
from mm.framework.level1_llm import apply_level1_arm_b_lora_delta, extract_lm_task_features
from mm.hw import env_report, get_device, setup_runtime
from mm.targets import LoadedTarget
from mm.tasks.suite import Task, build_task

METHOD_META = [
    ("random_arm_b", "Random Arm B (0 steps)", colors.theme_brown),
    ("naive_1step_lora", "Naive 1-step LoRA (unlearned)", colors.theme_gray),
    ("rl_arm_b_multimodel_zeroshot", "RL Arm B Multi-Arch (0 steps)", colors.theme_green),
    ("cold_lora_20", "Cold-Start LoRA (20 steps)", colors.theme_orange),
    ("rl_arm_b_multimodel_warm20", "RL Arm B Multi-Arch + 20 steps", colors.theme_blue),
]


def get_num_layers(target: LoadedTarget) -> int:
    return int(getattr(target.model.config, "num_hidden_layers", 30))


def _layer_group(name: str, n_layers: int) -> int:
    """Map a LoRA module name to one of 6 groups: (early/mid/late) x (attn/mlp) using target's n_layers."""
    is_mlp = name.rsplit(".", 1)[-1] in lora.MLP
    parts = name.split(".")
    layer_idx = 0
    for p in parts:
        if p.isdigit():
            layer_idx = int(p)
            break
    t1 = max(1, n_layers // 3)
    t2 = max(t1 + 1, (2 * n_layers) // 3)
    bucket = 0 if layer_idx < t1 else (1 if layer_idx < t2 else 2)
    return bucket * 2 + (1 if is_mlp else 0)


def model_geometry_features(target: LoadedTarget) -> torch.Tensor:
    """4 explicit model-geometry features: log10(n_params)/9, hidden_dim/1024, n_layers/32, is_qwen_family."""
    cfg = target.model.config
    log_params = math.log10(max(target.n_params, 1000)) / 9.0
    hidden_dim = float(getattr(cfg, "hidden_size", 576)) / 1024.0
    n_layers = float(get_num_layers(target)) / 32.0
    is_qwen = 1.0 if ("qwen" in target.hf_id.lower() or "qwen" in target.name.lower()) else 0.0
    return torch.tensor([log_params, hidden_dim, n_layers, is_qwen], dtype=torch.float32)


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
    n_layers = get_num_layers(target)
    lora.configure(handles, rank, float(rank) * 2.0, "all", seed)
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
    group_b_norms: list[list[float]] = [[] for _ in range(6)]
    with torch.no_grad():
        for name, h in handles.items():
            if not h.active:
                continue
            gB = h.B.grad[:, :rank].detach().clone() if h.B.grad is not None else torch.zeros_like(h.B[:, :rank])
            nrm = float(gB.norm().item())
            group_b_norms[_layer_group(name, n_layers)].append(nrm)
            gB_unit = -gB / (nrm + 1e-6)
            gB_map[name] = gB_unit.to(dtype=torch.bfloat16).cpu()
            A0_map[name] = h.A[:rank].detach().to(dtype=torch.bfloat16).cpu().clone()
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
    group_a_norms: list[list[float]] = [[] for _ in range(6)]
    with torch.no_grad():
        for name, h in handles.items():
            if not h.active:
                continue
            gA = h.A.grad[:rank].detach().clone() if h.A.grad is not None else torch.zeros_like(h.A[:rank])
            nrm = float(gA.norm().item())
            group_a_norms[_layer_group(name, n_layers)].append(nrm)
            gA_map[name] = (-gA / (nrm + 1e-6)).to(dtype=torch.bfloat16).cpu()
            if h.A.grad is not None:
                h.A.grad.zero_()
            if h.B.grad is not None:
                h.B.grad.zero_()

    lora.disable(handles)
    norm_feats = [
        math.log1p(sum(v) / max(len(v), 1)) for v in group_b_norms
    ] + [
        math.log1p(sum(v) / max(len(v), 1)) for v in group_a_norms
    ]
    return {
        "rank": rank,
        "n_layers": n_layers,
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
    n_layers = int(sketch["n_layers"])
    b_scales = torch.sigmoid(code[:6]) * 0.30
    a_scales = torch.sigmoid(code[6:12]) * 0.15
    with torch.no_grad():
        for name, h in target.handles.items():
            if name not in sketch["A0"]:
                h.active, h.r, h.scale = False, 0, 0.0
                continue
            grp = _layer_group(name, n_layers)
            bs = float(b_scales[grp].item())
            as_ = float(a_scales[grp].item())
            h.A.zero_()
            h.B.zero_()
            A_new = sketch["A0"][name].float() + as_ * sketch["gA"][name].float()
            B_new = bs * sketch["gB"][name].float()
            h.A[:rank].copy_(A_new.to(h.A.device, dtype=h.A.dtype))
            h.B[:, :rank].copy_(B_new.to(h.B.device, dtype=h.B.dtype))
            h.r = rank
            h.scale = 2.0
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
        loss = _loss(
            model, backbone, head,
            src.ids.index_select(0, bi)[:, :L],
            src.mask.index_select(0, bi)[:, :L],
            src.labels.index_select(0, bi)[:, :L],
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if step == 0 or step == steps - 1:
            losses.append(round(float(loss.detach().item()), 4))
    return {"loss_first": losses[0], "loss_last": losses[-1]}


@torch.no_grad()
def eval_nll(target: LoadedTarget, pool: mm_data.EncodedPool, dev) -> float:
    model, tok = target.model, target.tok
    model.eval()
    idxs = list(range(len(pool.lengths)))
    src = mm_data.to_device(pool, idxs, tok.pad_token_id, dev)
    L = max(src.lengths)
    backbone = getattr(model, "model", None)
    head = model.get_output_embeddings()
    return float(_loss(model, backbone, head, src.ids[:, :L], src.mask[:, :L], src.labels[:, :L]).item())


class Level1ArmBHypernet(nn.Module):
    """Multi-architecture black-box RL Gaussian hypernetwork synthesizing LoRA adapters."""

    CODE_DIM = 12

    def __init__(self, context_dim: int = 32, hidden_dim: int = 64, name: str = "rl_l1_arm_b_multimodel"):
        super().__init__()
        self.name = name
        self.backbone = LoRABackboneMLP(context_dim, hidden_dim, r_max=8)
        self.mean_head = nn.Linear(hidden_dim, self.CODE_DIM)
        self.log_std = nn.Parameter(torch.full((self.CODE_DIM,), -0.5))
        nn.init.normal_(self.mean_head.weight, std=0.05)
        nn.init.constant_(self.mean_head.bias, -1.5)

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


def plot_g4_comparison(summary: dict[str, Any], out_dir: str) -> tuple[str, str]:
    groups = [
        ("smollm2-135m", "SmolLM2-135M\n(seen, 24 tasks)"),
        ("qwen3-0.6b", "Qwen3-0.6B-Base\n(seen, 24 tasks)"),
        ("smollm2-360m", "SmolLM2-360M\n(unseen, 24 tasks)"),
        ("overall", "All 72 Pairs"),
    ]
    x = np.arange(len(groups))
    width = 0.80 / len(METHOD_META)
    fig, ax = plt.subplots(figsize=(10.6, 4.7), constrained_layout=True)
    for i, (m_key, m_lbl, col) in enumerate(METHOD_META):
        s = summary[m_key]
        vals = [
            s["by_model"]["smollm2-135m"]["mean_reward"],
            s["by_model"]["qwen3-0.6b"]["mean_reward"],
            s["by_model"]["smollm2-360m"]["mean_reward"],
            s["overall_mean_reward"],
        ]
        offset = (i - (len(METHOD_META) - 1) / 2.0) * width
        bars = ax.bar(x + offset, vals, width * 0.9, label=m_lbl, color=col, edgecolor="none")
        for b, v in zip(bars, vals):
            if abs(v) >= 0.04:
                ax.text(
                    b.get_x() + b.get_width() / 2.0,
                    v + (0.015 if v >= 0 else -0.025),
                    f"{v:.2f}",
                    ha="center",
                    va="bottom" if v >= 0 else "top",
                    fontsize=7.2,
                )
    ax.axhline(0.0, color="#666666", linewidth=0.9, linestyle="--")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in groups])
    ax.set_ylim(-0.06, 0.92)
    ax.set_ylabel("Mean held-out exact-match gain  R = Acc(T', τ) − Acc(T, τ)")
    ax.set_title("Experiment G4: Multi-Architecture RL Arm B LoRA Weight Synthesis (72 Held-Out Pairs)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, frameon=False, fontsize=8.8)
    qualia.style(fig)

    svg_path = os.path.join(out_dir, "fig_g4_multimodel_arm_b.svg")
    png_path = os.path.join(out_dir, "fig_g4_multimodel_arm_b.png")
    qualia.save_figure(fig, svg_path)
    fig.savefig(png_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return svg_path, png_path


async def record_g4_tables(summary: dict, paired: dict) -> dict[str, str]:
    tbl = qualia.table(
        "g4-multimodel-arm-b",
        title="Experiment G4 multi-architecture RL Arm B LoRA weight synthesis (72 pairs)",
        replace_own=True,
    )
    recs, rids = [], []
    for m_key, m_lbl, _ in METHOD_META:
        s = summary[m_key]
        bm = s["by_model"]
        recs.append({
            "method": m_key,
            "label": m_lbl,
            "overall_reward": float(s["overall_mean_reward"]),
            "smollm2_135m": float(bm["smollm2-135m"]["mean_reward"]),
            "smollm2_360m_unseen": float(bm["smollm2-360m"]["mean_reward"]),
            "qwen3_06b": float(bm["qwen3-0.6b"]["mean_reward"]),
            "mean_nll_drop": float(s["mean_nll_drop"]),
        })
        rids.append(f"g4:{m_key}")
    r1 = await tbl.write(recs, row_ids=rids)
    await tbl.flush()

    ptbl = qualia.table(
        "g4-multimodel-arm-b-paired",
        title="Experiment G4 multi-architecture RL Arm B paired statistical tests",
        replace_own=True,
    )
    precs, prids = [], []
    for k, v in paired.items():
        precs.append({"comparison": k, **{kk: float(vv) for kk, vv in v.items()}})
        prids.append(f"g4p:{k}")
    r2 = await ptbl.write(precs, row_ids=prids)
    await ptbl.flush()
    return {"comparison_table_id": r1.get("table_id", ""), "paired_table_id": r2.get("table_id", "")}


def main():
    setup_runtime()
    with open("batches/level1_g1_deep.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    out_dir = "results/g4_multimodel_arm_b"
    os.makedirs(out_dir, exist_ok=True)
    dev = get_device()
    seed = 42
    rng = random.Random(seed)
    torch.manual_seed(seed)
    t0 = time.perf_counter()
    print(f"Starting G4 Multi-Arch Arm B on {env_report()}", flush=True)

    seen_tids = list(cfg["tasks"]["seen"])
    unseen_tids = list(cfg["tasks"]["unseen"])
    all_tids = seen_tids + unseen_tids
    dcfg = cfg["data"]
    tasks: dict[str, Task] = {
        tid: build_task(tid, dcfg["train_pool"], dcfg["dev_n"], dcfg["test_n"], dcfg["seed"])
        for tid in all_tids
    }

    # Load BOTH training target families simultaneously (135M + Qwen3-0.6B-Base fit easily in 23GB L4 VRAM)
    train_models = ("smollm2-135m", "qwen3-0.6b")
    targets: dict[str, LoadedTarget] = {}
    pools_tr: dict[tuple[str, str], mm_data.EncodedPool] = {}
    pools_dv: dict[tuple[str, str], mm_data.EncodedPool] = {}
    base_dev_acc: dict[tuple[str, str], float] = {}
    base_dev_nll: dict[tuple[str, str], float] = {}
    train_sketches: dict[tuple[str, str], dict[str, Any]] = {}
    train_contexts: dict[tuple[str, str], torch.Tensor] = {}

    for mname in train_models:
        tgt = LoadedTarget(mname, cfg["targets"][mname]["hf"], recipes.R_MAX)
        targets[mname] = tgt
        geom = model_geometry_features(tgt)
        lora.disable(tgt.handles)
        for tid in tqdm(seen_tids, desc=f"G4-TrainSketch-{mname}"):
            task = tasks[tid]
            p_tr = mm_data.encode(tgt.tok, task, task.train)
            p_dv = mm_data.encode(tgt.tok, task, task.dev)
            pools_tr[(mname, tid)] = p_tr
            pools_dv[(mname, tid)] = p_dv
            lora.disable(tgt.handles)
            b_acc, _ = lm_evaluate(tgt, task, task.dev, 64, 32, dev)
            b_nll = eval_nll(tgt, p_dv, dev)
            base_dev_acc[(mname, tid)] = b_acc
            base_dev_nll[(mname, tid)] = b_nll
            t_feat = extract_lm_task_features(tgt, task.view())
            sk = compute_train_gradient_sketch(tgt, p_tr, rank=8, seed=seed, dev=dev, n_sketch=48)
            train_sketches[(mname, tid)] = sk
            train_contexts[(mname, tid)] = torch.cat([t_feat, sk["norm_feats"], geom], dim=0)

    # Verify 32-dim context
    sample_ctx = next(iter(train_contexts.values()))
    assert sample_ctx.shape == (32,), f"Expected 32-dim context, got {sample_ctx.shape}"
    print(f"Precomputed {len(train_contexts)} training sketches (context_dim={sample_ctx.shape[0]}) in {time.perf_counter()-t0:.1f}s", flush=True)

    # Train Level1ArmBHypernet via black-box GRPO jointly across SmolLM2-135M + Qwen3-0.6B-Base
    policy = Level1ArmBHypernet(context_dim=32, hidden_dim=64, name="rl_l1_arm_b_multimodel")
    opt = torch.optim.Adam(policy.parameters(), lr=6e-3)
    history = []

    for it in tqdm(range(1, 41), desc="G4-MultiArch-GRPO"):
        policy.train()
        # Mix BOTH model families in every single iteration (alternating 2+1 and 1+2 -> exact 50/50 balance over 40 iters)
        if it % 2 == 1:
            batch_pairs = [("smollm2-135m", tid) for tid in rng.sample(seen_tids, k=2)] + [
                ("qwen3-0.6b", rng.choice(seen_tids))
            ]
        else:
            batch_pairs = [("smollm2-135m", rng.choice(seen_tids))] + [
                ("qwen3-0.6b", tid) for tid in rng.sample(seen_tids, k=2)
            ]

        pg_losses, ent_terms, iter_rews, iter_accs = [], [], [], []
        by_m_accs: dict[str, list[float]] = {"smollm2-135m": [], "qwen3-0.6b": []}

        for mname, tid in batch_pairs:
            tgt = targets[mname]
            ctx = train_contexts[(mname, tid)]
            sk = train_sketches[(mname, tid)]
            p_dv = pools_dv[(mname, tid)]
            task = tasks[tid]
            lps, ents, rews = [], [], []

            for _ in range(6):
                code, lp, ent = policy.sample_code(ctx, deterministic=False)
                apply_synthesized_lora(tgt, sk, code)
                acc_d, _ = lm_evaluate(tgt, task, task.dev, 64, 32, dev)
                nll_d = eval_nll(tgt, p_dv, dev)
                nll_gain = max(-0.5, min(2.0, base_dev_nll[(mname, tid)] - nll_d))
                em_gain = float(acc_d - base_dev_acc[(mname, tid)])
                r_val = em_gain + 0.15 * nll_gain
                lps.append(lp)
                ents.append(ent)
                rews.append(r_val)
                iter_accs.append(em_gain)
                by_m_accs[mname].append(em_gain)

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

        rec_h = {
            "iter": it,
            "mean_shaped_reward": round(statistics.mean(iter_rews), 4),
            "mean_dev_em_gain": round(statistics.mean(iter_accs), 4),
            "smollm2_135m_em_gain": round(statistics.mean(by_m_accs["smollm2-135m"]), 4),
            "qwen3_06b_em_gain": round(statistics.mean(by_m_accs["qwen3-0.6b"]), 4),
        }
        history.append(rec_h)
        if it % 5 == 0 or it == 1:
            print(
                f"  [Iter {it:02d}/40] shaped={rec_h['mean_shaped_reward']:+.4f} "
                f"em_all={rec_h['mean_dev_em_gain']:+.4f} "
                f"135m={rec_h['smollm2_135m_em_gain']:+.4f} "
                f"qwen={rec_h['qwen3_06b_em_gain']:+.4f}",
                flush=True,
            )

    ckpt_path = os.path.join(out_dir, "rl_arm_b_multimodel.pt")
    torch.save(
        {"state_dict": policy.state_dict(), "context_dim": 32, "hidden_dim": 64, "history": history},
        ckpt_path,
    )
    policy.eval()

    # Free training targets/sketches before full 3-model x 24-task evaluation
    for tgt in targets.values():
        lora.disable(tgt.handles)
    del targets, pools_tr, pools_dv, train_sketches, train_contexts
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # Held-out test evaluation across ALL 3 target models x ALL 24 tasks = 72 pairs
    eval_models = ("smollm2-135m", "qwen3-0.6b", "smollm2-360m")
    eval_rows = []
    learned_scales_diag: dict[str, dict[str, list[float]]] = {
        m: {"b_mean": [], "a_mean": []} for m in eval_models
    }

    for mname in eval_models:
        tgt = LoadedTarget(mname, cfg["targets"][mname]["hf"], recipes.R_MAX)
        geom = model_geometry_features(tgt)
        p_tr_map = {tid: mm_data.encode(tgt.tok, tasks[tid], tasks[tid].train) for tid in all_tids}
        p_te_map = {tid: mm_data.encode(tgt.tok, tasks[tid], tasks[tid].test) for tid in all_tids}

        for tid in tqdm(all_tids, desc=f"G4-Eval-{mname}"):
            task = tasks[tid]
            split_tag = "unseen" if tid in unseen_tids else "seen"
            gkey = f"{mname}|{split_tag}"
            lora.disable(tgt.handles)
            b_acc, _ = lm_evaluate(tgt, task, task.test, 64, 32, dev)
            b_nll = eval_nll(tgt, p_te_map[tid], dev)
            t_feat = extract_lm_task_features(tgt, task.view())
            sk = compute_train_gradient_sketch(tgt, p_tr_map[tid], rank=8, seed=seed, dev=dev, n_sketch=48)
            ctx = torch.cat([t_feat, sk["norm_feats"], geom], dim=0)

            # 1. Random Arm B (0 steps)
            apply_level1_arm_b_lora_delta(tgt, rank=8, scale=0.5, seed=seed + hash(tid) % 1000, modules="all")
            acc, _ = lm_evaluate(tgt, task, task.test, 64, 32, dev)
            nll = eval_nll(tgt, p_te_map[tid], dev)
            eval_rows.append({
                "method": "random_arm_b", "target": mname, "task": tid, "split": split_tag,
                "group": gkey, "base_acc": b_acc, "new_acc": acc,
                "reward": acc - b_acc, "nll_drop": b_nll - nll,
            })

            # 2. Naive 1-step unlearned LoRA
            apply_synthesized_lora(tgt, sk, torch.full((12,), -2.2))
            acc, _ = lm_evaluate(tgt, task, task.test, 64, 32, dev)
            nll = eval_nll(tgt, p_te_map[tid], dev)
            eval_rows.append({
                "method": "naive_1step_lora", "target": mname, "task": tid, "split": split_tag,
                "group": gkey, "base_acc": b_acc, "new_acc": acc,
                "reward": acc - b_acc, "nll_drop": b_nll - nll,
            })

            # 3. Multi-Arch RL Arm B Hypernet (zero-shot, 0 steps)
            with torch.no_grad():
                code_rl, _, _ = policy.sample_code(ctx, deterministic=True)
            learned_scales_diag[mname]["b_mean"].append(float((torch.sigmoid(code_rl[:6]) * 0.30).mean().item()))
            learned_scales_diag[mname]["a_mean"].append(float((torch.sigmoid(code_rl[6:12]) * 0.15).mean().item()))
            apply_synthesized_lora(tgt, sk, code_rl)
            acc, _ = lm_evaluate(tgt, task, task.test, 64, 32, dev)
            nll = eval_nll(tgt, p_te_map[tid], dev)
            eval_rows.append({
                "method": "rl_arm_b_multimodel_zeroshot", "target": mname, "task": tid, "split": split_tag,
                "group": gkey, "base_acc": b_acc, "new_acc": acc,
                "reward": acc - b_acc, "nll_drop": b_nll - nll,
            })

            # 4. Multi-Arch RL Arm B + 20 AdamW warm-start steps
            warm_finetune_from_current_lora(tgt, p_tr_map[tid], steps=20, lr=5e-4, seed=seed, dev=dev)
            acc, _ = lm_evaluate(tgt, task, task.test, 64, 32, dev)
            nll = eval_nll(tgt, p_te_map[tid], dev)
            eval_rows.append({
                "method": "rl_arm_b_multimodel_warm20", "target": mname, "task": tid, "split": split_tag,
                "group": gkey, "base_acc": b_acc, "new_acc": acc,
                "reward": acc - b_acc, "nll_drop": b_nll - nll,
            })

            # 5. Cold-start Conventional LoRA (20 steps)
            rec20 = dict(
                recipes.DEFAULT, steps=20, lr=5e-4, rank=8, alpha_ratio=2.0,
                modules="all", n_train=256, batch_size=16, weight_decay=0.01,
            )
            lm_train(tgt, p_tr_map[tid], rec20, seed=seed, budget_mult=1.0, time_cap_s=30.0, device=dev)
            acc, _ = lm_evaluate(tgt, task, task.test, 64, 32, dev)
            nll = eval_nll(tgt, p_te_map[tid], dev)
            eval_rows.append({
                "method": "cold_lora_20", "target": mname, "task": tid, "split": split_tag,
                "group": gkey, "base_acc": b_acc, "new_acc": acc,
                "reward": acc - b_acc, "nll_drop": b_nll - nll,
            })

        lora.disable(tgt.handles)
        del tgt, p_tr_map, p_te_map
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    # Aggregate summary
    groups = sorted({r["group"] for r in eval_rows})
    summary: dict[str, Any] = {}
    for m_key, _, _ in METHOD_META:
        mr = [r for r in eval_rows if r["method"] == m_key]
        by_model = {}
        for mname in eval_models:
            sub = [x for x in mr if x["target"] == mname]
            by_model[mname] = {
                "mean_reward": round(statistics.mean([x["reward"] for x in sub]), 4),
                "seen_mean_reward": round(statistics.mean([x["reward"] for x in sub if x["split"] == "seen"]), 4),
                "unseen_mean_reward": round(statistics.mean([x["reward"] for x in sub if x["split"] == "unseen"]), 4),
                "mean_nll_drop": round(statistics.mean([x["nll_drop"] for x in sub]), 4),
            }
        bg = {
            g: {"mean_reward": round(statistics.mean([x["reward"] for x in mr if x["group"] == g]), 4)}
            for g in groups
        }
        summary[m_key] = {
            "overall_mean_reward": round(statistics.mean([x["reward"] for x in mr]), 4),
            "seen_mean_reward": round(statistics.mean([x["reward"] for x in mr if x["split"] == "seen"]), 4),
            "unseen_mean_reward": round(statistics.mean([x["reward"] for x in mr if x["split"] == "unseen"]), 4),
            "overall_mean_new_acc": round(statistics.mean([x["new_acc"] for x in mr]), 4),
            "mean_nll_drop": round(statistics.mean([x["nll_drop"] for x in mr]), 4),
            "by_model": by_model,
            "by_group": bg,
        }

    # Paired statistical tests (overall 72 pairs + per-model 24 pairs)
    by_m = {
        m: {(r["target"], r["task"]): r["reward"] for r in eval_rows if r["method"] == m}
        for m, _, _ in METHOD_META
    }
    all_keys = sorted(by_m["rl_arm_b_multimodel_zeroshot"].keys())
    paired: dict[str, dict[str, float]] = {}

    def _run_pair(label: str, a: str, b: str, keys_sub: list[tuple[str, str]]):
        xa = np.array([by_m[a][k] for k in keys_sub])
        xb = np.array([by_m[b][k] for k in keys_sub])
        diff = xa - xb
        _, p_t = stats.ttest_rel(xa, xb)
        try:
            _, p_w = stats.wilcoxon(diff)
        except ValueError:
            p_w = 1.0
        paired[label] = {
            "n_pairs": len(keys_sub),
            "mean_diff": round(float(diff.mean()), 4),
            "win_rate": round(float((diff > 0).mean()), 4),
            "p_ttest": round(float(p_t), 6) if np.isfinite(p_t) else 1.0,
            "p_wilcoxon": round(float(p_w), 6),
        }

    for a, b in [
        ("rl_arm_b_multimodel_zeroshot", "random_arm_b"),
        ("rl_arm_b_multimodel_zeroshot", "naive_1step_lora"),
        ("rl_arm_b_multimodel_warm20", "cold_lora_20"),
    ]:
        _run_pair(f"{a}_vs_{b}", a, b, all_keys)

    for mname in eval_models:
        mkeys = [k for k in all_keys if k[0] == mname]
        _run_pair(
            f"zeroshot_vs_naive_{mname}",
            "rl_arm_b_multimodel_zeroshot",
            "naive_1step_lora",
            mkeys,
        )
        _run_pair(
            f"warm20_vs_cold20_{mname}",
            "rl_arm_b_multimodel_warm20",
            "cold_lora_20",
            mkeys,
        )

    scale_summary = {
        m: {
            "mean_b_scale": round(statistics.mean(d["b_mean"]), 4),
            "mean_a_scale": round(statistics.mean(d["a_mean"]), 4),
        }
        for m, d in learned_scales_diag.items()
    }

    with open(os.path.join(out_dir, "eval_rows.jsonl"), "w", encoding="utf-8") as f:
        for r in eval_rows:
            f.write(json.dumps(r) + "\n")

    svg, png = plot_g4_comparison(summary, out_dir)
    table_ids = asyncio.run(record_g4_tables(summary, paired))

    report = {
        "name": "g4_multimodel_arm_b",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "n_pairs": len(all_keys),
        "checkpoint": ckpt_path,
        "history": history,
        "learned_scales_by_model": scale_summary,
        "summary": summary,
        "paired_tests": paired,
        "table_ids": table_ids,
        "figures": [svg, png],
    }
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n=== EXPERIMENT G4: MULTI-ARCH RL ARM B (72 HELD-OUT PAIRS) ===", flush=True)
    print(f"Elapsed: {report['elapsed_s']}s | Tables: {table_ids}", flush=True)
    print(f"Learned mean scales by model: {scale_summary}", flush=True)
    for m_key, m_lbl, _ in METHOD_META:
        s = summary[m_key]
        bm = s["by_model"]
        print(
            f"  {m_lbl:32s} | all72={s['overall_mean_reward']:+.4f} "
            f"| 135M={bm['smollm2-135m']['mean_reward']:+.4f} "
            f"| Qwen3={bm['qwen3-0.6b']['mean_reward']:+.4f} "
            f"| 360M(unseen)={bm['smollm2-360m']['mean_reward']:+.4f} "
            f"| nll={s['mean_nll_drop']:+.4f}",
            flush=True,
        )
    for k, v in paired.items():
        print(
            f"  {k:48s} | n={int(v['n_pairs']):2d} diff={v['mean_diff']:+.4f} "
            f"win={v['win_rate']:.1%} p_t={v['p_ttest']:.5f} p_w={v['p_wilcoxon']:.5f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
