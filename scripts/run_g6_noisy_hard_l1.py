"""Experiment G6: Hard/Noisy-Data Level 1 Stress Test (Breaking Exact-Match Ceiling Saturation).

Constructs a realistic noisy/scarce LLM regime across 12 tasks (8 seen, 4 unseen) on
`SmolLM2-135M` (seen) and `SmolLM2-360M` (unseen) = 24 held-out (model, task) pairs:
  - Half the tasks (4 seen, 2 unseen) have 25% corrupted/mislabeled training outputs
    (random wrong answer from another example in the same task) and small `n_train=96`.
  - Half the tasks (4 seen, 2 unseen) are clean with `n_train=256`.
  - Dev (`dev_n=32`) and Test (`test_n=64`) splits remain 100% clean.

Augments the Arm A context with train-only corruption diagnostics (base-model per-example
NLL dispersion / high-loss tail ratio on `TaskView.train`, strictly zero dev/test leakage)
and extends the Arm A action space with per-example high-loss trimming `loss_trim_frac`
in `[0.0, 0.2, 0.3]`.

Trains `NoisyArmAPolicy` via GRPO (30 iterations, 3 tasks/iter, group size 4) on
`SmolLM2-135M` x 8 seen tasks (dev reward only) and evaluates all 24 held-out test pairs
comparing:
  1. random_arm_a
  2. conventional_lora
  3. heuristic_arm_a
  4. rl_noisy_arm_a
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
import torch.nn.functional as F
from tqdm import tqdm

import qualia
from qualia import colors

from mm import data as mm_data
from mm import lora, recipes
from mm.evaluate import evaluate as lm_evaluate
from mm.executors.recipe_lora import _lr_lambda
from mm.framework.arms import LoRABackboneMLP
from mm.framework.level1_llm import extract_lm_task_features
from mm.hw import env_report, get_device, setup_runtime
from mm.targets import LoadedTarget
from mm.tasks.suite import Example, Task, build_task

SEEN_TASKS = [
    "alg/reverse_word",
    "alg/count_char",
    "fmt/kv_to_json",
    "fmt/snake_to_camel",
    "cls/sentiment",
    "cls/parity",
    "ext/email",
    "ext/order_id",
]
UNSEEN_TASKS = [
    "math/add",
    "math/mod",
    "tool/timer",
    "tool/weather",
]
ALL_TASKS = SEEN_TASKS + UNSEEN_TASKS

# Balanced 50/50 noisy vs clean split across seen (4/4) and unseen (2/2) and across families
NOISY_TASKS = {
    "alg/reverse_word",
    "fmt/kv_to_json",
    "cls/sentiment",
    "ext/email",
    "math/add",
    "tool/timer",
}

TARGETS = {
    "smollm2-135m": "HuggingFaceTB/SmolLM2-135M",
    "smollm2-360m": "HuggingFaceTB/SmolLM2-360M",
}

G6_SPACE: dict[str, list[Any]] = {
    "loss_trim_frac": [0.0, 0.2, 0.3],
    "lr": [1e-4, 3e-4, 8e-4, 2e-3],
    "steps": [30, 60, 120],
    "rank": [4, 8, 16],
    "weight_decay": [0.0, 0.01, 0.05],
    "modules": ["attn", "mlp", "all"],
    "selection": ["random", "short", "long"],
}
G6_KEYS = list(G6_SPACE.keys())

METHOD_META = [
    ("random_arm_a", "Random Arm A", colors.theme_gray),
    ("conventional_lora", "Conventional LoRA", colors.theme_orange),
    ("heuristic_arm_a", "Heuristic Arm A", colors.theme_purple),
    ("rl_noisy_arm_a", "RL Noisy-Aware Arm A", colors.theme_blue),
]


def build_noisy_hard_task(tid: str, seed: int = 42) -> tuple[Task, dict[str, Any]]:
    """Build task with 25% corrupted train outputs + n_train=96 for NOISY_TASKS, or clean n_train=256."""
    base = build_task(tid, train_pool=256, dev_n=32, test_n=64, seed=seed)
    is_noisy = tid in NOISY_TASKS
    if not is_noisy:
        clean_task = Task(
            id=base.id,
            family=base.family,
            instruction=base.instruction,
            train=list(base.train[:256]),
            dev=list(base.dev),
            test=list(base.test),
        )
        return clean_task, {"is_noisy": False, "n_train": len(clean_task.train), "corrupt_frac": 0.0}

    rng = random.Random(seed + sum(ord(c) for c in tid) * 13)
    raw_train = list(base.train[:96])
    all_ys = [e.y for e in base.train]
    n_corrupt = int(round(0.25 * len(raw_train)))
    corrupt_idxs = set(rng.sample(range(len(raw_train)), k=n_corrupt))
    new_train = []
    actual_corrupt = 0
    for i, ex in enumerate(raw_train):
        if i in corrupt_idxs:
            wrong_ys = [y for y in all_ys if y != ex.y]
            if wrong_ys:
                new_train.append(Example(x=ex.x, y=rng.choice(wrong_ys)))
                actual_corrupt += 1
            else:
                new_train.append(ex)
        else:
            new_train.append(ex)

    noisy_task = Task(
        id=base.id,
        family=base.family,
        instruction=base.instruction,
        train=new_train,
        dev=list(base.dev),   # 100% clean
        test=list(base.test),  # 100% clean
    )
    return noisy_task, {
        "is_noisy": True,
        "n_train": len(noisy_task.train),
        "corrupt_frac": round(actual_corrupt / max(len(noisy_task.train), 1), 4),
    }


def _per_example_nll(model, backbone, head, ids, mask, labels) -> torch.Tensor:
    """Compute per-example mean cross-entropy loss over answer tokens (shape: [B])."""
    tgt = labels[:, 1:]
    sel = tgt != -100
    if backbone is not None:
        h = backbone(input_ids=ids, attention_mask=mask).last_hidden_state
        logits_sel = head(h[:, :-1][sel]).float()
    else:
        logits_sel = model(input_ids=ids, attention_mask=mask).logits[:, :-1][sel].float()
    tok_loss = F.cross_entropy(logits_sel, tgt[sel], reduction="none")
    counts = sel.sum(dim=1)
    B = ids.shape[0]
    row_ids = torch.arange(B, device=ids.device).repeat_interleave(counts)
    sums = torch.zeros(B, device=ids.device, dtype=tok_loss.dtype)
    sums.scatter_add_(0, row_ids, tok_loss)
    return sums / counts.clamp(min=1).to(tok_loss.dtype)


@torch.no_grad()
def extract_train_corruption_features(
    target: LoadedTarget,
    pool_tr: mm_data.EncodedPool,
    dev,
    max_probe: int = 96,
) -> torch.Tensor:
    """Compute 6 train-only corruption diagnostics from base-model NLL on TaskView.train (zero dev/test leakage)."""
    model, tok = target.model, target.tok
    lora.disable(target.handles)
    model.eval()
    n_total = len(pool_tr.lengths)
    idxs = list(range(min(max_probe, n_total)))
    backbone = getattr(model, "model", None)
    head = model.get_output_embeddings()

    all_losses: list[float] = []
    bs = 16
    for s in range(0, len(idxs), bs):
        chunk = idxs[s: s + bs]
        src = mm_data.to_device(pool_tr, chunk, tok.pad_token_id, dev)
        L = max(src.lengths)
        ex_l = _per_example_nll(model, backbone, head, src.ids[:, :L], src.mask[:, :L], src.labels[:, :L])
        all_losses.extend(ex_l.detach().cpu().tolist())

    arr = np.array(all_losses, dtype=np.float64)
    mean_nll = float(arr.mean())
    std_nll = float(arr.std())
    p25, p50, p75, p90 = [float(x) for x in np.percentile(arr, [25, 50, 75, 90])]
    iqr = max(p75 - p25, 1e-4)
    tail_ratio = min(5.0, (p90 - p50) / (p50 + 0.25))
    outlier_frac = float((arr > (p50 + 1.5 * iqr)).mean())
    n_train_norm = float(n_total) / 256.0
    feats = [
        mean_nll / 5.0,
        std_nll / 3.0,
        tail_ratio / 2.0,
        outlier_frac,
        iqr / 3.0,
        n_train_norm,
    ]
    return torch.tensor(feats, dtype=torch.float32)


def train_with_loss_trim(
    target: LoadedTarget,
    pool: mm_data.EncodedPool,
    recipe: dict[str, Any],
    seed: int,
    budget_mult: float,
    time_cap_s: float,
    device,
) -> dict[str, Any]:
    """LoRA training executor supporting per-example high-loss trimming (`loss_trim_frac`)."""
    model, handles, tok = target.model, target.handles, target.tok
    torch.manual_seed(seed)
    params = lora.configure(
        handles,
        recipe["rank"],
        recipe["rank"] * recipe["alpha_ratio"],
        recipe["modules"],
        seed,
    )
    n_avail = len(pool.lengths)
    n_use = min(int(recipe.get("n_train", n_avail)), n_avail)
    idxs = mm_data.select(pool, n_use, recipe["selection"], seed)
    src = mm_data.to_device(pool, idxs, tok.pad_token_id, device)
    steps = max(1, int(round(recipe["steps"] * budget_mult)))
    bs = min(int(recipe["batch_size"]), len(idxs))
    trim_frac = float(recipe.get("loss_trim_frac", 0.0))
    trim_warmup = max(3, int(0.10 * steps))

    fused = {"fused": True} if device.type == "cuda" else {}
    opt = torch.optim.AdamW(params, lr=recipe["lr"], weight_decay=recipe["weight_decay"], **fused)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, _lr_lambda(steps, int(steps * recipe.get("warmup_frac", 0.05)), recipe.get("schedule", "cosine"))
    )
    backbone = getattr(model, "model", None)
    head = model.get_output_embeddings()

    g = torch.Generator().manual_seed(seed)
    order, ptr = torch.randperm(len(idxs), generator=g).tolist(), 0
    losses, t0, step = [], time.perf_counter(), 0

    for step in range(steps):
        if ptr + bs > len(order):
            order, ptr = torch.randperm(len(idxs), generator=g).tolist(), 0
        b = order[ptr: ptr + bs]
        ptr += bs
        L = max(src.lengths[j] for j in b)
        bi = torch.tensor(b, device=device)
        ex_losses = _per_example_nll(
            model, backbone, head,
            src.ids.index_select(0, bi)[:, :L],
            src.mask.index_select(0, bi)[:, :L],
            src.labels.index_select(0, bi)[:, :L],
        )
        if trim_frac > 0.0 and step >= trim_warmup and ex_losses.numel() > 2:
            k_keep = max(1, int(round(ex_losses.numel() * (1.0 - trim_frac))))
            loss = torch.topk(ex_losses, k=k_keep, largest=False).values.mean()
        else:
            loss = ex_losses.mean()

        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        if step % 25 == 0 or step == steps - 1:
            losses.append(round(float(loss.detach().item()), 4))
            if time.perf_counter() - t0 > time_cap_s:
                break

    if device.type == "cuda":
        torch.cuda.synchronize()
    return {
        "steps_planned": steps,
        "steps_done": step + 1,
        "loss_first": losses[0],
        "loss_last": losses[-1],
        "loss_trim_frac": trim_frac,
    }


class NoisyArmAPolicy(nn.Module):
    """RL Model-Maker (Arm A) with train-only corruption diagnostics and loss-trimming action."""

    def __init__(self, context_dim: int = 22, hidden_dim: int = 64, name: str = "rl_noisy_arm_a"):
        super().__init__()
        self.name = name
        self.backbone = LoRABackboneMLP(context_dim, hidden_dim, r_max=8)
        self.heads = nn.ModuleDict(
            {f"h_{k}": nn.Linear(hidden_dim, len(vals)) for k, vals in G6_SPACE.items()}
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
        lp = torch.zeros((), dtype=torch.float32)
        ent = torch.zeros((), dtype=torch.float32)
        for k in G6_KEYS:
            dist = torch.distributions.Categorical(logits=self.heads[f"h_{k}"](h).squeeze(0))
            idx = dist.probs.argmax() if deterministic else dist.sample()
            rec[k] = G6_SPACE[k][int(idx.item())]
            lp = lp + dist.log_prob(idx)
            ent = ent + dist.entropy()
        return rec, lp, ent


def sample_random_g6(rng: random.Random) -> dict[str, Any]:
    rec = dict(recipes.DEFAULT)
    rec["alpha_ratio"] = 2.0
    rec["schedule"] = "cosine"
    rec["batch_size"] = 16
    rec["n_train"] = 256
    rec["warmup_frac"] = 0.05
    for k in G6_KEYS:
        rec[k] = rng.choice(G6_SPACE[k])
    return rec


def heuristic_g6(task: Task) -> dict[str, Any]:
    """Standard clean-regime domain heuristic (unaware of label noise, loss_trim_frac=0.0)."""
    rec = dict(recipes.DEFAULT)
    rec["warmup_frac"] = 0.05
    rec["n_train"] = 256
    rec["batch_size"] = 16
    rec["steps"] = 120
    rec["rank"] = 16
    rec["alpha_ratio"] = 2.0
    rec["modules"] = "all"
    rec["schedule"] = "cosine"
    rec["weight_decay"] = 0.01
    rec["loss_trim_frac"] = 0.0
    if task.family in ("cls", "ext"):
        rec["lr"] = 3e-4
        rec["selection"] = "random"
    elif task.family in ("fmt", "tool"):
        rec["lr"] = 5e-4
        rec["selection"] = "short"
    else:
        rec["lr"] = 1e-3
        rec["selection"] = "short"
    return rec


def plot_g6_comparison(summary: dict[str, Any], out_dir: str) -> tuple[str, str]:
    buckets = [
        ("noisy_subset_reward", "Noisy Subset\n(25% corrupt, n=96)"),
        ("clean_subset_reward", "Clean Subset\n(0% corrupt, n=256)"),
        ("unseen_reward", "Unseen Tasks\n(math + tool)"),
        ("overall_reward", "All 24 Pairs\n(135M + 360M)"),
    ]
    x = np.arange(len(buckets))
    width = 0.78 / len(METHOD_META)
    fig, ax = plt.subplots(figsize=(10.2, 4.6), constrained_layout=True)
    for i, (m_key, m_lbl, col) in enumerate(METHOD_META):
        vals = [summary[m_key][bk] for bk, _ in buckets]
        offset = (i - (len(METHOD_META) - 1) / 2.0) * width
        bars = ax.bar(x + offset, vals, width * 0.9, label=m_lbl, color=col, edgecolor="none")
        for b, v in zip(bars, vals):
            ax.text(
                b.get_x() + b.get_width() / 2.0,
                v + 0.015,
                f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.8,
            )
    ax.axhline(0.0, color="#666666", linewidth=0.9, linestyle="--")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in buckets])
    ax.set_ylim(0.0, 0.95)
    ax.set_ylabel("Mean held-out exact-match gain  R = Acc(T', τ) − Acc(T, τ)")
    ax.set_title("Experiment G6: Hard/Noisy-Data Level 1 Stress Test (24 Held-Out Pairs)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=4, frameon=False, fontsize=8.8)
    qualia.style(fig)

    svg_path = os.path.join(out_dir, "fig_g6_noisy_l1.svg")
    png_path = os.path.join(out_dir, "fig_g6_noisy_l1.png")
    qualia.save_figure(fig, svg_path)
    fig.savefig(png_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return svg_path, png_path


async def record_g6_tables(summary: dict, paired: dict) -> dict[str, str]:
    tbl = qualia.table(
        "g6-noisy-hard-l1",
        title="Experiment G6 hard/noisy-data Level 1 stress test (24 pairs)",
        replace_own=True,
    )
    recs, rids = [], []
    for m_key, m_lbl, _ in METHOD_META:
        s = summary[m_key]
        recs.append({
            "method": m_key,
            "label": m_lbl,
            "overall_reward": float(s["overall_reward"]),
            "noisy_subset_reward": float(s["noisy_subset_reward"]),
            "clean_subset_reward": float(s["clean_subset_reward"]),
            "unseen_reward": float(s["unseen_reward"]),
        })
        rids.append(f"g6:{m_key}")
    r1 = await tbl.write(recs, row_ids=rids)
    await tbl.flush()

    ptbl = qualia.table(
        "g6-noisy-hard-l1-paired",
        title="Experiment G6 hard/noisy-data Level 1 paired statistical tests",
        replace_own=True,
    )
    precs, prids = [], []
    for k, v in paired.items():
        precs.append({"comparison": k, **{kk: float(vv) for kk, vv in v.items()}})
        prids.append(f"g6p:{k}")
    r2 = await ptbl.write(precs, row_ids=prids)
    await ptbl.flush()
    return {"comparison_table_id": r1.get("table_id", ""), "paired_table_id": r2.get("table_id", "")}


def main():
    setup_runtime()
    out_dir = "results/g6_noisy_hard_l1"
    os.makedirs(out_dir, exist_ok=True)
    dev = get_device()
    seed = 42
    rng = random.Random(seed)
    torch.manual_seed(seed)
    t0 = time.perf_counter()
    print(f"Starting G6 Noisy/Hard L1 RL on {env_report()}", flush=True)

    tasks: dict[str, Task] = {}
    task_meta: dict[str, dict[str, Any]] = {}
    for tid in ALL_TASKS:
        tasks[tid], task_meta[tid] = build_noisy_hard_task(tid, seed=seed)

    # Load SmolLM2-135M for GRPO training on 8 seen tasks (dev reward only!)
    tgt_135 = LoadedTarget("smollm2-135m", TARGETS["smollm2-135m"], recipes.R_MAX)
    pools_tr_135 = {tid: mm_data.encode(tgt_135.tok, tasks[tid], tasks[tid].train) for tid in ALL_TASKS}

    base_dev_135: dict[str, float] = {}
    train_ctxs_135: dict[str, torch.Tensor] = {}
    for tid in tqdm(SEEN_TASKS, desc="G6-TrainCtx-135M"):
        lora.disable(tgt_135.handles)
        base_dev_135[tid], _ = lm_evaluate(tgt_135, tasks[tid], tasks[tid].dev, 64, 32, dev)
        t_feat = extract_lm_task_features(tgt_135, tasks[tid].view())
        c_feat = extract_train_corruption_features(tgt_135, pools_tr_135[tid], dev)
        train_ctxs_135[tid] = torch.cat([t_feat, c_feat], dim=0)

    sample_ctx = next(iter(train_ctxs_135.values()))
    assert sample_ctx.shape == (22,), f"Expected 22-dim context, got {sample_ctx.shape}"

    # Train NoisyArmAPolicy via GRPO (30 iters, 3 tasks/iter, group size 4)
    policy = NoisyArmAPolicy(context_dim=22, hidden_dim=64, name="rl_noisy_arm_a")
    opt = torch.optim.Adam(policy.parameters(), lr=5e-3)
    history = []

    for it in tqdm(range(1, 31), desc="G6-Noisy-GRPO"):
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
                r_val = float(acc_d - base_dev_135[tid])
                lps.append(lp)
                ents.append(ent)
                rews.append(r_val)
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

        rec_h = {"iter": it, "mean_dev_reward": round(statistics.mean(iter_rews), 4)}
        history.append(rec_h)
        if it % 5 == 0 or it == 1:
            print(f"  [G6 Iter {it:02d}/30] mean_dev_R={rec_h['mean_dev_reward']:+.4f}", flush=True)

    ckpt_path = os.path.join(out_dir, "rl_noisy_arm_a.pt")
    torch.save({"state_dict": policy.state_dict(), "context_dim": 22, "history": history}, ckpt_path)
    policy.eval()

    # Evaluate on all 24 held-out (model, task) pairs: SmolLM2-135M + unseen SmolLM2-360M x 12 tasks
    eval_rows = []
    rl_choices_diag = {"noisy_trim_fracs": [], "clean_trim_fracs": [], "noisy_steps": [], "clean_steps": []}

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

        for tid in tqdm(ALL_TASKS, desc=f"G6-Eval-{mname}"):
            task = tasks[tid]
            is_noisy = task_meta[tid]["is_noisy"]
            split_tag = "unseen" if tid in UNSEEN_TASKS else "seen"
            lora.disable(tgt.handles)
            b_acc, _ = lm_evaluate(tgt, task, task.test, 64, 32, dev)
            t_feat = extract_lm_task_features(tgt, task.view())
            c_feat = extract_train_corruption_features(tgt, p_tr_map[tid], dev)
            ctx = torch.cat([t_feat, c_feat], dim=0)

            with torch.no_grad():
                rec_rl, _, _ = policy.sample_recipe(ctx, deterministic=True)
            if is_noisy:
                rl_choices_diag["noisy_trim_fracs"].append(float(rec_rl["loss_trim_frac"]))
                rl_choices_diag["noisy_steps"].append(int(rec_rl["steps"]))
            else:
                rl_choices_diag["clean_trim_fracs"].append(float(rec_rl["loss_trim_frac"]))
                rl_choices_diag["clean_steps"].append(int(rec_rl["steps"]))

            rec_conv = dict(
                recipes.DEFAULT, steps=100, lr=5e-4, rank=8, alpha_ratio=2.0,
                modules="all", n_train=256, batch_size=16, weight_decay=0.01, loss_trim_frac=0.0,
            )
            rec_heur = heuristic_g6(task)
            rec_rand = sample_random_g6(random.Random(seed + hash((mname, tid)) % 10000))

            for m_key, rec in [
                ("random_arm_a", rec_rand),
                ("conventional_lora", rec_conv),
                ("heuristic_arm_a", rec_heur),
                ("rl_noisy_arm_a", rec_rl),
            ]:
                train_with_loss_trim(
                    tgt, p_tr_map[tid], rec, seed=seed, budget_mult=1.0, time_cap_s=45.0, device=dev
                )
                acc, _ = lm_evaluate(tgt, task, task.test, 64, 32, dev)
                eval_rows.append({
                    "method": m_key,
                    "target": mname,
                    "task": tid,
                    "split": split_tag,
                    "is_noisy": is_noisy,
                    "n_train": task_meta[tid]["n_train"],
                    "corrupt_frac": task_meta[tid]["corrupt_frac"],
                    "loss_trim_frac": float(rec.get("loss_trim_frac", 0.0)),
                    "lr": float(rec["lr"]),
                    "steps": int(rec["steps"]),
                    "rank": int(rec["rank"]),
                    "base_acc": b_acc,
                    "new_acc": acc,
                    "reward": acc - b_acc,
                })

        lora.disable(tgt.handles)
        if mname == "smollm2-360m":
            del tgt, p_tr_map
            gc.collect()
            if dev.type == "cuda":
                torch.cuda.empty_cache()

    # Aggregate summary
    summary: dict[str, Any] = {}
    for m_key, _, _ in METHOD_META:
        mr = [r for r in eval_rows if r["method"] == m_key]
        noisy_r = [r for r in mr if r["is_noisy"]]
        clean_r = [r for r in mr if not r["is_noisy"]]
        unseen_r = [r for r in mr if r["split"] == "unseen"]
        m135_r = [r for r in mr if r["target"] == "smollm2-135m"]
        m360_r = [r for r in mr if r["target"] == "smollm2-360m"]
        ceiling_rate = float(sum(1 for r in mr if r["new_acc"] >= 0.999) / max(len(mr), 1))
        summary[m_key] = {
            "overall_reward": round(statistics.mean([x["reward"] for x in mr]), 4),
            "noisy_subset_reward": round(statistics.mean([x["reward"] for x in noisy_r]), 4),
            "clean_subset_reward": round(statistics.mean([x["reward"] for x in clean_r]), 4),
            "unseen_reward": round(statistics.mean([x["reward"] for x in unseen_r]), 4),
            "smollm2_135m_reward": round(statistics.mean([x["reward"] for x in m135_r]), 4),
            "smollm2_360m_reward": round(statistics.mean([x["reward"] for x in m360_r]), 4),
            "overall_new_acc": round(statistics.mean([x["new_acc"] for x in mr]), 4),
            "ceiling_rate": round(ceiling_rate, 4),
        }

    # Paired tests across all 24 pairs and noisy subset (12 pairs)
    by_m = {
        m: {(r["target"], r["task"]): r["reward"] for r in eval_rows if r["method"] == m}
        for m, _, _ in METHOD_META
    }
    all_keys = sorted(by_m["rl_noisy_arm_a"].keys())
    noisy_keys = [k for k in all_keys if k[1] in NOISY_TASKS]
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

    for b in ("random_arm_a", "conventional_lora", "heuristic_arm_a"):
        _run_pair(f"rl_noisy_arm_a_vs_{b}_all24", "rl_noisy_arm_a", b, all_keys)
        _run_pair(f"rl_noisy_arm_a_vs_{b}_noisy12", "rl_noisy_arm_a", b, noisy_keys)

    with open(os.path.join(out_dir, "eval_rows.jsonl"), "w", encoding="utf-8") as f:
        for r in eval_rows:
            f.write(json.dumps(r) + "\n")

    svg, png = plot_g6_comparison(summary, out_dir)
    table_ids = asyncio.run(record_g6_tables(summary, paired))

    policy_diag = {
        "noisy_mean_trim_frac": round(statistics.mean(rl_choices_diag["noisy_trim_fracs"]), 4),
        "clean_mean_trim_frac": round(statistics.mean(rl_choices_diag["clean_trim_fracs"]), 4),
        "noisy_mean_steps": round(statistics.mean(rl_choices_diag["noisy_steps"]), 2),
        "clean_mean_steps": round(statistics.mean(rl_choices_diag["clean_steps"]), 2),
    }

    report = {
        "name": "g6_noisy_hard_l1",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "n_pairs": len(all_keys),
        "checkpoint": ckpt_path,
        "history": history,
        "policy_diagnostics": policy_diag,
        "summary": summary,
        "paired_tests": paired,
        "table_ids": table_ids,
        "figures": [svg, png],
    }
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n=== EXPERIMENT G6: NOISY/HARD LEVEL 1 STRESS TEST (24 PAIRS) ===", flush=True)
    print(f"Elapsed: {report['elapsed_s']}s | Tables: {table_ids}", flush=True)
    print(f"Policy diagnostics: {policy_diag}", flush=True)
    for m_key, m_lbl, _ in METHOD_META:
        s = summary[m_key]
        print(
            f"  {m_lbl:24s} | all24={s['overall_reward']:+.4f} "
            f"| noisy12={s['noisy_subset_reward']:+.4f} "
            f"| clean12={s['clean_subset_reward']:+.4f} "
            f"| unseen8={s['unseen_reward']:+.4f} "
            f"| ceil={s['ceiling_rate']:.1%}",
            flush=True,
        )
    for k, v in paired.items():
        print(
            f"  {k:44s} | n={int(v['n_pairs']):2d} diff={v['mean_diff']:+.4f} "
            f"win={v['win_rate']:.1%} p_t={v['p_ttest']:.5f} p_w={v['p_wilcoxon']:.5f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
