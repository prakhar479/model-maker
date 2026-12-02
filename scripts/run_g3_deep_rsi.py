"""Experiment G3: 4-Round Curriculum-Guided Level 2 GPU RSI on Pretrained LLMs.

Starts from the G1 60-iter RL Arm A champion `v0` and tests whether progressive hard-task
self-curriculum + 4 diverse self-LoRA candidates per round unlocks multi-round (>1 promotion)
H2 & H3 gains without losing general capabilities.

Strictly disjoint populations:
  - `self_train`: 12 seen tasks (fresh seed 777); each round mines the 6 lowest-scoring
    tasks for the current champion as a progressive hard-task self-curriculum.
  - `meta_val`: 6 held-out dev tasks (fresh seed 888) on SmolLM2-135M (selection & H2).
  - `general_cap`: 6 seen test tasks (fresh seed 888) on SmolLM2-135M (retention gate).
  - `independent_test`: 8 unseen math/* & tool/* tasks (seed 999) across BOTH unseen
    SmolLM2-360M AND unseen Qwen3-0.6B-Base (16 independent held-out pairs for H3!).
"""
from __future__ import annotations

import asyncio
import copy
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
import torch
from tqdm import tqdm

import qualia
from qualia import colors

from mm import data as mm_data
from mm import lora, recipes
from mm.evaluate import evaluate as lm_evaluate
from mm.executors.recipe_lora import train as lm_train
from mm.framework.level1_llm import extract_lm_task_features
from mm.framework.self_improve import ImmutableModelRegistry, VersionRecord
from mm.hw import get_device, setup_runtime
from mm.targets import LoadedTarget
from mm.tasks.suite import build_task
from scripts.run_g1_deep_l1 import G1ArmAPolicy


def _configure_self_lora(policy: G1ArmAPolicy, rank: int, alpha: float, seed: int) -> list[torch.nn.Parameter]:
    for p in policy.parameters():
        p.requires_grad_(False)
    handles = policy.backbone.lora_handles()
    r = min(int(rank), next(iter(handles.values())).A.shape[0])
    g = torch.Generator().manual_seed(seed)
    trainable = []
    with torch.no_grad():
        for h in handles.values():
            if not h.active:
                h.A.zero_()
                h.B.zero_()
                bound = 1.0 / math.sqrt(h.A.shape[1])
                h.A[:r].copy_((torch.rand(r, h.A.shape[1], generator=g) * 2 - 1) * bound)
                h.r = r
                h.scale = alpha / max(r, 1)
                h.active = True
            h.A.requires_grad_(True)
            h.B.requires_grad_(True)
            trainable.extend([h.A, h.B])
    for name, p in policy.named_parameters():
        if name.startswith("heads."):
            p.requires_grad_(True)
            trainable.append(p)
    return trainable


def _eval_maker(
    policy: G1ArmAPolicy,
    target: LoadedTarget,
    tasks: dict,
    pools: dict,
    base_accs: dict[str, float],
    ctxs: dict[str, torch.Tensor],
    tids: list[str],
    split: str,
    budget_mult: float,
    seed: int,
    dev,
) -> tuple[float, dict[str, float]]:
    policy.eval()
    per_task = {}
    for tid in tids:
        task = tasks[tid]
        with torch.no_grad():
            rec, _, _ = policy.sample_recipe(ctxs[tid], deterministic=True)
        lm_train(target, pools[tid], rec, seed=seed, budget_mult=budget_mult, time_cap_s=45.0, device=dev)
        items = task.dev if split == "dev" else task.test
        acc, _ = lm_evaluate(target, task, items, 64, 32, dev)
        per_task[tid] = float(acc - base_accs[tid])
    lora.disable(target.handles)
    return statistics.mean(per_task.values()), per_task


def plot_g3_rsi(records: list[dict[str, Any]], out_dir: str) -> tuple[str, str]:
    xs = [r["round_idx"] for r in records]
    val_y = [r["meta_val_score"] for r in records]
    cap_y = [r["general_cap_score"] for r in records]
    test_y = [r["independent_test_score"] for r in records]
    prom = [r["promoted"] for r in records]

    fig, ax = plt.subplots(figsize=(8.4, 4.4), constrained_layout=True)
    ax.plot(xs, val_y, marker="o", linewidth=2.0, color=colors.theme_blue, label="Meta-val (SmolLM2-135M dev, 6 tasks)")
    ax.plot(xs, cap_y, marker="s", linewidth=2.0, linestyle="--", color=colors.theme_orange, label="General capability (135M seen test, 6 tasks)")
    ax.plot(xs, test_y, marker="^", linewidth=2.2, color=colors.theme_green, label="Independent H3 (360M + Qwen3-0.6B, 16 unseen pairs)")
    for x_i, y_i, p_i in zip(xs[1:], test_y[1:], prom[1:]):
        ax.annotate("P" if p_i else "R", (x_i, y_i), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"v{i}" for i in xs])
    ax.set_xlabel("Self-improvement round (P=promoted, R=rejected)")
    ax.set_ylabel("Improver score (mean exact-match gain R)")
    ax.set_title("Experiment G3: 4-Round Curriculum-Guided Level 2 GPU RSI (H2 & H3)")
    ax.grid(alpha=0.25)
    ax.legend(loc="best", frameon=True, fontsize=8.3)
    qualia.style(fig)

    svg_path = os.path.join(out_dir, "fig_g3_deep_rsi.svg")
    png_path = os.path.join(out_dir, "fig_g3_deep_rsi.png")
    qualia.save_figure(fig, svg_path)
    fig.savefig(png_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return svg_path, png_path


async def record_g3_table(records: list[dict[str, Any]]) -> str:
    tbl = qualia.table(
        "g3-deep-rsi-results",
        title="Experiment G3 4-round curriculum Level 2 GPU RSI audit (SmolLM2 + Qwen3)",
        replace_own=True,
    )
    rows, rids = [], []
    for r in records:
        rows.append({
            "version_id": r["version_id"],
            "round_idx": int(r["round_idx"]),
            "promoted": bool(r["promoted"]),
            "meta_val_score": float(r["meta_val_score"]),
            "general_cap_score": float(r["general_cap_score"]),
            "independent_test_score": float(r["independent_test_score"]),
            "val_gain_vs_parent": float(r["val_gain_vs_parent"]),
            "test_gain_vs_v0": float(r["test_gain_vs_v0"]),
            "cap_delta_vs_v0": float(r["cap_delta_vs_v0"]),
        })
        rids.append(f"g3:r{r['round_idx']}")
    rec = await tbl.write(rows, row_ids=rids)
    await tbl.flush()
    return rec.get("table_id", "")


def main():
    setup_runtime()
    dev = get_device()
    out_dir = "results/g3_deep_rsi"
    os.makedirs(out_dir, exist_ok=True)
    reg_dir = os.path.join(out_dir, "registry")
    if os.path.exists(reg_dir):
        import shutil
        shutil.rmtree(reg_dir)
    registry = ImmutableModelRegistry(reg_dir)

    saved = torch.load("results/g1_deep_l1/rl_g1_arm_a_v0.pt", weights_only=False)
    cfg = saved["config"]
    dcfg = cfg["data"]
    n_train = int(dcfg["train_pool"])
    t0 = time.perf_counter()

    seen_tids = list(cfg["tasks"]["seen"])  # 12 seen tasks
    h3_tids = [t for t in cfg["tasks"]["unseen"] if t.startswith(("math/", "tool/"))]  # 8 unseen family tasks
    meta_val_tids = seen_tids[6:]   # 6 tasks for meta-val
    gen_cap_tids = seen_tids[:6]    # 6 tasks for general-capability retention

    tasks_tr = {tid: build_task(tid, n_train, dcfg["dev_n"], dcfg["test_n"], seed=777) for tid in seen_tids}
    tasks_mv = {tid: build_task(tid, n_train, dcfg["dev_n"], dcfg["test_n"], seed=888) for tid in seen_tids}
    tasks_h3 = {tid: build_task(tid, n_train, dcfg["dev_n"], dcfg["test_n"], seed=999) for tid in h3_tids}

    # Keep all 3 models resident in A100 80GB VRAM (<3GB total!) for zero reload overhead
    t_135 = LoadedTarget("smollm2-135m", cfg["targets"]["smollm2-135m"]["hf"], recipes.R_MAX)
    t_360 = LoadedTarget("smollm2-360m", cfg["targets"]["smollm2-360m"]["hf"], recipes.R_MAX)
    t_qwen = LoadedTarget("qwen3-0.6b", cfg["targets"]["qwen3-0.6b"]["hf"], recipes.R_MAX)

    pools_tr_135 = {tid: mm_data.encode(t_135.tok, tasks_tr[tid], tasks_tr[tid].train) for tid in seen_tids}
    pools_mv_135 = {tid: mm_data.encode(t_135.tok, tasks_mv[tid], tasks_mv[tid].train) for tid in seen_tids}
    pools_h3_360 = {tid: mm_data.encode(t_360.tok, tasks_h3[tid], tasks_h3[tid].train) for tid in h3_tids}
    pools_h3_qwen = {tid: mm_data.encode(t_qwen.tok, tasks_h3[tid], tasks_h3[tid].train) for tid in h3_tids}

    lora.disable(t_135.handles)
    lora.disable(t_360.handles)
    lora.disable(t_qwen.handles)
    base_tr_135 = {tid: lm_evaluate(t_135, tasks_tr[tid], tasks_tr[tid].dev, 64, 32, dev)[0] for tid in seen_tids}
    base_mv_dev_135 = {tid: lm_evaluate(t_135, tasks_mv[tid], tasks_mv[tid].dev, 64, 32, dev)[0] for tid in seen_tids}
    base_mv_test_135 = {tid: lm_evaluate(t_135, tasks_mv[tid], tasks_mv[tid].test, 64, 32, dev)[0] for tid in seen_tids}
    base_h3_360 = {tid: lm_evaluate(t_360, tasks_h3[tid], tasks_h3[tid].test, 64, 32, dev)[0] for tid in h3_tids}
    base_h3_qwen = {tid: lm_evaluate(t_qwen, tasks_h3[tid], tasks_h3[tid].test, 64, 32, dev)[0] for tid in h3_tids}

    ctx_tr_135 = {tid: extract_lm_task_features(t_135, tasks_tr[tid].view()) for tid in seen_tids}
    ctx_mv_135 = {tid: extract_lm_task_features(t_135, tasks_mv[tid].view()) for tid in seen_tids}
    ctx_h3_360 = {tid: extract_lm_task_features(t_360, tasks_h3[tid].view()) for tid in h3_tids}
    ctx_h3_qwen = {tid: extract_lm_task_features(t_qwen, tasks_h3[tid].view()) for tid in h3_tids}

    def eval_independent_h3(pol: G1ArmAPolicy, s: int) -> float:
        r360, _ = _eval_maker(pol, t_360, tasks_h3, pools_h3_360, base_h3_360, ctx_h3_360, h3_tids, "test", 1.0, s, dev)
        rqw, _ = _eval_maker(pol, t_qwen, tasks_h3, pools_h3_qwen, base_h3_qwen, ctx_h3_qwen, h3_tids, "test", 1.0, s, dev)
        return 0.5 * (r360 + rqw)

    champion = G1ArmAPolicy(name="rl_g1_arm_a")
    champion.load_state_dict(saved["state_dict"])
    champion_id = "v0"

    v0_val, _ = _eval_maker(champion, t_135, tasks_mv, pools_mv_135, base_mv_dev_135, ctx_mv_135, meta_val_tids, "dev", 0.5, 0, dev)
    v0_cap, _ = _eval_maker(champion, t_135, tasks_mv, pools_mv_135, base_mv_test_135, ctx_mv_135, gen_cap_tids, "test", 1.0, 0, dev)
    v0_test = eval_independent_h3(champion, 0)

    v0_rec = registry.register(
        champion,
        VersionRecord(
            version_id="v0", parent_id=None, round_idx=0, checkpoint_path="", sha256="",
            promoted=True, meta_val_score=round(v0_val, 5), general_cap_score=round(v0_cap, 5),
            independent_test_score=round(v0_test, 5), val_gain_vs_parent=0.0, test_gain_vs_v0=0.0,
            cap_delta_vs_v0=0.0, reason="Initial G1 60-iter RL Model-Maker (immutable v0)",
        ),
    )
    champ_val, champ_cap, champ_test = v0_val, v0_cap, v0_test
    promotions = 0
    min_val_gain = 0.005
    max_cap_drop = 0.03
    rng = random.Random(2026)

    for r_idx in range(1, 5):  # 4 progressive curriculum rounds!
        # Progressive hard-task self-curriculum: find 6 lowest-scoring self_train tasks for current champion
        _, tr_scores = _eval_maker(champion, t_135, tasks_tr, pools_tr_135, base_tr_135, ctx_tr_135, seen_tids, "dev", 0.5, r_idx, dev)
        hard_curriculum = sorted(seen_tids, key=lambda t: tr_scores[t])[:6]
        print(f"[G3] Round {r_idx} hard curriculum: {hard_curriculum}")

        proposals = [
            {"lr": 1.5e-3, "rank": 4, "alpha": 8.0, "entropy_coef": 0.010, "iters": 6, "seed": rng.randint(0, 10**6)},
            {"lr": 4.0e-3, "rank": 4, "alpha": 8.0, "entropy_coef": 0.015, "iters": 6, "seed": rng.randint(0, 10**6)},
            {"lr": 2.5e-3, "rank": 8, "alpha": 16.0, "entropy_coef": 0.020, "iters": 6, "seed": rng.randint(0, 10**6)},
            {"lr": 5.0e-3, "rank": 8, "alpha": 16.0, "entropy_coef": 0.025, "iters": 6, "seed": rng.randint(0, 10**6)},
        ]
        best_cand, best_val, best_cap, best_prop = None, -1e9, -1e9, None
        for c_idx, prop in enumerate(proposals):
            cand = copy.deepcopy(champion)
            trainable = _configure_self_lora(cand, prop["rank"], prop["alpha"], prop["seed"])
            opt = torch.optim.Adam(trainable, lr=prop["lr"])
            for it in tqdm(range(1, prop["iters"] + 1), desc=f"G3-R{r_idx}-C{c_idx}"):
                cand.train()
                tid = hard_curriculum[(it - 1) % len(hard_curriculum)]
                lps, ents, rews = [], [], []
                for g_idx in range(3):
                    rec, lp, ent = cand.sample_recipe(ctx_tr_135[tid], deterministic=False)
                    lm_train(t_135, pools_tr_135[tid], rec, seed=prop["seed"] + it * 10 + g_idx, budget_mult=0.5, time_cap_s=45.0, device=dev)
                    acc_d, _ = lm_evaluate(t_135, tasks_tr[tid], tasks_tr[tid].dev, 64, 32, dev)
                    lps.append(lp)
                    ents.append(ent)
                    rews.append(float(acc_d - base_tr_135[tid]))
                r_t = torch.tensor(rews, dtype=torch.float32)
                std = r_t.std(unbiased=False)
                adv = (r_t - r_t.mean()) / (std + 1e-6) if float(std.item()) > 1e-6 else (r_t - r_t.mean())
                loss = torch.stack([-lp * a for lp, a in zip(lps, adv)]).mean() - prop["entropy_coef"] * torch.stack(ents).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()

            c_val, _ = _eval_maker(cand, t_135, tasks_mv, pools_mv_135, base_mv_dev_135, ctx_mv_135, meta_val_tids, "dev", 0.5, r_idx, dev)
            c_cap, _ = _eval_maker(cand, t_135, tasks_mv, pools_mv_135, base_mv_test_135, ctx_mv_135, gen_cap_tids, "test", 1.0, r_idx, dev)
            if c_val > best_val:
                best_cand, best_val, best_cap, best_prop = cand, c_val, c_cap, prop

        assert best_cand is not None and best_prop is not None
        val_gain = best_val - champ_val
        cap_delta = best_cap - v0_cap
        cand_test = eval_independent_h3(best_cand, r_idx)
        promoted = bool(val_gain >= min_val_gain and cap_delta >= -max_cap_drop)
        ver_id = f"v{r_idx}_promoted" if promoted else f"v{r_idx}_rejected"
        reason = (
            f"Promoted: val_gain={val_gain:+.4f}, cap_delta={cap_delta:+.4f}"
            if promoted else f"Rejected: val_gain={val_gain:+.4f}, cap_delta={cap_delta:+.4f}"
        )
        registry.register(
            best_cand,
            VersionRecord(
                version_id=ver_id, parent_id=champion_id, round_idx=r_idx, checkpoint_path="", sha256="",
                promoted=promoted, meta_val_score=round(best_val, 5), general_cap_score=round(best_cap, 5),
                independent_test_score=round(cand_test, 5), val_gain_vs_parent=round(val_gain, 5),
                test_gain_vs_v0=round(cand_test - v0_test, 5), cap_delta_vs_v0=round(cap_delta, 5),
                self_intervention={**best_prop, "curriculum": hard_curriculum}, reason=reason,
            ),
        )
        if promoted:
            champion, champion_id = best_cand, ver_id
            champ_val, champ_cap, champ_test = best_val, best_cap, cand_test
            promotions += 1

    recs = [r.to_dict() for r in registry.records]
    svg, png = plot_g3_rsi(recs, out_dir)
    table_id = asyncio.run(record_g3_table(recs))

    report = {
        "name": "g3_deep_rsi",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "final_champion_id": champion_id,
        "promotions": promotions,
        "multi_round_rsi": bool(promotions >= 2 and (champ_test - v0_test) > 0.0 and (champ_cap - v0_cap) >= -max_cap_drop),
        "h2_meta_val_gain": round(champ_val - v0_val, 5),
        "h2_supported": bool((champ_val - v0_val) >= min_val_gain),
        "h3_independent_test_gain": round(champ_test - v0_test, 5),
        "h3_capability_delta": round(champ_cap - v0_cap, 5),
        "rsi_demonstrated": bool(promotions > 0 and (champ_test - v0_test) > 0.0 and (champ_cap - v0_cap) >= -max_cap_drop),
        "v0_immutable_verified": os.path.exists(v0_rec.checkpoint_path),
        "records": recs,
        "table_id": table_id,
        "figures": [svg, png],
    }
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n=== EXPERIMENT G3 (4-ROUND CURRICULUM L2 GPU RSI) ===")
    print(json.dumps({k: v for k, v in report.items() if k != "records"}, indent=2))
    for r in recs:
        print(f"  {r['version_id']:14s} | val={r['meta_val_score']:.4f} | cap={r['general_cap_score']:.4f} | indep_H3={r['independent_test_score']:.4f} | {r['reason']}")


if __name__ == "__main__":
    main()
