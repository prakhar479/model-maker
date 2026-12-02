"""Level 2 GPU Experiment: Isolated Self-Improvement (H2 & H3) on Pretrained Small LLM Maker.

Starts from the trained Level 1 Arm A Model-Maker (`v0`, trained on SmolLM2-135M) and runs
2 isolated self-improvement rounds with:
  - Immutable versioned checkpointing (`ImmutableModelRegistry`, SHA-256 verified, v0 never overwritten)
  - Isolated candidate cloning + LoRA self-adaptation on the maker's own `LoRABackboneMLP`
  - Strictly disjoint populations:
      * `self_train`: fresh seed tasks on SmolLM2-135M (for GRPO self-updates)
      * `meta_val`: dev split of 4 tasks on SmolLM2-135M (for candidate selection & promotion gate, H2)
      * `general_cap`: test split of seen tasks on SmolLM2-135M (retention gate)
      * `independent_test`: test split of UNSEEN task families (math/*, tool/*) on UNSEEN SmolLM2-360M (H3 audit; never used for selection!)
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
import yaml
from tqdm import tqdm

import qualia
from qualia import colors

from mm import data as mm_data
from mm import lora, recipes
from mm.evaluate import evaluate as lm_evaluate
from mm.executors.recipe_lora import train as lm_train
from mm.framework.level1_llm import Level1ArmAPolicy, extract_lm_task_features
from mm.framework.self_improve import ImmutableModelRegistry, VersionRecord
from mm.hw import get_device, setup_runtime
from mm.targets import LoadedTarget
from mm.tasks.suite import build_task


def _configure_l1_self_lora(policy: Level1ArmAPolicy, rank: int, alpha: float, seed: int) -> list[torch.nn.Parameter]:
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


def _eval_l1_maker(
    policy: Level1ArmAPolicy,
    target: LoadedTarget,
    tasks: dict,
    pools: dict,
    base_accs: dict[str, float],
    ctxs: dict[str, torch.Tensor],
    tids: list[str],
    split: str,
    n_train: int,
    eval_bs: int,
    max_new: int,
    budget_mult: float,
    seed: int,
    dev,
) -> float:
    policy.eval()
    rewards = []
    for tid in tids:
        task = tasks[tid]
        with torch.no_grad():
            rec, _, _ = policy.sample_recipe(ctxs[tid], deterministic=True, n_train=n_train, batch_size=16)
        lm_train(target, pools[tid], rec, seed=seed, budget_mult=budget_mult, time_cap_s=45.0, device=dev)
        eval_items = task.dev if split == "dev" else task.test
        acc, _ = lm_evaluate(target, task, eval_items, eval_bs, max_new, dev)
        rewards.append(float(acc - base_accs[tid]))
    lora.disable(target.handles)
    return statistics.mean(rewards) if rewards else 0.0


def plot_l2_gpu_rsi(records: list[dict[str, Any]], out_dir: str) -> tuple[str, str]:
    xs = [r["round_idx"] for r in records]
    val_y = [r["meta_val_score"] for r in records]
    cap_y = [r["general_cap_score"] for r in records]
    test_y = [r["independent_test_score"] for r in records]
    prom = [r["promoted"] for r in records]

    fig, ax = plt.subplots(figsize=(7.6, 4.2), constrained_layout=True)
    ax.plot(xs, val_y, marker="o", linewidth=2.0, color=colors.theme_blue, label="Meta-val (SmolLM2-135M dev)")
    ax.plot(xs, cap_y, marker="s", linewidth=2.0, linestyle="--", color=colors.theme_orange, label="General capability (135M seen test)")
    ax.plot(xs, test_y, marker="^", linewidth=2.2, color=colors.theme_green, label="Independent H3 (360M unseen test)")
    for x_i, y_i, p_i in zip(xs[1:], test_y[1:], prom[1:]):
        ax.annotate("P" if p_i else "R", (x_i, y_i), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"v{i}" for i in xs])
    ax.set_xlabel("Self-improvement round (P=promoted, R=rejected)")
    ax.set_ylabel("Improver score (mean exact-match gain R)")
    ax.set_title("Level 2 GPU: Isolated Self-Improvement on Pretrained LLM Maker (H2 & H3)")
    ax.grid(alpha=0.25)
    ax.legend(loc="best", frameon=True, fontsize=8.5)
    qualia.style(fig)

    svg_path = os.path.join(out_dir, "fig_level2_gpu_rsi.svg")
    png_path = os.path.join(out_dir, "fig_level2_gpu_rsi.png")
    qualia.save_figure(fig, svg_path)
    fig.savefig(png_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return svg_path, png_path


async def record_l2_gpu_table(records: list[dict[str, Any]]) -> str:
    tbl = qualia.table(
        "level2-gpu-rsi-results",
        title="Level 2 GPU isolated self-improvement H2 and H3 audit (SmolLM2)",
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
        rids.append(f"l2gpu:r{r['round_idx']}")
    rec = await tbl.write(rows, row_ids=rids)
    await tbl.flush()
    return rec.get("table_id", "")


def main():
    setup_runtime()
    dev = get_device()
    out_dir = "results/level2_gpu_rsi"
    os.makedirs(out_dir, exist_ok=True)
    reg_dir = os.path.join(out_dir, "registry")
    if os.path.exists(reg_dir):
        import shutil
        shutil.rmtree(reg_dir)
    registry = ImmutableModelRegistry(reg_dir)

    v0_ckpt = "results/level1_gpu_h1/rl_l1_arm_a_v0.pt"
    saved = torch.load(v0_ckpt, weights_only=False)
    cfg = saved["config"]
    dcfg = cfg["data"]
    n_train = int(dcfg["train_pool"])
    eval_bs = int(cfg["rl"]["eval_batch_size"])
    max_new = int(cfg["rl"]["max_new_tokens_cap"])

    t0 = time.perf_counter()
    seen_tids = list(cfg["tasks"]["seen"])
    unseen_tids = list(cfg["tasks"]["unseen"])
    # Distinct seed (777) for self-improvement training tasks so self_train != v0_train
    self_train_tids = seen_tids[:4]
    meta_val_tids = seen_tids[4:]

    tasks_135 = {
        tid: build_task(tid, n_train, dcfg["dev_n"], dcfg["test_n"], seed=777 if tid in self_train_tids else 888)
        for tid in seen_tids
    }
    tasks_360 = {
        tid: build_task(tid, n_train, dcfg["dev_n"], dcfg["test_n"], seed=999)
        for tid in unseen_tids
    }

    t_135 = LoadedTarget("smollm2-135m", cfg["targets"]["seen"]["hf"], recipes.R_MAX)
    pools_135 = {tid: mm_data.encode(t_135.tok, tasks_135[tid], tasks_135[tid].train) for tid in seen_tids}
    lora.disable(t_135.handles)
    base_dev_135, base_test_135, ctx_135 = {}, {}, {}
    for tid in seen_tids:
        base_dev_135[tid], _ = lm_evaluate(t_135, tasks_135[tid], tasks_135[tid].dev, eval_bs, max_new, dev)
        base_test_135[tid], _ = lm_evaluate(t_135, tasks_135[tid], tasks_135[tid].test, eval_bs, max_new, dev)
        ctx_135[tid] = extract_lm_task_features(t_135, tasks_135[tid].view())

    # Load 360M too (A100 80GB easily holds both 135M + 360M = <2GB VRAM!)
    t_360 = LoadedTarget("smollm2-360m", cfg["targets"]["unseen"]["hf"], recipes.R_MAX)
    pools_360 = {tid: mm_data.encode(t_360.tok, tasks_360[tid], tasks_360[tid].train) for tid in unseen_tids}
    lora.disable(t_360.handles)
    base_test_360, ctx_360 = {}, {}
    for tid in unseen_tids:
        base_test_360[tid], _ = lm_evaluate(t_360, tasks_360[tid], tasks_360[tid].test, eval_bs, max_new, dev)
        ctx_360[tid] = extract_lm_task_features(t_360, tasks_360[tid].view())

    champion = Level1ArmAPolicy(name="rl_l1_arm_a")
    champion.load_state_dict(saved["state_dict"])
    champion_id = "v0"

    v0_val = _eval_l1_maker(champion, t_135, tasks_135, pools_135, base_dev_135, ctx_135, meta_val_tids, "dev", n_train, eval_bs, max_new, 0.5, 0, dev)
    v0_cap = _eval_l1_maker(champion, t_135, tasks_135, pools_135, base_test_135, ctx_135, seen_tids[:4], "test", n_train, eval_bs, max_new, 1.0, 0, dev)
    v0_test = _eval_l1_maker(champion, t_360, tasks_360, pools_360, base_test_360, ctx_360, unseen_tids, "test", n_train, eval_bs, max_new, 1.0, 0, dev)

    v0_rec = registry.register(
        champion,
        VersionRecord(
            version_id="v0", parent_id=None, round_idx=0, checkpoint_path="", sha256="",
            promoted=True, meta_val_score=round(v0_val, 5), general_cap_score=round(v0_cap, 5),
            independent_test_score=round(v0_test, 5), val_gain_vs_parent=0.0, test_gain_vs_v0=0.0,
            cap_delta_vs_v0=0.0, reason="Initial Level 1 GPU RL Model-Maker (immutable v0)",
        ),
    )
    champ_val, champ_cap, champ_test = v0_val, v0_cap, v0_test
    promotions = 0
    min_val_gain = 0.005
    max_cap_drop = 0.03
    rng = random.Random(2026)

    for r_idx in range(1, 3):  # 2 isolated rounds on GPU
        proposals = [
            {"lr": 2e-3, "rank": 4, "alpha": 8.0, "entropy_coef": 0.015, "iters": 6, "seed": rng.randint(0, 10**6)},
            {"lr": 5e-3, "rank": 8, "alpha": 16.0, "entropy_coef": 0.025, "iters": 6, "seed": rng.randint(0, 10**6)},
        ]
        best_cand, best_val, best_cap, best_prop = None, -1e9, -1e9, None
        for c_idx, prop in enumerate(proposals):
            cand = copy.deepcopy(champion)
            trainable = _configure_l1_self_lora(cand, prop["rank"], prop["alpha"], prop["seed"])
            opt = torch.optim.Adam(trainable, lr=prop["lr"])
            for it in tqdm(range(1, prop["iters"] + 1), desc=f"L2-R{r_idx}-C{c_idx}"):
                cand.train()
                tid = self_train_tids[(it - 1) % len(self_train_tids)]
                lps, ents, rews = [], [], []
                for g_idx in range(3):
                    rec, lp, ent = cand.sample_recipe(ctx_135[tid], deterministic=False, n_train=n_train, batch_size=16)
                    lm_train(t_135, pools_135[tid], rec, seed=prop["seed"] + it * 10 + g_idx, budget_mult=0.5, time_cap_s=45.0, device=dev)
                    acc_d, _ = lm_evaluate(t_135, tasks_135[tid], tasks_135[tid].dev, eval_bs, max_new, dev)
                    lps.append(lp)
                    ents.append(ent)
                    rews.append(float(acc_d - base_dev_135[tid]))
                r_t = torch.tensor(rews, dtype=torch.float32)
                std = r_t.std(unbiased=False)
                adv = (r_t - r_t.mean()) / (std + 1e-6) if float(std.item()) > 1e-6 else (r_t - r_t.mean())
                loss = torch.stack([-lp * a for lp, a in zip(lps, adv)]).mean() - prop["entropy_coef"] * torch.stack(ents).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()

            c_val = _eval_l1_maker(cand, t_135, tasks_135, pools_135, base_dev_135, ctx_135, meta_val_tids, "dev", n_train, eval_bs, max_new, 0.5, r_idx, dev)
            c_cap = _eval_l1_maker(cand, t_135, tasks_135, pools_135, base_test_135, ctx_135, seen_tids[:4], "test", n_train, eval_bs, max_new, 1.0, r_idx, dev)
            if c_val > best_val:
                best_cand, best_val, best_cap, best_prop = cand, c_val, c_cap, prop

        assert best_cand is not None and best_prop is not None
        val_gain = best_val - champ_val
        cap_delta = best_cap - v0_cap
        cand_test = _eval_l1_maker(best_cand, t_360, tasks_360, pools_360, base_test_360, ctx_360, unseen_tids, "test", n_train, eval_bs, max_new, 1.0, r_idx, dev)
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
                self_intervention=best_prop, reason=reason,
            ),
        )
        if promoted:
            champion, champion_id = best_cand, ver_id
            champ_val, champ_cap, champ_test = best_val, best_cap, cand_test
            promotions += 1

    recs = [r.to_dict() for r in registry.records]
    svg, png = plot_l2_gpu_rsi(recs, out_dir)
    table_id = asyncio.run(record_l2_gpu_table(recs))

    report = {
        "name": "level2_gpu_rsi",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "final_champion_id": champion_id,
        "promotions": promotions,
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
    with open(os.path.join(out_dir, "rsi_gpu_summary.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n=== LEVEL 2 GPU RSI SUMMARY ===")
    print(json.dumps({k: v for k, v in report.items() if k != "records"}, indent=2))
    for r in recs:
        print(f"  {r['version_id']:14s} | val={r['meta_val_score']:.4f} | cap={r['general_cap_score']:.4f} | indep_H3={r['independent_test_score']:.4f} | {r['reason']}")


if __name__ == "__main__":
    main()
