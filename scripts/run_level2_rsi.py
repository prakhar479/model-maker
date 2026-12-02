"""Run Level 2 isolated self-improvement (H2 & H3), record Qualia table, and plot results."""
from __future__ import annotations

import asyncio
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

import qualia
from qualia import colors

from mm.framework.arms import ArmAPolicy, ArmBHypernetPolicy
from mm.framework.level0_env import (
    SEEN_ARCHS,
    SEEN_FAMILIES,
    UNSEEN_ARCHS,
    UNSEEN_FAMILIES,
    build_level0_task,
    build_target_model,
)
from mm.framework.rl import GRPOConfig, GRPOTrainer
from mm.framework.self_improve import SelfImproveConfig, SelfImprovementEngine


def _make_pairs(families, archs, task_seeds, input_dim=4, model_offset=0):
    pairs = []
    for fi, fam in enumerate(families):
        for ts in task_seeds:
            task = build_level0_task(fam, task_seed=ts * 100 + fi, input_dim=input_dim)
            for ai, arch in enumerate(archs):
                target = build_target_model(arch, seed=model_offset + ts * 37 + ai * 11 + fi, input_dim=input_dim)
                pairs.append((target, task))
    return pairs


def plot_rsi_trajectory(results: dict, out_dir: str) -> tuple[str, str]:
    arms = list(results["arms"].keys())
    fig, axes = plt.subplots(1, len(arms), figsize=(10.5, 4.2), sharey=True, constrained_layout=True)
    if len(arms) == 1:
        axes = [axes]

    for ax, arm_key in zip(axes, arms):
        r = results["arms"][arm_key]
        recs = [r["v0"]] + [rd["selected_record"] for rd in r["rounds"]]
        xs = [rec["round_idx"] for rec in recs]
        val_y = [rec["meta_val_score"] for rec in recs]
        cap_y = [rec["general_cap_score"] for rec in recs]
        test_y = [rec["independent_test_score"] for rec in recs]
        promoted = [rec["promoted"] for rec in recs]

        ax.plot(xs, val_y, marker="o", linewidth=2.0, color=colors.theme_blue, label="Meta-val (selection)")
        ax.plot(xs, cap_y, marker="s", linewidth=2.0, linestyle="--", color=colors.theme_orange, label="General capability (retention)")
        ax.plot(xs, test_y, marker="^", linewidth=2.2, color=colors.theme_green, label="Independent held-out (H3)")

        for x_i, y_i, p_i in zip(xs[1:], test_y[1:], promoted[1:]):
            tag = "P" if p_i else "R"
            ax.annotate(tag, (x_i, y_i), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.5)

        title = "Arm A (Training Recipe Maker)" if arm_key == "arm_a" else "Arm B1 (LoRA Hypernet Maker)"
        ax.set_title(title, fontsize=10.5)
        ax.set_xlabel("Self-improvement round (P=promoted, R=rejected)")
        ax.set_xticks(xs)
        ax.set_xticklabels([f"v{i}" for i in xs])
        ax.grid(alpha=0.25)

    axes[0].set_ylabel("Improver score (mean target reward R)")
    axes[0].legend(loc="lower right", frameon=True, fontsize=8.5)
    fig.suptitle("Level 2 Isolated Self-Improvement Trajectory (H2 & H3 Audit)", fontsize=11.5)
    qualia.style(fig)

    svg_path = os.path.join(out_dir, "fig_level2_rsi.svg")
    png_path = os.path.join(out_dir, "fig_level2_rsi.png")
    qualia.save_figure(fig, svg_path)
    fig.savefig(png_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return svg_path, png_path


async def record_rsi_table(results: dict) -> str:
    tbl = qualia.table("level2-rsi-results", title="Level 2 isolated self-improvement H2 and H3 audit", replace_own=True)
    records = []
    row_ids = []
    for arm_key, r in results["arms"].items():
        recs = [r["v0"]] + [rd["selected_record"] for rd in r["rounds"]]
        for rec in recs:
            records.append({
                "arm": arm_key,
                "version_id": rec["version_id"],
                "round_idx": int(rec["round_idx"]),
                "promoted": bool(rec["promoted"]),
                "meta_val_score": float(rec["meta_val_score"]),
                "general_cap_score": float(rec["general_cap_score"]),
                "independent_test_score": float(rec["independent_test_score"]),
                "val_gain_vs_parent": float(rec["val_gain_vs_parent"]),
                "test_gain_vs_v0": float(rec["test_gain_vs_v0"]),
                "cap_delta_vs_v0": float(rec["cap_delta_vs_v0"]),
            })
            row_ids.append(f"rsi:{arm_key}:r{rec['round_idx']}")
    receipt = await tbl.write(records, row_ids=row_ids)
    await tbl.flush()
    return receipt.get("table_id", "")


def main(config_path: str = "batches/level2_rsi.yaml"):
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    out_dir = cfg["results_dir"]
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.perf_counter()

    env = cfg["env"]
    d_in = int(env["input_dim"])
    seen_archs = list(SEEN_ARCHS.keys())
    unseen_archs = list(UNSEEN_ARCHS.keys())

    # Strictly disjoint populations:
    v0_train = _make_pairs(SEEN_FAMILIES, seen_archs, env["v0_train_seeds"], d_in, model_offset=100)
    self_train = _make_pairs(SEEN_FAMILIES, seen_archs, env["self_train_seeds"], d_in, model_offset=1000)
    meta_val = _make_pairs(SEEN_FAMILIES[:4] + UNSEEN_FAMILIES[:1], seen_archs, env["meta_val_seeds"], d_in, model_offset=2000)
    general_cap = _make_pairs(SEEN_FAMILIES, seen_archs, env["general_cap_seeds"], d_in, model_offset=3000)
    # Independent held-out test suite: unseen task families + unseen architectures ONLY!
    independent_test = _make_pairs(UNSEEN_FAMILIES, unseen_archs, env["independent_test_seeds"], d_in, model_offset=4000)

    si_cfg = SelfImproveConfig(**cfg["self_improve"])
    v0_cfg = cfg["v0_init"]

    arm_results = {}
    for arm_key, pol_cls, init_iters in [
        ("arm_a", ArmAPolicy, int(v0_cfg["arm_a_iters"])),
        ("arm_b_hypernet", ArmBHypernetPolicy, int(v0_cfg["arm_b_iters"])),
    ]:
        torch.manual_seed(cfg["seed"])
        v0_maker = pol_cls(name=f"v0_{arm_key}")
        # Train initial v0 maker via GRPO
        trainer = GRPOTrainer(
            v0_maker,
            GRPOConfig(
                iterations=init_iters,
                tasks_per_iter=int(v0_cfg["tasks_per_iter"]),
                group_size=int(v0_cfg["group_size"]),
                lr=float(v0_cfg["lr"]),
                seed=int(cfg["seed"]),
                eval_every=init_iters + 1,
            ),
        )
        trainer.train(v0_train, val_pairs=None)

        reg_dir = os.path.join(out_dir, f"registry_{arm_key}")
        if os.path.exists(reg_dir):
            import shutil
            shutil.rmtree(reg_dir)
        engine = SelfImprovementEngine(reg_dir, si_cfg)
        res = engine.run(
            initial_maker=v0_maker,
            self_train_pairs=self_train,
            meta_val_pairs=meta_val,
            general_cap_pairs=general_cap,
            independent_test_pairs=independent_test,
        )
        arm_results[arm_key] = res

    full_report = {
        "name": cfg["name"],
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "splits": {
            "v0_train": len(v0_train),
            "self_train": len(self_train),
            "meta_val": len(meta_val),
            "general_cap": len(general_cap),
            "independent_test": len(independent_test),
        },
        "arms": arm_results,
    }
    with open(os.path.join(out_dir, "rsi_summary.json"), "w", encoding="utf-8") as f:
        json.dump(full_report, f, indent=2)

    svg, png = plot_rsi_trajectory(full_report, out_dir)
    table_id = asyncio.run(record_rsi_table(full_report))

    print("=== LEVEL 2 RSI SUMMARY ===")
    print(f"Elapsed: {full_report['elapsed_s']}s | Table ID: {table_id}")
    for arm_key, r in arm_results.items():
        print(
            f"  {arm_key:16s} | champion={r['final_champion_id']:12s} | promotions={r['promotions']} "
            f"| H2 val_gain={r['h2_meta_val_gain']:+.4f} ({r['h2_supported']}) "
            f"| H3 indep_gain={r['h3_independent_test_gain']:+.4f} "
            f"| cap_delta={r['h3_capability_delta']:+.4f} "
            f"| RSI_demonstrated={r['rsi_demonstrated']}"
        )
    print("Figures:", svg, png)


if __name__ == "__main__":
    main()
