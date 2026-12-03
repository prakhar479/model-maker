"""Generate refined cross-experiment analysis and synthesis figures from raw eval_rows.jsonl.

Reads raw evaluation rows from G1, G5, G7, G2, G2-Transfer, G4, and G6, computes:
  1. 72-pair Arm A progression by target model and by task family (alg/fmt/cls/ext/math/tool)
  2. Exact-match ceiling saturation rates (acc >= 0.95 and acc == 1.0) on clean vs noisy suites
  3. Arm B zero-shot cross-architecture progression (G2 -> G2-Transfer -> G4)

Saves:
  - results/analysis/refined_summary.json
  - results/analysis/fig_arm_a_cross_arch_progression.{svg,png}
  - results/analysis/fig_task_family_heatmap.{svg,png}
"""
from __future__ import annotations

import asyncio
import json
import os
import statistics
from collections import defaultdict
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import qualia
from qualia import colors

OUT_DIR = "results/analysis"
os.makedirs(OUT_DIR, exist_ok=True)


def _read_jsonl(path: str) -> list[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_arm_a_72p_matrix() -> tuple[dict[str, Any], dict[str, Any]]:
    g1_rows = _read_jsonl("results/g1_deep_l1/eval_rows.jsonl")
    g5_rows = _read_jsonl("results/g5_prompted_e09/qwen4b_eval_rows.jsonl")
    g7_rows = _read_jsonl("results/g7_multimodel_arm_a/eval_rows.jsonl")

    # Aggregate G7 multi-seed rows by (method, target, task)
    g7_grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in g7_rows:
        g7_grouped[(r["method"], r["target"], r["task"])].append(r)

    combined: list[dict[str, Any]] = []
    for r in g1_rows:
        combined.append({
            "method": r["method"],
            "target": r["target"],
            "task": r["task"],
            "family": r["family"],
            "reward": float(r["reward"]),
            "new_acc": float(r["new_acc"]),
        })
    for r in g5_rows:
        combined.append({
            "method": "qwen3_4b_prompted",
            "target": r["target"],
            "task": r["task"],
            "family": r["family"],
            "reward": float(r["reward"]),
            "new_acc": float(r["new_acc"]),
        })
    for (m, tgt, tsk), rows in g7_grouped.items():
        combined.append({
            "method": m,
            "target": tgt,
            "task": tsk,
            "family": rows[0]["family"],
            "reward": statistics.mean(float(x["reward"]) for x in rows),
            "new_acc": statistics.mean(float(x["new_acc"]) for x in rows),
        })

    methods = [
        "qwen3_1.7b_prompted",
        "rl_g1_arm_a",
        "rl_g7_multimodel_nogeom",
        "conventional_lora",
        "heuristic_arm_a",
        "rl_g7_multimodel_geom",
        "qwen3_4b_prompted",
    ]
    targets = ["smollm2-135m", "smollm2-360m", "qwen3-0.6b"]
    families = ["alg", "fmt", "cls", "ext", "math", "tool"]

    by_model: dict[str, dict[str, float]] = {}
    by_family: dict[str, dict[str, float]] = {}
    saturation: dict[str, dict[str, float]] = {}

    for m in methods:
        m_rows = [r for r in combined if r["method"] == m]
        by_model[m] = {
            "overall": round(statistics.mean(r["reward"] for r in m_rows), 4),
            **{
                t: round(statistics.mean(r["reward"] for r in m_rows if r["target"] == t), 4)
                for t in targets
            },
        }
        by_family[m] = {
            fam: round(statistics.mean(r["reward"] for r in m_rows if r["family"] == fam), 4)
            for fam in families
        }
        saturation[m] = {
            "acc_ge_95": round(sum(1 for r in m_rows if r["new_acc"] >= 0.95) / len(m_rows), 4),
            "acc_eq_100": round(sum(1 for r in m_rows if r["new_acc"] >= 0.9999) / len(m_rows), 4),
        }

    return {"by_model": by_model, "by_family": by_family, "saturation": saturation}, {
        "methods": methods,
        "targets": targets,
        "families": families,
    }


def plot_arm_a_progression(data: dict[str, Any]) -> tuple[str, str]:
    methods = [
        ("qwen3_1.7b_prompted", "Prompted Qwen3-1.7B", colors.theme_red),
        ("rl_g1_arm_a", "RL Arm A (G1, 135M only)", colors.theme_gray),
        ("rl_g7_multimodel_nogeom", "RL Arm A (G7, Multi-Arch, No Geom)", colors.theme_orange),
        ("heuristic_arm_a", "Heuristic Arm A", colors.theme_purple),
        ("rl_g7_multimodel_geom", "RL Arm A (G7, Multi-Arch + Geom)", colors.theme_blue),
        ("qwen3_4b_prompted", "Prompted Qwen3-4B (G5)", colors.theme_green),
    ]
    targets = [
        ("smollm2-135m", "SmolLM2-135M\n(Seen in G1 & G7)"),
        ("smollm2-360m", "SmolLM2-360M\n(Unseen in G1 & G7)"),
        ("qwen3-0.6b", "Qwen3-0.6B-Base\n(Unseen G1 / Seen G7)"),
        ("overall", "All 72 Pairs\n(Overall Mean)"),
    ]

    x = np.arange(len(targets))
    width = 0.80 / len(methods)
    fig, ax = plt.subplots(figsize=(10.2, 4.8), constrained_layout=True)

    for i, (m_key, m_lbl, col) in enumerate(methods):
        vals = [data["by_model"][m_key][t_key] for t_key, _ in targets]
        offset = (i - (len(methods) - 1) / 2.0) * width
        bars = ax.bar(x + offset, vals, width * 0.88, label=m_lbl, color=col, edgecolor="none")
        for b, v in zip(bars, vals):
            ax.text(
                b.get_x() + b.get_width() / 2,
                v + 0.012,
                f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.2,
                rotation=90,
            )

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in targets], fontsize=9.5)
    ax.set_ylabel("Mean Held-Out Exact-Match Gain (R)", fontsize=10)
    ax.set_ylim(0.0, 1.0)
    ax.set_title("Arm A Cross-Architecture Progression Across 72 Held-Out Pairs (G1, G5, G7)", fontsize=11)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, frameon=False, fontsize=8.8)

    qualia.style(fig)
    svg_path = os.path.join(OUT_DIR, "fig_arm_a_cross_arch_progression.svg")
    png_path = os.path.join(OUT_DIR, "fig_arm_a_cross_arch_progression.png")
    qualia.save_figure(fig, svg_path)
    fig.savefig(png_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return svg_path, png_path


def plot_family_heatmap(data: dict[str, Any]) -> tuple[str, str]:
    methods = [
        ("qwen3_4b_prompted", "Prompted Qwen3-4B"),
        ("rl_g7_multimodel_geom", "RL G7 (Multi-Arch + Geom)"),
        ("heuristic_arm_a", "Heuristic Arm A"),
        ("conventional_lora", "Conventional LoRA"),
        ("rl_g7_multimodel_nogeom", "RL G7 (No Geom)"),
        ("rl_g1_arm_a", "RL G1 (135M only)"),
        ("qwen3_1.7b_prompted", "Prompted Qwen3-1.7B"),
    ]
    families = ["alg", "fmt", "cls", "ext", "math", "tool"]
    fam_labels = ["Algorithmic\n(alg)", "Formatting\n(fmt)", "Classification\n(cls)", "Extraction\n(ext)", "Math\n(unseen)", "Tool Use\n(unseen)"]

    mat = np.array([[data["by_family"][m][f] for f in families] for m, _ in methods])

    fig, ax = plt.subplots(figsize=(8.6, 4.6), constrained_layout=True)
    cmap = colors.theme_blue_sequential.matplotlib()
    im = ax.imshow(mat, cmap=cmap, vmin=0.2, vmax=1.0, aspect="auto")

    ax.set_xticks(np.arange(len(families)))
    ax.set_xticklabels(fam_labels, fontsize=9)
    ax.set_yticks(np.arange(len(methods)))
    ax.set_yticklabels([lbl for _, lbl in methods], fontsize=9)
    ax.set_title("Mean Held-Out Exact-Match Gain (R) by Task Family Across 3 LLMs (72 Pairs)", fontsize=10.5)

    for i in range(len(methods)):
        for j in range(len(families)):
            val = mat[i, j]
            txt_col = "white" if val >= 0.68 else "black"
            ax.text(j, i, f"{val:+.3f}", ha="center", va="center", color=txt_col, fontsize=8.5, fontweight="bold")

    cbar = fig.colorbar(im, ax=ax, shrink=0.9)
    cbar.set_label("Mean Exact-Match Gain (R)", fontsize=9)

    qualia.style(fig)
    svg_path = os.path.join(OUT_DIR, "fig_task_family_heatmap.svg")
    png_path = os.path.join(OUT_DIR, "fig_task_family_heatmap.png")
    qualia.save_figure(fig, svg_path)
    fig.savefig(png_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return svg_path, png_path


async def main() -> None:
    data, meta = build_arm_a_72p_matrix()
    svg1, png1 = plot_arm_a_progression(data)
    svg2, png2 = plot_family_heatmap(data)

    # Record summary table in Qualia knowledge graph (column names must use underscores)
    rows = []
    for m in meta["methods"]:
        row = {
            "method": m,
            **{k.replace("-", "_").replace(".", "_"): v for k, v in data["by_model"][m].items()},
            **data["by_family"][m],
            **data["saturation"][m],
        }
        rows.append(row)
    tbl = qualia.table("refined_arm_a_72p_breakdown")
    receipt = await tbl.write(rows, row_ids=meta["methods"])

    payload = {
        "arm_a_72p": data,
        "table_id": receipt["table_id"],
        "figures": {"progression": svg1, "heatmap": svg2},
    }
    with open(os.path.join(OUT_DIR, "refined_summary.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print("Saved refined analysis to", OUT_DIR)
    print("Table ID:", receipt["table_id"])
    print("Saturation (acc >= 95%):", data["saturation"])
    print("By family (G7+Geom vs Qwen3-4B):")
    for fam in meta["families"]:
        print(f"  {fam:5s}: G7+Geom={data['by_family']['rl_g7_multimodel_geom'][fam]:+.4f} | Qwen3-4B={data['by_family']['qwen3_4b_prompted'][fam]:+.4f} | G1={data['by_family']['rl_g1_arm_a'][fam]:+.4f}")


if __name__ == "__main__":
    asyncio.run(main())
