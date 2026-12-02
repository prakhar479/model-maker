"""Run Level 0 (H1) experiment, record Qualia runtime tables, and generate figures."""
from __future__ import annotations

import asyncio
import json
import os
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

import qualia
from qualia import colors

from mm.framework.experiments import run_level0_h1


METHOD_META = [
    ("random_arm_a", "Random Arm A", colors.theme_gray),
    ("conventional_lora", "Conventional LoRA", colors.theme_orange),
    ("prompted_baseline_arm_a", "Prompted Baseline (Arm A)", colors.theme_purple),
    ("rl_arm_a", "RL Model-Maker (Arm A)", colors.theme_blue),
    ("random_arm_b", "Random Arm B", colors.theme_brown),
    ("rl_arm_b_tokens", "RL Weight-Token (Arm B2)", colors.theme_cyan),
    ("rl_arm_b_hypernet", "RL Hypernet (Arm B1)", colors.theme_green),
    ("rl_arm_b_hypernet_warm15", "RL Hypernet + 15 LoRA steps", colors.theme_red),
]


def compute_paired_tests(eval_rows_path: str) -> dict[str, dict[str, float]]:
    rows = [json.loads(line) for line in open(eval_rows_path, encoding="utf-8")]
    # Average over rl_seeds per (method, model_id, task_id, regime)
    by_method: dict[str, dict[tuple[str, str], float]] = {}
    counts: dict[str, dict[tuple[str, str], list[float]]] = {}
    for r in rows:
        m = r["maker_name"]
        key = (r["model_id"], r["task_id"])
        counts.setdefault(m, {}).setdefault(key, []).append(float(r["reward"]))
    for m, d in counts.items():
        by_method[m] = {k: sum(v) / len(v) for k, v in d.items()}

    comparisons = [
        ("rl_arm_a", "prompted_baseline_arm_a"),
        ("rl_arm_a", "conventional_lora"),
        ("rl_arm_a", "random_arm_a"),
        ("rl_arm_b_hypernet", "random_arm_b"),
        ("rl_arm_b_tokens", "random_arm_b"),
        ("rl_arm_b_hypernet_warm15", "conventional_lora"),
    ]
    out = {}
    for a, b in comparisons:
        if a not in by_method or b not in by_method:
            continue
        keys = sorted(set(by_method[a]) & set(by_method[b]))
        xa = np.array([by_method[a][k] for k in keys])
        xb = np.array([by_method[b][k] for k in keys])
        diff = xa - xb
        t_stat, p_t = stats.ttest_rel(xa, xb)
        try:
            _, p_w = stats.wilcoxon(diff)
        except ValueError:
            p_w = 1.0
        out[f"{a}_vs_{b}"] = {
            "n_pairs": len(keys),
            "mean_diff": round(float(diff.mean()), 4),
            "win_rate": round(float((diff > 0).mean()), 4),
            "t_stat": round(float(t_stat), 4),
            "p_ttest": round(float(p_t), 6),
            "p_wilcoxon": round(float(p_w), 6),
        }
    return out


def plot_h1_comparison(summary: dict, out_dir: str) -> tuple[str, str]:
    regimes = [
        ("test_seen_fam_seen_arch", "Seen tasks\nSeen archs"),
        ("test_unseen_fam_seen_arch", "Unseen tasks\nSeen archs"),
        ("test_seen_fam_unseen_arch", "Seen tasks\nUnseen archs"),
        ("test_unseen_fam_unseen_arch", "Unseen tasks\nUnseen archs"),
    ]
    present = [(k, lbl, col) for k, lbl, col in METHOD_META if k in summary]
    x = np.arange(len(regimes))
    width = 0.82 / max(len(present), 1)

    fig, ax = plt.subplots(figsize=(10.5, 4.8), constrained_layout=True)
    for i, (m_key, m_lbl, col) in enumerate(present):
        means = [summary[m_key]["by_regime"][rk]["mean_reward"] for rk, _ in regimes]
        stds = [summary[m_key]["by_regime"][rk]["std_reward"] for rk, _ in regimes]
        offset = (i - (len(present) - 1) / 2.0) * width
        ax.bar(
            x + offset, means, width * 0.9, yerr=stds, capsize=2.5,
            label=m_lbl, color=col, edgecolor="none", error_kw={"elinewidth": 1.0},
        )

    ax.axhline(0.0, color="#666666", linewidth=0.9, linestyle="--")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in regimes])
    ax.set_ylabel("Mean held-out reward  R = S(T', τ) − S(T, τ)")
    ax.set_title("Level 0 (H1): Held-Out Target Improvement Across Generalization Regimes")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=4, frameon=False, fontsize=8.5)
    qualia.style(fig)

    svg_path = os.path.join(out_dir, "fig_h1_comparison.svg")
    png_path = os.path.join(out_dir, "fig_h1_comparison.png")
    qualia.save_figure(fig, svg_path)
    fig.savefig(png_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return svg_path, png_path


def plot_learning_curves(curves_path: str, out_dir: str) -> tuple[str, str]:
    rows = [json.loads(line) for line in open(curves_path, encoding="utf-8")]
    specs = [
        ("rl_arm_a", "RL Arm A (Training Recipe)", colors.theme_blue),
        ("rl_arm_b_hypernet", "RL Arm B1 (LoRA Hypernet)", colors.theme_green),
        ("rl_arm_b_tokens", "RL Arm B2 (Weight-Token Decoder)", colors.theme_cyan),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.6), sharey=True, constrained_layout=True)
    for ax, (m_key, title, col) in zip(axes, specs):
        m_rows = [r for r in rows if r["method"] == m_key and "val_reward" in r]
        iters = sorted({r["iter"] for r in m_rows})
        means, stds = [], []
        for it in iters:
            vals = [r["val_reward"] for r in m_rows if r["iter"] == it]
            means.append(statistics.mean(vals))
            stds.append(statistics.stdev(vals) if len(vals) > 1 else 0.0)
        it_arr = np.array(iters)
        m_arr = np.array(means)
        s_arr = np.array(stds)
        ax.plot(it_arr, m_arr, color=col, linewidth=2.0, marker="o", markersize=4)
        ax.fill_between(it_arr, m_arr - s_arr, m_arr + s_arr, color=col, alpha=0.18)
        ax.axhline(0.0, color="#666666", linewidth=0.8, linestyle="--")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("GRPO iteration")
        ax.set_xlim(left=0)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Validation reward  R = S(T', τ) − S(T, τ)")
    fig.suptitle("Level 0 RL Training Curves (Mean ± SD Across 3 Seeds)", fontsize=11.5)
    qualia.style(fig)

    svg_path = os.path.join(out_dir, "fig_h1_learning_curves.svg")
    png_path = os.path.join(out_dir, "fig_h1_learning_curves.png")
    qualia.save_figure(fig, svg_path)
    fig.savefig(png_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return svg_path, png_path


async def record_tables(report: dict, paired: dict, curves_path: str) -> dict[str, str]:
    tbl = qualia.table("level0-h1-comparison", title="Level 0 H1 held-out reward by method", replace_own=True)
    records = []
    row_ids = []
    for m_key, m_lbl, _ in METHOD_META:
        if m_key not in report["summary"]:
            continue
        s = report["summary"][m_key]
        br = s["by_regime"]
        records.append({
            "method": m_key,
            "label": m_lbl,
            "overall_reward": float(s["overall_mean_reward"]),
            "overall_std": float(s["overall_std_reward"]),
            "unseen_reward": float(s["unseen_mean_reward"]),
            "unseen_std": float(s["unseen_std_reward"]),
            "seen_fam_seen_arch": float(br["test_seen_fam_seen_arch"]["mean_reward"]),
            "unseen_fam_seen_arch": float(br["test_unseen_fam_seen_arch"]["mean_reward"]),
            "seen_fam_unseen_arch": float(br["test_seen_fam_unseen_arch"]["mean_reward"]),
            "unseen_fam_unseen_arch": float(br["test_unseen_fam_unseen_arch"]["mean_reward"]),
            "mean_new_score": float(s["overall_mean_new_score"]),
            "valid_rate": float(s["valid_rate"]),
        })
        row_ids.append(f"l0:{m_key}")
    receipt = await tbl.write(records, row_ids=row_ids)
    await tbl.flush()

    ptbl = qualia.table("level0-h1-paired-tests", title="Level 0 H1 paired statistical comparisons", replace_own=True)
    p_recs, p_ids = [], []
    for cname, vals in paired.items():
        p_recs.append({"comparison": cname, **{k: float(v) for k, v in vals.items()}})
        p_ids.append(f"pair:{cname}")
    p_receipt = await ptbl.write(p_recs, row_ids=p_ids)
    await ptbl.flush()

    return {"comparison_table_id": receipt.get("table_id", ""), "paired_table_id": p_receipt.get("table_id", "")}


def main():
    import sys

    out_dir = "results/level0_h1"
    if "--from-saved" in sys.argv:
        report = json.load(open(os.path.join(out_dir, "summary.json"), encoding="utf-8"))
        paired = compute_paired_tests(os.path.join(out_dir, "eval_rows.jsonl"))
        report["paired_tests"] = paired
    else:
        report = run_level0_h1("batches/level0_h1.yaml")
        paired = compute_paired_tests(os.path.join(out_dir, "eval_rows.jsonl"))
        report["paired_tests"] = paired
        with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

    svg1, png1 = plot_h1_comparison(report["summary"], out_dir)
    svg2, png2 = plot_learning_curves(os.path.join(out_dir, "train_curves.jsonl"), out_dir)
    table_ids = asyncio.run(record_tables(report, paired, os.path.join(out_dir, "train_curves.jsonl")))

    print("=== LEVEL 0 H1 SUMMARY ===")
    print(f"Elapsed: {report['elapsed_s']}s | Train pairs: {report['n_train_pairs']} | Test pairs: {report['n_test_pairs']}")
    for m_key, m_lbl, _ in METHOD_META:
        if m_key in report["summary"]:
            s = report["summary"][m_key]
            print(
                f"  {m_lbl:30s} | overall R = {s['overall_mean_reward']:+.4f} +/- {s['overall_std_reward']:.4f} "
                f"| unseen R = {s['unseen_mean_reward']:+.4f} +/- {s['unseen_std_reward']:.4f} "
                f"| new_score = {s['overall_mean_new_score']:.4f}"
            )
    print("\n=== PAIRED TESTS ===")
    for k, v in paired.items():
        print(f"  {k:40s} | diff={v['mean_diff']:+.4f} win={v['win_rate']:.2%} p_t={v['p_ttest']:.5f} p_w={v['p_wilcoxon']:.5f}")
    print("\n=== ARM B3 TEXT CHECK ===", report["arm_b3_text_check"])
    print("\n=== TABLE IDS ===", table_ids)
    print("Figures:", svg1, png1, svg2, png2)


if __name__ == "__main__":
    main()
