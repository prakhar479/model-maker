"""Experiment G1: Deeper Level 1 H1 on All 24 Tasks x 3 Target Model Families + Qwen3-1.7B Prompted Maker.

Evaluates 72 strictly held-out (target_model, task) test pairs:
  - Targets: SmolLM2-135M (seen), SmolLM2-360M (unseen size), Qwen3-0.6B-Base (unseen family)
  - Tasks: 12 seen tasks (alg/fmt/cls/ext) + 12 unseen tasks (4 within-family + 8 unseen math/tool families)
  - Methods:
      1. random_arm_a          (uniform random recipe from G1_SPACE)
      2. conventional_lora     (mm.recipes.DEFAULT, steps=100)
      3. qwen3_1.7b_prompted   (real prompted Qwen/Qwen3-1.7B via mm.makers.prompted_recipe)
      4. heuristic_arm_a       (hand-crafted domain heuristic)
      5. rl_g1_arm_a           (GRPO-trained RL Model-Maker, 60 iterations on SmolLM2-135M x 12 seen tasks)
"""
from __future__ import annotations

import asyncio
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
from mm.hw import env_report, get_device, model_dtype, setup_runtime
from mm.makers import prompted_recipe
from mm.targets import LoadedTarget, load_causal_lm, load_tokenizer, prefetch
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

METHOD_META = [
    ("random_arm_a", "Random Arm A", colors.theme_gray),
    ("conventional_lora", "Conventional LoRA", colors.theme_orange),
    ("qwen3_1.7b_prompted", "Prompted Qwen3-1.7B", colors.theme_red),
    ("heuristic_arm_a", "Heuristic Arm A", colors.theme_purple),
    ("rl_g1_arm_a", "RL Model-Maker (Arm A)", colors.theme_blue),
]


class G1ArmAPolicy(nn.Module):
    """Expanded Level 1 RL policy over the 10-hyperparameter LoRA recipe space."""

    def __init__(self, context_dim: int = 16, hidden_dim: int = 64, name: str = "rl_g1_arm_a"):
        super().__init__()
        self.name = name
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


def sample_random_g1(rng: random.Random) -> dict[str, Any]:
    rec = dict(recipes.DEFAULT)
    rec["warmup_frac"] = 0.05
    for k in G1_KEYS:
        rec[k] = rng.choice(G1_SPACE[k])
    return rec


def heuristic_g1(task: Task) -> dict[str, Any]:
    rec = dict(recipes.DEFAULT)
    rec["warmup_frac"] = 0.05
    rec["n_train"] = 384
    rec["batch_size"] = 16
    rec["steps"] = 120
    rec["rank"] = 16
    rec["alpha_ratio"] = 2.0
    rec["modules"] = "all"
    rec["schedule"] = "cosine"
    rec["weight_decay"] = 0.01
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


@torch.no_grad()
def generate_qwen_prompted_recipes(
    cfg: dict[str, Any],
    tasks: dict[str, Task],
    out_dir: str,
    dev,
) -> dict[str, dict[str, Any]]:
    """Run real Qwen3-1.7B prompted maker once for all 72 (target, task) pairs."""
    cache_path = os.path.join(out_dir, "qwen_prompted_recipes.json")
    if os.path.exists(cache_path):
        return json.load(open(cache_path, encoding="utf-8"))

    pm_hf = cfg["prompted_maker"]["hf"]
    print(f"[G1] Phase 1: Generating prompted recipes with {pm_hf} for 72 (target, task) pairs...")
    tok = load_tokenizer(pm_hf)
    model = load_causal_lm(pm_hf, dtype=model_dtype()).to(dev)
    model.eval()

    pairs = []
    prompts = []
    for tname, tcfg in cfg["targets"].items():
        for tid, task in tasks.items():
            conv = prompted_recipe.build_conv(task.view(), tname, float(tcfg["params_m"]), n_examples=4)
            try:
                txt = tok.apply_chat_template(conv, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            except TypeError:
                txt = tok.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)
            pairs.append((tname, tid))
            prompts.append(txt)

    # Fast KV-cached batched greedy decode (no torch.isin!)
    bs = 12
    max_new = 140
    results: dict[str, dict[str, Any]] = {}
    parsed_ok = 0
    for s in tqdm(range(0, len(prompts), bs), desc="Qwen3-1.7B-Prompted"):
        chunk_p = prompts[s: s + bs]
        chunk_k = pairs[s: s + bs]
        enc = tok(chunk_p, return_tensors="pt", padding=True).to(dev)
        ids, mask = enc["input_ids"], enc["attention_mask"]
        finished = [False] * ids.shape[0]
        eos_id = tok.eos_token_id
        gen_toks = []
        pkv = None
        for step in range(max_new):
            inp = ids if step == 0 else nxt
            out = model(input_ids=inp, attention_mask=mask, past_key_values=pkv, use_cache=True)
            pkv = out.past_key_values
            nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            gen_toks.append(nxt.cpu())
            if eos_id is not None:
                nxt_l = gen_toks[-1].squeeze(-1).tolist()
                finished = [f or (t == eos_id) for f, t in zip(finished, nxt_l)]
                if all(finished):
                    break
            mask = torch.cat([mask, torch.ones_like(nxt)], dim=1)
        gen = torch.cat(gen_toks, dim=1)
        texts = [tok.decode(row, skip_special_tokens=True) for row in gen.tolist()]
        for (tname, tid), txt in zip(chunk_k, texts):
            rec, ok, fixed = prompted_recipe.parse(txt)
            # Cap steps/n_train to G1 budget for fair compute comparison
            rec["steps"] = min(int(rec["steps"]), 160)
            rec["n_train"] = min(int(rec["n_train"]), int(cfg["data"]["train_pool"]))
            parsed_ok += int(ok)
            results[f"{tname}|{tid}"] = {"recipe": rec, "parse_ok": ok, "n_fixed": fixed}

    print(f"[G1] Qwen3-1.7B prompted parse_ok: {parsed_ok}/{len(pairs)}")
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    del model, tok
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return results


def plot_g1_by_model(summary: dict[str, Any], out_dir: str) -> tuple[str, str]:
    groups = [
        ("smollm2-135m|seen", "SmolLM2-135M\nSeen (12)"),
        ("smollm2-135m|unseen", "SmolLM2-135M\nUnseen (12)"),
        ("smollm2-360m|seen", "SmolLM2-360M\nSeen (12)"),
        ("smollm2-360m|unseen", "SmolLM2-360M\nUnseen (12)"),
        ("qwen3-0.6b|seen", "Qwen3-0.6B\nSeen (12)"),
        ("qwen3-0.6b|unseen", "Qwen3-0.6B\nUnseen (12)"),
    ]
    x = np.arange(len(groups))
    width = 0.82 / len(METHOD_META)
    fig, ax = plt.subplots(figsize=(12.0, 4.8), constrained_layout=True)
    for i, (m_key, m_lbl, col) in enumerate(METHOD_META):
        vals = [summary[m_key]["by_group"][gk]["mean_reward"] for gk, _ in groups]
        offset = (i - (len(METHOD_META) - 1) / 2.0) * width
        ax.bar(x + offset, vals, width * 0.9, label=m_lbl, color=col, edgecolor="none")
    ax.axhline(0.0, color="#666666", linewidth=0.9, linestyle="--")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in groups], fontsize=9)
    ax.set_ylabel("Mean held-out exact-match gain  R = Acc(T', τ) − Acc(T, τ)")
    ax.set_title("Experiment G1: Held-Out Improvement Across 24 Tasks × 3 Model Families (72 Pairs)")
    ax.set_ylim(bottom=0.0, top=min(1.0, max(0.85, ax.get_ylim()[1] * 1.08)))
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=5, frameon=False, fontsize=8.8)
    qualia.style(fig)

    svg_path = os.path.join(out_dir, "fig_g1_comparison.svg")
    png_path = os.path.join(out_dir, "fig_g1_comparison.png")
    qualia.save_figure(fig, svg_path)
    fig.savefig(png_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return svg_path, png_path


def plot_g1_curve(history: list[dict[str, Any]], out_dir: str) -> tuple[str, str]:
    iters = [h["iter"] for h in history]
    mean_r = [h["mean_reward"] for h in history]
    best_r = [h["best_reward"] for h in history]
    ma = [statistics.mean(mean_r[max(0, i - 5): i + 1]) for i in range(len(mean_r))]
    fig, ax = plt.subplots(figsize=(8.0, 3.8), constrained_layout=True)
    ax.plot(iters, mean_r, color=colors.theme_blue, alpha=0.3, marker="o", markersize=3, label="Iter mean R_dev")
    ax.plot(iters, ma, color=colors.theme_blue, linewidth=2.2, label="6-iter moving avg")
    ax.plot(iters, best_r, color=colors.theme_green, linestyle="--", linewidth=1.4, alpha=0.8, label="Iter best-of-group")
    ax.axhline(0.0, color="#666666", linewidth=0.8, linestyle="--")
    ax.set_xlabel("GRPO iteration")
    ax.set_ylabel("Dev exact-match gain  R_dev")
    ax.set_title("Experiment G1: 60-Iteration GRPO Training Curve on SmolLM2-135M (12 Seen Tasks)")
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0.0, top=1.05)
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", frameon=True, fontsize=8.5)
    qualia.style(fig)

    svg_path = os.path.join(out_dir, "fig_g1_rl_curve.svg")
    png_path = os.path.join(out_dir, "fig_g1_rl_curve.png")
    qualia.save_figure(fig, svg_path)
    fig.savefig(png_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return svg_path, png_path


async def record_g1_tables(summary: dict, paired: dict) -> dict[str, str]:
    tbl = qualia.table(
        "g1-deep-l1-comparison",
        title="Experiment G1 held-out exact-match gain across 24 tasks and 3 LLMs",
        replace_own=True,
    )
    recs, rids = [], []
    for m_key, m_lbl, _ in METHOD_META:
        s = summary[m_key]
        bg = s["by_group"]
        recs.append({
            "method": m_key,
            "label": m_lbl,
            "overall_reward": float(s["overall_mean_reward"]),
            "overall_new_acc": float(s["overall_mean_new_acc"]),
            "unseen_reward": float(s["unseen_mean_reward"]),
            "hard_subset_reward": float(s["hard_subset_mean_reward"]),
            "smollm2_135m_seen": float(bg["smollm2-135m|seen"]["mean_reward"]),
            "smollm2_135m_unseen": float(bg["smollm2-135m|unseen"]["mean_reward"]),
            "smollm2_360m_seen": float(bg["smollm2-360m|seen"]["mean_reward"]),
            "smollm2_360m_unseen": float(bg["smollm2-360m|unseen"]["mean_reward"]),
            "qwen3_06b_seen": float(bg["qwen3-0.6b|seen"]["mean_reward"]),
            "qwen3_06b_unseen": float(bg["qwen3-0.6b|unseen"]["mean_reward"]),
        })
        rids.append(f"g1:{m_key}")
    r1 = await tbl.write(recs, row_ids=rids)
    await tbl.flush()

    ptbl = qualia.table(
        "g1-deep-l1-paired",
        title="Experiment G1 paired statistical tests (72 held-out pairs)",
        replace_own=True,
    )
    precs, prids = [], []
    for k, v in paired.items():
        precs.append({"comparison": k, **{kk: float(vv) for kk, vv in v.items()}})
        prids.append(f"g1p:{k}")
    r2 = await ptbl.write(precs, row_ids=prids)
    await ptbl.flush()
    return {"comparison_table_id": r1.get("table_id", ""), "paired_table_id": r2.get("table_id", "")}


def main(config_path: str = "batches/level1_g1_deep.yaml"):
    setup_runtime()
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    out_dir = cfg["results_dir"]
    os.makedirs(out_dir, exist_ok=True)
    dev = get_device()
    seed = int(cfg["seed"])
    rng = random.Random(seed)
    torch.manual_seed(seed)
    t0 = time.perf_counter()

    # Prefetch all 4 HF models once
    all_hf = [t["hf"] for t in cfg["targets"].values()] + [cfg["prompted_maker"]["hf"]]
    print(f"[G1] Device={dev} | Prefetching {len(all_hf)} models...")
    pf = prefetch(all_hf)
    print("[G1] Prefetch:", pf)

    dcfg = cfg["data"]
    seen_tids = list(cfg["tasks"]["seen"])
    unseen_tids = list(cfg["tasks"]["unseen"])
    all_tids = seen_tids + unseen_tids
    tasks: dict[str, Task] = {
        tid: build_task(tid, dcfg["train_pool"], dcfg["dev_n"], dcfg["test_n"], dcfg["seed"])
        for tid in all_tids
    }

    # Phase 1: Real prompted Qwen3-1.7B recipes
    qwen_recs = generate_qwen_prompted_recipes(cfg, tasks, out_dir, dev)

    # Phase 2: Train G1ArmAPolicy via 60-iter GRPO on SmolLM2-135M x 12 seen tasks
    rl_cfg = cfg["rl"]
    eval_bs = int(rl_cfg["eval_batch_size"])
    max_new = int(rl_cfg["max_new_tokens_cap"])
    time_cap = float(rl_cfg["time_cap_s"])

    t_135 = LoadedTarget("smollm2-135m", cfg["targets"]["smollm2-135m"]["hf"], recipes.R_MAX)
    pools_135 = {tid: mm_data.encode(t_135.tok, tasks[tid], tasks[tid].train) for tid in all_tids}
    lora.disable(t_135.handles)
    base_dev_135, ctx_135 = {}, {}
    for tid in all_tids:
        base_dev_135[tid], _ = lm_evaluate(t_135, tasks[tid], tasks[tid].dev, eval_bs, max_new, dev)
        ctx_135[tid] = extract_lm_task_features(t_135, tasks[tid].view())

    policy = G1ArmAPolicy(name="rl_g1_arm_a")
    opt = torch.optim.Adam(policy.parameters(), lr=float(rl_cfg["lr"]))
    history: list[dict[str, Any]] = []
    curve_path = os.path.join(out_dir, "train_curve.jsonl")
    if os.path.exists(curve_path):
        os.remove(curve_path)

    iters = int(rl_cfg["iterations"])
    tpi = int(rl_cfg["tasks_per_iter"])
    gsize = int(rl_cfg["group_size"])
    ent_coef = float(rl_cfg["entropy_coef"])
    proxy_mult = float(rl_cfg["proxy_budget_mult"])

    for it in tqdm(range(1, iters + 1), desc="G1-GRPO-60"):
        policy.train()
        batch_tids = rng.sample(seen_tids, k=min(tpi, len(seen_tids)))
        pg_losses, ent_terms, iter_rews, best_rews = [], [], [], []
        for tid in batch_tids:
            task = tasks[tid]
            ctx = ctx_135[tid]
            lps, ents, rews = [], [], []
            for g_idx in range(gsize):
                rec, lp, ent = policy.sample_recipe(ctx, deterministic=False)
                lm_train(t_135, pools_135[tid], rec, seed=it * 100 + g_idx, budget_mult=proxy_mult, time_cap_s=time_cap, device=dev)
                acc_d, _ = lm_evaluate(t_135, task, task.dev, eval_bs, max_new, dev)
                lps.append(lp)
                ents.append(ent)
                rews.append(float(acc_d - base_dev_135[tid]))
            iter_rews.extend(rews)
            best_rews.append(max(rews))
            r_t = torch.tensor(rews, dtype=torch.float32)
            std = r_t.std(unbiased=False)
            adv = (r_t - r_t.mean()) / (std + 1e-6) if float(std.item()) > 1e-6 else (r_t - r_t.mean())
            for lp, ent, a in zip(lps, ents, adv):
                pg_losses.append(-lp * a)
                ent_terms.append(ent)
        loss = torch.stack(pg_losses).mean() - ent_coef * torch.stack(ent_terms).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()

        row = {
            "iter": it,
            "mean_reward": round(statistics.mean(iter_rews), 5),
            "best_reward": round(statistics.mean(best_rews), 5),
            "entropy": round(float(torch.stack(ent_terms).mean().item()), 4),
            "elapsed_s": round(time.perf_counter() - t0, 1),
        }
        history.append(row)
        with open(curve_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

    ckpt_path = os.path.join(out_dir, "rl_g1_arm_a_v0.pt")
    torch.save({"state_dict": policy.state_dict(), "config": cfg}, ckpt_path)
    policy.eval()

    # Phase 3: Evaluate all 5 methods across all 3 models x 24 tasks = 72 held-out pairs
    eval_rows: list[dict[str, Any]] = []
    eval_mult = float(rl_cfg["eval_budget_mult"])

    def eval_target(tname: str, target_obj: LoadedTarget, pools_map, ctx_map):
        lora.disable(target_obj.handles)
        base_test = {}
        for tid in all_tids:
            base_test[tid], _ = lm_evaluate(target_obj, tasks[tid], tasks[tid].test, eval_bs, max_new, dev)
        for tid in tqdm(all_tids, desc=f"G1-Eval-{tname}"):
            task = tasks[tid]
            split_tag = "unseen" if tid in unseen_tids else "seen"
            group_key = f"{tname}|{split_tag}"
            b_acc = base_test[tid]
            with torch.no_grad():
                rec_rl, _, _ = policy.sample_recipe(ctx_map[tid], deterministic=True)
            rec_conv = dict(recipes.DEFAULT, steps=100, n_train=dcfg["train_pool"], batch_size=16)
            rec_qwen = qwen_recs[f"{tname}|{tid}"]["recipe"]
            method_recs = [
                ("random_arm_a", sample_random_g1(random.Random(seed + hash(f"{tname}|{tid}") % 100000))),
                ("conventional_lora", rec_conv),
                ("qwen3_1.7b_prompted", rec_qwen),
                ("heuristic_arm_a", heuristic_g1(task)),
                ("rl_g1_arm_a", rec_rl),
            ]
            for m_name, rec in method_recs:
                info = lm_train(target_obj, pools_map[tid], rec, seed=seed, budget_mult=eval_mult, time_cap_s=time_cap, device=dev)
                acc_te, _ = lm_evaluate(target_obj, task, task.test, eval_bs, max_new, dev)
                eval_rows.append({
                    "method": m_name, "target": tname, "task": tid, "family": task.family,
                    "task_split": split_tag, "model_seen": bool(cfg["targets"][tname]["seen"]),
                    "group": group_key, "base_acc": round(b_acc, 4), "new_acc": round(acc_te, 4),
                    "reward": round(acc_te - b_acc, 4), "train_s": info["train_s"],
                    "recipe": {k: rec.get(k) for k in G1_KEYS},
                })
        lora.disable(target_obj.handles)

    eval_target("smollm2-135m", t_135, pools_135, ctx_135)
    del t_135, pools_135
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    for tname in ("smollm2-360m", "qwen3-0.6b"):
        t_obj = LoadedTarget(tname, cfg["targets"][tname]["hf"], recipes.R_MAX)
        pools_obj = {tid: mm_data.encode(t_obj.tok, tasks[tid], tasks[tid].train) for tid in all_tids}
        lora.disable(t_obj.handles)
        ctx_obj = {tid: extract_lm_task_features(t_obj, tasks[tid].view()) for tid in all_tids}
        eval_target(tname, t_obj, pools_obj, ctx_obj)
        del t_obj, pools_obj
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    # Identify non-saturating hard subset: pairs where conventional_lora new_acc < 0.90
    hard_keys = {
        (r["target"], r["task"]) for r in eval_rows
        if r["method"] == "conventional_lora" and r["new_acc"] < 0.90
    }

    summary: dict[str, Any] = {}
    groups = sorted({r["group"] for r in eval_rows})
    for m_key, _, _ in METHOD_META:
        mr = [r for r in eval_rows if r["method"] == m_key]
        unseen_r = [r for r in mr if (r["task_split"] == "unseen" or not r["model_seen"])]
        hard_r = [r for r in mr if (r["target"], r["task"]) in hard_keys]
        bg = {}
        for g in groups:
            gr = [r for r in mr if r["group"] == g]
            bg[g] = {
                "mean_reward": round(statistics.mean([x["reward"] for x in gr]), 4),
                "mean_new_acc": round(statistics.mean([x["new_acc"] for x in gr]), 4),
            }
        summary[m_key] = {
            "overall_mean_reward": round(statistics.mean([x["reward"] for x in mr]), 4),
            "overall_mean_new_acc": round(statistics.mean([x["new_acc"] for x in mr]), 4),
            "overall_mean_base_acc": round(statistics.mean([x["base_acc"] for x in mr]), 4),
            "unseen_mean_reward": round(statistics.mean([x["reward"] for x in unseen_r]), 4),
            "hard_subset_mean_reward": round(statistics.mean([x["reward"] for x in hard_r]), 4) if hard_r else 0.0,
            "n_hard_pairs": len(hard_r),
            "by_group": bg,
        }

    # Paired statistical tests on all 72 pairs AND on non-saturating hard subset
    by_m = {m: {(r["target"], r["task"]): r["reward"] for r in eval_rows if r["method"] == m} for m, _, _ in METHOD_META}
    paired = {}
    for scope, key_set in [("all72", sorted(by_m["rl_g1_arm_a"].keys())), ("hard", sorted(hard_keys))]:
        for comp in ("qwen3_1.7b_prompted", "heuristic_arm_a", "conventional_lora", "random_arm_a"):
            xa = np.array([by_m["rl_g1_arm_a"][k] for k in key_set])
            xb = np.array([by_m[comp][k] for k in key_set])
            diff = xa - xb
            _, p_t = stats.ttest_rel(xa, xb)
            try:
                _, p_w = stats.wilcoxon(diff)
            except ValueError:
                p_w = 1.0
            paired[f"rl_vs_{comp}_{scope}"] = {
                "n_pairs": len(key_set),
                "mean_diff": round(float(diff.mean()), 4),
                "win_rate": round(float((diff > 0).mean()), 4),
                "tie_rate": round(float((diff == 0).mean()), 4),
                "p_ttest": round(float(p_t), 6) if np.isfinite(p_t) else 1.0,
                "p_wilcoxon": round(float(p_w), 6),
            }

    with open(os.path.join(out_dir, "eval_rows.jsonl"), "w", encoding="utf-8") as f:
        for r in eval_rows:
            f.write(json.dumps(r) + "\n")

    svg1, png1 = plot_g1_by_model(summary, out_dir)
    svg2, png2 = plot_g1_curve(history, out_dir)
    table_ids = asyncio.run(record_g1_tables(summary, paired))

    report = {
        "name": cfg["name"],
        "env": env_report(),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "n_eval_pairs": len(all_tids) * len(cfg["targets"]),
        "n_hard_pairs": len(hard_keys),
        "checkpoint": ckpt_path,
        "summary": summary,
        "paired_tests": paired,
        "table_ids": table_ids,
        "figures": {"comparison": [svg1, png1], "curve": [svg2, png2]},
    }
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n=== EXPERIMENT G1 SUMMARY (72 HELD-OUT PAIRS) ===")
    print(f"Elapsed: {report['elapsed_s']}s | Hard pairs: {len(hard_keys)}/72 | Tables: {table_ids}")
    for m_key, m_lbl, _ in METHOD_META:
        s = summary[m_key]
        print(
            f"  {m_lbl:24s} | all72 R={s['overall_mean_reward']:+.4f} (acc={s['overall_mean_new_acc']:.4f}) "
            f"| unseen R={s['unseen_mean_reward']:+.4f} | hard({len(hard_keys)}) R={s['hard_subset_mean_reward']:+.4f}"
        )
    print("\n=== PAIRED TESTS ===")
    for k, v in paired.items():
        print(f"  {k:36s} | diff={v['mean_diff']:+.4f} win={v['win_rate']:.1%} tie={v['tie_rate']:.1%} p_t={v['p_ttest']:.5f} p_w={v['p_wilcoxon']:.5f}")


if __name__ == "__main__":
    main()
