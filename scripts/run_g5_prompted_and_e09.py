"""Experiment G5: Stronger Real Prompted LLM Baseline (Qwen3-4B) + E09 Real LLM Text-Based Weight Writing (Arm B3).

Part A (Qwen3-4B Prompted Maker on 72 pairs):
  - Generates LoRA recipes via mm.makers.prompted_recipe.build_conv + parse for all 72
    (target, task) pairs in batches/level1_g1_deep.yaml (SmolLM2-135M, SmolLM2-360M,
    Qwen3-0.6B-Base x 24 tasks), using fast KV-cached batched greedy decode (no model.generate / torch.isin).
  - Evaluates all 72 Qwen3-4B recipes on held-out Task.test (test_n=64, budget_mult=1.0,
    steps<=160, n_train<=384, seed=42) matching Experiment G1.

Part B (E09 Real LLM Text-Based Weight Writing — Arm B3):
  - Evaluates BOTH Qwen/Qwen3-1.7B and Qwen/Qwen3-4B on all 7 functions in mm.weightspace.tiny
    (linear, quadratic, sine, abs, relu, sum2, prod2; Baselines(fid, sgd_steps=500, n_seeds=3)).
  - 4 samples per function, temperature=0.7, max_new_tokens=450, KV-cached sampling without torch.isin.
  - Checks the E09 Gate: fraction of parsed samples beating random init >= 50%.
"""
from __future__ import annotations

import asyncio
import gc
import json
import os
import statistics
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from tqdm import tqdm

import qualia
from qualia import colors

from mm import data as mm_data
from mm import lora, recipes
from mm.evaluate import evaluate as lm_evaluate
from mm.executors.recipe_lora import train as lm_train
from mm.hw import env_report, get_device, model_dtype, setup_runtime
from mm.makers import prompted_recipe
from mm.makers.llm import strip_think
from mm.targets import LoadedTarget, load_causal_lm, load_tokenizer, prefetch
from mm.tasks.suite import Task, build_task
from mm.weightspace import tiny as ws


OUT_DIR = "results/g5_prompted_e09"
G1_CONFIG = "batches/level1_g1_deep.yaml"
G1_KEYS = [
    "lr", "steps", "rank", "alpha_ratio", "modules",
    "selection", "weight_decay", "schedule", "batch_size", "n_train",
]


def _format_chat(tok, conv: list[dict[str, str]]) -> str:
    try:
        return tok.apply_chat_template(
            conv, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        return tok.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)


def _sample_next_token(logits: torch.Tensor, temperature: float, top_p: float = 0.95) -> torch.Tensor:
    """Nucleus/temperature sampling without torch.isin."""
    if temperature <= 0.0:
        return logits.argmax(dim=-1, keepdim=True)
    scaled = logits.float() / float(temperature)
    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(scaled, descending=True, dim=-1)
        probs = torch.softmax(sorted_logits, dim=-1)
        cum_probs = torch.cumsum(probs, dim=-1)
        remove_mask = cum_probs > top_p
        remove_mask[..., 1:] = remove_mask[..., :-1].clone()
        remove_mask[..., 0] = False
        sorted_logits = sorted_logits.masked_fill(remove_mask, float("-inf"))
        sampled_sorted = torch.multinomial(torch.softmax(sorted_logits, dim=-1), num_samples=1)
        return sorted_idx.gather(-1, sampled_sorted)
    probs = torch.softmax(scaled, dim=-1)
    return torch.multinomial(probs, num_samples=1)


@torch.inference_mode()
def kv_batched_decode(
    model,
    tok,
    prompts: list[str],
    dev: torch.device,
    batch_size: int,
    max_new_tokens: int,
    temperature: float = 0.0,
    top_p: float = 0.95,
    desc: str = "Decode",
    seed: int = 42,
) -> list[str]:
    """Fast KV-cached batched decode (greedy if temperature==0 else top-p sampling).

    Avoids model.generate() and torch.isin() entirely.
    """
    torch.manual_seed(seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    eos_ids: set[int] = set()
    if tok.eos_token_id is not None:
        if isinstance(tok.eos_token_id, int):
            eos_ids.add(tok.eos_token_id)
        else:
            eos_ids.update(int(x) for x in tok.eos_token_id)
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        eos_ids.add(im_end)

    outputs: list[str] = []
    for s in tqdm(range(0, len(prompts), batch_size), desc=desc):
        chunk = prompts[s: s + batch_size]
        enc = tok(chunk, return_tensors="pt", padding=True).to(dev)
        ids, mask = enc["input_ids"], enc["attention_mask"]
        bsz = ids.shape[0]
        finished = [False] * bsz
        gen_toks: list[torch.Tensor] = []
        pkv = None
        nxt = None
        for step in range(max_new_tokens):
            inp = ids if step == 0 else nxt
            out = model(input_ids=inp, attention_mask=mask, past_key_values=pkv, use_cache=True)
            pkv = out.past_key_values
            nxt = _sample_next_token(out.logits[:, -1, :], temperature=temperature, top_p=top_p)
            nxt_cpu = nxt.cpu()
            gen_toks.append(nxt_cpu)
            if eos_ids:
                nxt_list = nxt_cpu.squeeze(-1).tolist()
                finished = [f or (t in eos_ids) for f, t in zip(finished, nxt_list)]
                if all(finished):
                    break
            mask = torch.cat([mask, torch.ones((bsz, 1), dtype=mask.dtype, device=dev)], dim=1)
        gen = torch.cat(gen_toks, dim=1).tolist()
        for row in gen:
            # Trim at first eos token
            trimmed = []
            for tid in row:
                if tid in eos_ids:
                    break
                trimmed.append(tid)
            txt = tok.decode(trimmed, skip_special_tokens=True)
            outputs.append(strip_think(txt).strip())
    return outputs


def run_qwen4b_generations(
    cfg: dict[str, Any],
    tasks: dict[str, Task],
    out_dir: str,
    dev: torch.device,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Load Qwen/Qwen3-4B once to produce both Part A recipes (72 pairs) and Part B E09 samples (7x4=28)."""
    rec_cache = os.path.join(out_dir, "qwen4b_recipes.json")
    e09_cache = os.path.join(out_dir, "e09_raw_qwen3_4b.json")
    need_rec = not os.path.exists(rec_cache)
    need_e09 = not os.path.exists(e09_cache)

    if not need_rec and not need_e09:
        return (
            json.load(open(rec_cache, encoding="utf-8")),
            json.load(open(e09_cache, encoding="utf-8")),
        )

    hf_id = "Qwen/Qwen3-4B"
    print(f"[G5] Loading {hf_id} once for Part A recipes + Part B E09 samples...")
    tok = load_tokenizer(hf_id)
    model = load_causal_lm(hf_id, dtype=model_dtype()).to(dev)
    model.eval()

    if need_rec:
        pairs = []
        prompts = []
        for tname, tcfg in cfg["targets"].items():
            for tid, task in tasks.items():
                conv = prompted_recipe.build_conv(
                    task.view(), tname, float(tcfg["params_m"]), n_examples=4
                )
                pairs.append((tname, tid))
                prompts.append(_format_chat(tok, conv))

        texts = kv_batched_decode(
            model, tok, prompts, dev,
            batch_size=12, max_new_tokens=160, temperature=0.0,
            desc="PartA-Qwen3-4B-Recipes", seed=int(cfg["seed"]),
        )
        rec_results: dict[str, dict[str, Any]] = {}
        parsed_ok = 0
        for (tname, tid), txt in zip(pairs, texts):
            rec, ok, fixed = prompted_recipe.parse(txt)
            rec["steps"] = min(int(rec["steps"]), 160)
            rec["n_train"] = min(int(rec["n_train"]), int(cfg["data"]["train_pool"]))
            parsed_ok += int(ok)
            rec_results[f"{tname}|{tid}"] = {
                "recipe": rec, "parse_ok": ok, "n_fixed": fixed, "raw": txt[:1000],
            }
        print(f"[G5-A] Qwen3-4B recipes parse_ok: {parsed_ok}/{len(pairs)}")
        with open(rec_cache, "w", encoding="utf-8") as f:
            json.dump(rec_results, f, indent=2)
    else:
        rec_results = json.load(open(rec_cache, encoding="utf-8"))

    if need_e09:
        fids = list(ws.FUNCS.keys())
        n_samples = 4
        prompts = []
        meta = []
        for fid in fids:
            conv = ws.build_conv(fid, seed=7)
            p_txt = _format_chat(tok, conv)
            for s_idx in range(n_samples):
                prompts.append(p_txt)
                meta.append((fid, s_idx))
        texts = kv_batched_decode(
            model, tok, prompts, dev,
            batch_size=14, max_new_tokens=450, temperature=0.7, top_p=0.95,
            desc="PartB-E09-Qwen3-4B", seed=42,
        )
        e09_raw = [
            {"maker": "qwen3-4b", "func": fid, "sample": s_idx, "raw": txt}
            for (fid, s_idx), txt in zip(meta, texts)
        ]
        with open(e09_cache, "w", encoding="utf-8") as f:
            json.dump(e09_raw, f, indent=2)
    else:
        e09_raw = json.load(open(e09_cache, encoding="utf-8"))

    del model, tok
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return rec_results, e09_raw


def run_qwen17b_e09_generations(out_dir: str, dev: torch.device) -> list[dict[str, Any]]:
    """Load Qwen/Qwen3-1.7B once for Part B E09 samples (7 functions x 4 samples = 28)."""
    e09_cache = os.path.join(out_dir, "e09_raw_qwen3_1.7b.json")
    if os.path.exists(e09_cache):
        return json.load(open(e09_cache, encoding="utf-8"))

    hf_id = "Qwen/Qwen3-1.7B"
    print(f"[G5-B] Loading {hf_id} for E09 samples...")
    tok = load_tokenizer(hf_id)
    model = load_causal_lm(hf_id, dtype=model_dtype()).to(dev)
    model.eval()

    fids = list(ws.FUNCS.keys())
    n_samples = 4
    prompts = []
    meta = []
    for fid in fids:
        conv = ws.build_conv(fid, seed=7)
        p_txt = _format_chat(tok, conv)
        for s_idx in range(n_samples):
            prompts.append(p_txt)
            meta.append((fid, s_idx))

    texts = kv_batched_decode(
        model, tok, prompts, dev,
        batch_size=14, max_new_tokens=450, temperature=0.7, top_p=0.95,
        desc="PartB-E09-Qwen3-1.7B", seed=42,
    )
    e09_raw = [
        {"maker": "qwen3-1.7b", "func": fid, "sample": s_idx, "raw": txt}
        for (fid, s_idx), txt in zip(meta, texts)
    ]
    with open(e09_cache, "w", encoding="utf-8") as f:
        json.dump(e09_raw, f, indent=2)

    del model, tok
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return e09_raw


def evaluate_part_a(
    cfg: dict[str, Any],
    tasks: dict[str, Task],
    qwen4b_recs: dict[str, dict[str, Any]],
    out_dir: str,
    dev: torch.device,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Evaluate all 72 Qwen3-4B recipes on held-out Task.test matching G1's exact protocol."""
    rows_path = os.path.join(out_dir, "qwen4b_eval_rows.jsonl")
    seen_tids = list(cfg["tasks"]["seen"])
    unseen_tids = list(cfg["tasks"]["unseen"])
    all_tids = seen_tids + unseen_tids
    seed = int(cfg["seed"])
    rl_cfg = cfg["rl"]
    eval_bs = int(rl_cfg["eval_batch_size"])
    max_new = int(rl_cfg["max_new_tokens_cap"])
    time_cap = float(rl_cfg["time_cap_s"])
    eval_mult = float(rl_cfg["eval_budget_mult"])

    # Resume support by (target, task)
    eval_rows: list[dict[str, Any]] = []
    done_keys: set[tuple[str, str]] = set()
    if os.path.exists(rows_path):
        with open(rows_path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    eval_rows.append(r)
                    done_keys.add((r["target"], r["task"]))

    for tname, tcfg in cfg["targets"].items():
        todo_tids = [tid for tid in all_tids if (tname, tid) not in done_keys]
        if not todo_tids:
            continue
        t_obj = LoadedTarget(tname, tcfg["hf"], recipes.R_MAX)
        pools = {tid: mm_data.encode(t_obj.tok, tasks[tid], tasks[tid].train) for tid in todo_tids}
        lora.disable(t_obj.handles)
        base_test = {}
        for tid in todo_tids:
            base_test[tid], _ = lm_evaluate(t_obj, tasks[tid], tasks[tid].test, eval_bs, max_new, dev)

        for tid in tqdm(todo_tids, desc=f"PartA-Eval-{tname}"):
            task = tasks[tid]
            split_tag = "unseen" if tid in unseen_tids else "seen"
            group_key = f"{tname}|{split_tag}"
            b_acc = base_test[tid]
            entry = qwen4b_recs[f"{tname}|{tid}"]
            rec = entry["recipe"]
            info = lm_train(
                t_obj, pools[tid], rec,
                seed=seed, budget_mult=eval_mult, time_cap_s=time_cap, device=dev,
            )
            acc_te, _ = lm_evaluate(t_obj, task, task.test, eval_bs, max_new, dev)
            row = {
                "method": "qwen3_4b_prompted",
                "target": tname,
                "task": tid,
                "family": task.family,
                "task_split": split_tag,
                "model_seen": bool(tcfg["seen"]),
                "group": group_key,
                "base_acc": round(b_acc, 4),
                "new_acc": round(acc_te, 4),
                "reward": round(acc_te - b_acc, 4),
                "parse_ok": bool(entry["parse_ok"]),
                "n_fixed": int(entry["n_fixed"]),
                "train_s": info["train_s"],
                "recipe": {k: rec.get(k) for k in G1_KEYS},
            }
            eval_rows.append(row)
            with open(rows_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")

        lora.disable(t_obj.handles)
        del t_obj, pools
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    # Aggregate Part A summary
    groups_order = [
        "smollm2-135m|seen", "smollm2-135m|unseen",
        "smollm2-360m|seen", "smollm2-360m|unseen",
        "qwen3-0.6b|seen", "qwen3-0.6b|unseen",
    ]
    by_group: dict[str, dict[str, Any]] = {}
    for g in groups_order:
        gr = [r for r in eval_rows if r["group"] == g]
        by_group[g] = {
            "n": len(gr),
            "mean_reward": round(statistics.mean([x["reward"] for x in gr]), 4),
            "mean_new_acc": round(statistics.mean([x["new_acc"] for x in gr]), 4),
            "mean_base_acc": round(statistics.mean([x["base_acc"] for x in gr]), 4),
            "parse_ok_rate": round(statistics.mean([1.0 if x["parse_ok"] else 0.0 for x in gr]), 4),
        }

    unseen_rows = [r for r in eval_rows if (r["task_split"] == "unseen" or not r["model_seen"])]
    seen_task_rows = [r for r in eval_rows if r["task_split"] == "seen"]
    unseen_task_rows = [r for r in eval_rows if r["task_split"] == "unseen"]
    part_a_summary = {
        "n_pairs": len(eval_rows),
        "overall": {
            "n": len(eval_rows),
            "mean_reward": round(statistics.mean([x["reward"] for x in eval_rows]), 4),
            "mean_new_acc": round(statistics.mean([x["new_acc"] for x in eval_rows]), 4),
            "mean_base_acc": round(statistics.mean([x["base_acc"] for x in eval_rows]), 4),
            "parse_ok_rate": round(statistics.mean([1.0 if x["parse_ok"] else 0.0 for x in eval_rows]), 4),
        },
        "unseen_any": {
            "n": len(unseen_rows),
            "mean_reward": round(statistics.mean([x["reward"] for x in unseen_rows]), 4),
            "mean_new_acc": round(statistics.mean([x["new_acc"] for x in unseen_rows]), 4),
            "parse_ok_rate": round(statistics.mean([1.0 if x["parse_ok"] else 0.0 for x in unseen_rows]), 4),
        },
        "seen_tasks_all_models": {
            "n": len(seen_task_rows),
            "mean_reward": round(statistics.mean([x["reward"] for x in seen_task_rows]), 4),
            "mean_new_acc": round(statistics.mean([x["new_acc"] for x in seen_task_rows]), 4),
            "parse_ok_rate": round(statistics.mean([1.0 if x["parse_ok"] else 0.0 for x in seen_task_rows]), 4),
        },
        "unseen_tasks_all_models": {
            "n": len(unseen_task_rows),
            "mean_reward": round(statistics.mean([x["reward"] for x in unseen_task_rows]), 4),
            "mean_new_acc": round(statistics.mean([x["new_acc"] for x in unseen_task_rows]), 4),
            "parse_ok_rate": round(statistics.mean([1.0 if x["parse_ok"] else 0.0 for x in unseen_task_rows]), 4),
        },
        "by_group": by_group,
    }
    return eval_rows, part_a_summary


def evaluate_part_b(
    raw_rows: list[dict[str, Any]],
    out_dir: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Score all E09 samples on CPU against Baselines(fid, sgd_steps=500, n_seeds=3)."""
    fids = list(ws.FUNCS.keys())
    print("[G5-B] Computing E09 CPU Baselines (sgd_steps=500, n_seeds=3) for 7 functions...")
    baselines = {fid: ws.Baselines(fid, sgd_steps=500, n_seeds=3) for fid in tqdm(fids, desc="E09-Baselines")}

    scored_rows: list[dict[str, Any]] = []
    for item in tqdm(raw_rows, desc="E09-Scoring"):
        fid = item["func"]
        r = ws.score(fid, item["raw"], baselines[fid])
        r.update({
            "maker": item["maker"],
            "sample": int(item["sample"]),
            "raw": item["raw"][:1200],
        })
        scored_rows.append(r)

    rows_path = os.path.join(out_dir, "e09_rows.jsonl")
    with open(rows_path, "w", encoding="utf-8") as f:
        for r in scored_rows:
            f.write(json.dumps(r) + "\n")

    makers = ["qwen3-1.7b", "qwen3-4b"]
    by_maker_func: dict[str, dict[str, Any]] = {}
    by_maker: dict[str, dict[str, Any]] = {}
    for m in makers:
        mr = [r for r in scored_rows if r["maker"] == m]
        parsed_m = [r for r in mr if r["parse"] == "ok"]
        n_parsed_m = len(parsed_m)
        beats_rand_parsed = (
            statistics.mean([1.0 if r["beats_rand_init"] else 0.0 for r in parsed_m])
            if n_parsed_m else 0.0
        )
        beats_zero_parsed = (
            statistics.mean([1.0 if r["beats_zero"] else 0.0 for r in parsed_m])
            if n_parsed_m else 0.0
        )
        warm_helps_parsed = (
            statistics.mean([1.0 if r["warm_start_helps"] else 0.0 for r in parsed_m])
            if n_parsed_m else 0.0
        )
        mean_r2_parsed = (
            statistics.mean([float(r["r2"]) for r in parsed_m])
            if n_parsed_m else float("nan")
        )
        median_r2_parsed = (
            statistics.median([float(r["r2"]) for r in parsed_m])
            if n_parsed_m else float("nan")
        )
        mean_sgd_equiv = (
            statistics.mean([float(r["sgd_equiv_steps"]) for r in parsed_m])
            if n_parsed_m else 0.0
        )
        by_maker[m] = {
            "n_samples": len(mr),
            "n_parsed": n_parsed_m,
            "parse_rate": round(n_parsed_m / max(len(mr), 1), 4),
            "beats_rand_rate_of_parsed": round(beats_rand_parsed, 4),
            "beats_rand_rate_of_all": round(sum(1 for r in parsed_m if r["beats_rand_init"]) / max(len(mr), 1), 4),
            "beats_zero_rate_of_parsed": round(beats_zero_parsed, 4),
            "warm_helps_rate_of_parsed": round(warm_helps_parsed, 4),
            "mean_r2": round(mean_r2_parsed, 4) if np.isfinite(mean_r2_parsed) else None,
            "median_r2": round(median_r2_parsed, 4) if np.isfinite(median_r2_parsed) else None,
            "mean_sgd_equiv_steps": round(mean_sgd_equiv, 2),
            "gate_pass": bool(n_parsed_m > 0 and beats_rand_parsed >= 0.50),
        }

        by_maker_func[m] = {}
        for fid in fids:
            fr = [r for r in mr if r["func"] == fid]
            fp = [r for r in fr if r["parse"] == "ok"]
            n_fp = len(fp)
            by_maker_func[m][fid] = {
                "n_samples": len(fr),
                "n_parsed": n_fp,
                "parse_rate": round(n_fp / max(len(fr), 1), 4),
                "beats_rand_rate": round(
                    statistics.mean([1.0 if r["beats_rand_init"] else 0.0 for r in fp]), 4
                ) if n_fp else 0.0,
                "beats_zero_rate": round(
                    statistics.mean([1.0 if r["beats_zero"] else 0.0 for r in fp]), 4
                ) if n_fp else 0.0,
                "mean_r2": round(statistics.mean([float(r["r2"]) for r in fp]), 4) if n_fp else None,
                "warm_helps_rate": round(
                    statistics.mean([1.0 if r["warm_start_helps"] else 0.0 for r in fp]), 4
                ) if n_fp else 0.0,
                "mean_sgd_equiv_steps": round(
                    statistics.mean([float(r["sgd_equiv_steps"]) for r in fp]), 2
                ) if n_fp else 0.0,
            }

    all_parsed = [r for r in scored_rows if r["parse"] == "ok"]
    overall_beats_rand = (
        statistics.mean([1.0 if r["beats_rand_init"] else 0.0 for r in all_parsed])
        if all_parsed else 0.0
    )
    part_b_summary = {
        "gate_threshold": 0.50,
        "overall_n_samples": len(scored_rows),
        "overall_n_parsed": len(all_parsed),
        "overall_parse_rate": round(len(all_parsed) / max(len(scored_rows), 1), 4),
        "overall_beats_rand_rate_of_parsed": round(overall_beats_rand, 4),
        "overall_gate_pass": bool(len(all_parsed) > 0 and overall_beats_rand >= 0.50),
        "by_maker": by_maker,
        "by_maker_func": by_maker_func,
    }
    return scored_rows, part_b_summary


def plot_part_a(part_a_summary: dict[str, Any], out_dir: str) -> tuple[str, str]:
    """Plot Qwen3-4B prompted maker held-out exact-match gain across all 6 model x split groups."""
    groups = [
        ("smollm2-135m|seen", "SmolLM2-135M\nSeen (12)"),
        ("smollm2-135m|unseen", "SmolLM2-135M\nUnseen (12)"),
        ("smollm2-360m|seen", "SmolLM2-360M\nSeen (12)"),
        ("smollm2-360m|unseen", "SmolLM2-360M\nUnseen (12)"),
        ("qwen3-0.6b|seen", "Qwen3-0.6B\nSeen (12)"),
        ("qwen3-0.6b|unseen", "Qwen3-0.6B\nUnseen (12)"),
    ]
    x = np.arange(len(groups))
    rewards = [part_a_summary["by_group"][gk]["mean_reward"] for gk, _ in groups]
    new_accs = [part_a_summary["by_group"][gk]["mean_new_acc"] for gk, _ in groups]
    overall_r = part_a_summary["overall"]["mean_reward"]

    fig, ax = plt.subplots(figsize=(9.5, 4.4), constrained_layout=True)
    w = 0.36
    b1 = ax.bar(x - w / 2, rewards, w, label="Exact-match gain (R)", color=colors.theme_blue)
    b2 = ax.bar(x + w / 2, new_accs, w, label="Post-LoRA test accuracy", color=colors.theme_teal)
    ax.axhline(overall_r, color=colors.theme_orange, linestyle="--", linewidth=1.5,
               label=f"Overall mean R = {overall_r:+.4f}")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 0.015,
                f"{h:.2f}",
                ha="center", va="bottom", fontsize=8.0,
            )
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in groups], fontsize=9)
    ax.set_ylabel("Accuracy / exact-match gain (fraction)")
    ax.set_title("Experiment G5 Part A: Qwen3-4B Prompted Maker Across 72 Held-Out Pairs")
    ax.set_ylim(0.0, 1.05)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, frameon=False, fontsize=8.8)
    qualia.style(fig)

    svg_path = os.path.join(out_dir, "fig_g5_qwen4b.svg")
    png_path = os.path.join(out_dir, "fig_g5_qwen4b.png")
    qualia.save_figure(fig, svg_path)
    fig.savefig(png_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return svg_path, png_path


def plot_part_b(part_b_summary: dict[str, Any], out_dir: str) -> tuple[str, str]:
    """Two-panel figure for E09 Arm B3: beats-random-init rate (vs 50% gate) and parse/warm-start rates."""
    fids = list(ws.FUNCS.keys())
    x = np.arange(len(fids))
    w = 0.36

    m1 = part_b_summary["by_maker_func"]["qwen3-1.7b"]
    m2 = part_b_summary["by_maker_func"]["qwen3-4b"]
    s1 = part_b_summary["by_maker"]["qwen3-1.7b"]
    s2 = part_b_summary["by_maker"]["qwen3-4b"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), constrained_layout=True)

    # Panel 1: Fraction of parsed samples beating random init vs 50% gate
    v1 = [m1[f]["beats_rand_rate"] for f in fids]
    v2 = [m2[f]["beats_rand_rate"] for f in fids]
    ax1.bar(x - w / 2, v1, w, label=f"Qwen3-1.7B (overall {s1['beats_rand_rate_of_parsed']:.1%})",
            color=colors.theme_orange)
    ax1.bar(x + w / 2, v2, w, label=f"Qwen3-4B (overall {s2['beats_rand_rate_of_parsed']:.1%})",
            color=colors.theme_blue)
    ax1.axhline(0.50, color=colors.theme_red, linestyle="--", linewidth=1.4, label="E09 gate (50%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(fids, fontsize=9)
    ax1.set_ylabel("Beats random init (fraction of parsed)")
    ax1.set_title("Beats Random Init Rate by Function")
    ax1.set_ylim(0.0, 1.08)
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="upper right", fontsize=8.0, frameon=True)

    # Panel 2: Mean R^2 (clipped at -2 for readability if wildly negative, annotated with true value)
    r1_raw = [m1[f]["mean_r2"] for f in fids]
    r2_raw = [m2[f]["mean_r2"] for f in fids]
    r1_plot = [max(v, -2.0) if v is not None else 0.0 for v in r1_raw]
    r2_plot = [max(v, -2.0) if v is not None else 0.0 for v in r2_raw]

    b1 = ax2.bar(x - w / 2, r1_plot, w, label="Qwen3-1.7B", color=colors.theme_orange)
    b2 = ax2.bar(x + w / 2, r2_plot, w, label="Qwen3-4B", color=colors.theme_blue)
    ax2.axhline(0.0, color="#666666", linestyle="-", linewidth=0.9)
    for bars, raw_vals in ((b1, r1_raw), (b2, r2_raw)):
        for bar, rv in zip(bars, raw_vals):
            if rv is None:
                ax2.text(bar.get_x() + bar.get_width() / 2.0, 0.04, "N/A",
                         ha="center", va="bottom", fontsize=7.2)
            elif rv < -2.0:
                ax2.text(bar.get_x() + bar.get_width() / 2.0, -1.92, f"{rv:.1f}",
                         ha="center", va="bottom", fontsize=7.0, color="white", fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(fids, fontsize=9)
    ax2.set_ylabel("Mean test R² (clipped at -2.0)")
    ax2.set_title("Mean Test R² of Parsed Weights")
    ax2.set_ylim(-2.15, 1.08)
    ax2.grid(axis="y", alpha=0.25)

    fig.suptitle("Experiment G5 Part B (E09 Arm B3): Real LLM Text-Based Tiny-MLP Weight Writing", fontsize=11)
    qualia.style(fig)

    svg_path = os.path.join(out_dir, "fig_g5_e09.svg")
    png_path = os.path.join(out_dir, "fig_g5_e09.png")
    qualia.save_figure(fig, svg_path)
    fig.savefig(png_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return svg_path, png_path


async def record_g5_tables(
    part_a_summary: dict[str, Any],
    part_b_summary: dict[str, Any],
) -> dict[str, str]:
    """Write Part A and Part B summaries to the contracted Qualia runtime tables."""
    # Part A table: g5-qwen4b-prompted
    tbl_a = qualia.table(
        "g5-qwen4b-prompted",
        title="Qwen3-4B prompted maker held-out performance across 72 pairs",
        replace_own=True,
    )
    recs_a, rids_a = [], []
    group_entries = [
        ("overall", part_a_summary["overall"]),
        ("unseen_any", part_a_summary["unseen_any"]),
        ("seen_tasks_all_models", part_a_summary["seen_tasks_all_models"]),
        ("unseen_tasks_all_models", part_a_summary["unseen_tasks_all_models"]),
    ] + [(g, part_a_summary["by_group"][g]) for g in sorted(part_a_summary["by_group"].keys())]

    for gname, gvals in group_entries:
        recs_a.append({
            "group": str(gname),
            "mean_reward": float(gvals["mean_reward"]),
            "mean_new_acc": float(gvals["mean_new_acc"]),
            "parse_ok_rate": float(gvals["parse_ok_rate"]),
        })
        rids_a.append(f"g5a:{gname}")
    ra = await tbl_a.write(recs_a, row_ids=rids_a)
    await tbl_a.flush()

    # Part B table: g5-e09-text-weights
    tbl_b = qualia.table(
        "g5-e09-text-weights",
        title="E09 text-based tiny-MLP weight writing by maker and function",
        replace_own=True,
    )
    recs_b, rids_b = [], []
    for maker in ("qwen3-1.7b", "qwen3-4b"):
        for fid in ws.FUNCS.keys():
            fv = part_b_summary["by_maker_func"][maker][fid]
            recs_b.append({
                "maker": str(maker),
                "func": str(fid),
                "n_samples": int(fv["n_samples"]),
                "parse_rate": float(fv["parse_rate"]),
                "beats_rand_rate": float(fv["beats_rand_rate"]),
                "mean_r2": float(fv["mean_r2"]) if fv["mean_r2"] is not None else float("nan"),
                "warm_helps_rate": float(fv["warm_helps_rate"]),
            })
            rids_b.append(f"g5b:{maker}:{fid}")
        # Also include an 'overall' aggregate row per maker
        mv = part_b_summary["by_maker"][maker]
        recs_b.append({
            "maker": str(maker),
            "func": "overall",
            "n_samples": int(mv["n_samples"]),
            "parse_rate": float(mv["parse_rate"]),
            "beats_rand_rate": float(mv["beats_rand_rate_of_parsed"]),
            "mean_r2": float(mv["mean_r2"]) if mv["mean_r2"] is not None else float("nan"),
            "warm_helps_rate": float(mv["warm_helps_rate_of_parsed"]),
        })
        rids_b.append(f"g5b:{maker}:overall")

    rb = await tbl_b.write(recs_b, row_ids=rids_b)
    await tbl_b.flush()
    return {
        "part_a_table_id": str(ra.get("table_id", "")),
        "part_b_table_id": str(rb.get("table_id", "")),
    }


def main():
    setup_runtime()
    os.makedirs(OUT_DIR, exist_ok=True)
    dev = get_device()
    t0 = time.perf_counter()

    with open(G1_CONFIG, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    all_hf = (
        [t["hf"] for t in cfg["targets"].values()]
        + ["Qwen/Qwen3-1.7B", "Qwen/Qwen3-4B"]
    )
    print(f"[G5] Device={dev} | Prefetching {len(all_hf)} models...")
    pf = prefetch(all_hf)
    print("[G5] Prefetch:", pf)

    dcfg = cfg["data"]
    all_tids = list(cfg["tasks"]["seen"]) + list(cfg["tasks"]["unseen"])
    tasks: dict[str, Task] = {
        tid: build_task(tid, dcfg["train_pool"], dcfg["dev_n"], dcfg["test_n"], dcfg["seed"])
        for tid in all_tids
    }

    # Phase 1: Load Qwen3-4B once -> Part A recipes + Part B Qwen3-4B E09 samples
    qwen4b_recs, e09_raw_4b = run_qwen4b_generations(cfg, tasks, OUT_DIR, dev)

    # Phase 2: Load Qwen3-1.7B once -> Part B Qwen3-1.7B E09 samples
    e09_raw_17b = run_qwen17b_e09_generations(OUT_DIR, dev)

    # Phase 3: Evaluate Part B (CPU) while GPU is free, or right before Part A eval
    e09_rows, part_b_summary = evaluate_part_b(e09_raw_17b + e09_raw_4b, OUT_DIR)

    # Phase 4: Evaluate Part A (72 pairs on GPU)
    eval_rows, part_a_summary = evaluate_part_a(cfg, tasks, qwen4b_recs, OUT_DIR, dev)

    # Phase 5: Figures + Qualia tables + summary.json
    svg_a, png_a = plot_part_a(part_a_summary, OUT_DIR)
    svg_b, png_b = plot_part_b(part_b_summary, OUT_DIR)
    table_ids = asyncio.run(record_g5_tables(part_a_summary, part_b_summary))

    report = {
        "name": "g5_prompted_e09",
        "env": env_report(),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "part_a": part_a_summary,
        "part_b": part_b_summary,
        "table_ids": table_ids,
        "figures": {"qwen4b": [svg_a, png_a], "e09": [svg_b, png_b]},
    }
    with open(os.path.join(OUT_DIR, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n=== EXPERIMENT G5 SUMMARY ===")
    print(f"Elapsed: {report['elapsed_s']}s | Tables: {table_ids}")
    oa = part_a_summary["overall"]
    print(
        f"[Part A] Qwen3-4B Prompted (72 pairs): mean_R={oa['mean_reward']:+.4f} "
        f"| mean_new_acc={oa['mean_new_acc']:.4f} | parse_ok={oa['parse_ok_rate']:.1%}"
    )
    for gk, gv in sorted(part_a_summary["by_group"].items()):
        print(f"   {gk:24s} | R={gv['mean_reward']:+.4f} acc={gv['mean_new_acc']:.4f} parse={gv['parse_ok_rate']:.1%}")
    print("[Part B] E09 Text-Based Tiny-MLP Weight Writing (Gate >= 50% of parsed beating random init):")
    for m, mv in part_b_summary["by_maker"].items():
        print(
            f"   {m:12s} | parse={mv['n_parsed']}/{mv['n_samples']} ({mv['parse_rate']:.1%}) "
            f"| beats_rand(parsed)={mv['beats_rand_rate_of_parsed']:.1%} (gate={'PASS' if mv['gate_pass'] else 'FAIL'}) "
            f"| beats_zero={mv['beats_zero_rate_of_parsed']:.1%} | mean_R2={mv['mean_r2']} "
            f"| warm_helps={mv['warm_helps_rate_of_parsed']:.1%} | sgd_equiv={mv['mean_sgd_equiv_steps']}"
        )


if __name__ == "__main__":
    main()
