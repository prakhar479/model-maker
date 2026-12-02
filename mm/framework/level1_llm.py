"""Level 1 Extension: RL Model-Maker for small Transformer LMs + LoRA.

Reuses the existing `mm` infrastructure directly:
- `mm.targets.LoadedTarget` (supports both CPU `MM_TINY=1` Llama models and real HF LLMs)
- `mm.lora` (in-place LoRALinear adapters)
- `mm.executors.recipe_lora.train` (Arm A LoRA training executor)
- `mm.evaluate.evaluate` (exact-match evaluation on hidden test split)
- `mm.tasks.suite` (24 procedural NLP tasks with `TaskView` isolation)
- `mm.recipes` (Arm A0 recipe action space)

Provides:
- `extract_lm_task_features(target, task_view)`: fixed 16-dim feature vector from TaskView only.
- `Level1ArmAPolicy`: RL-trained factorized policy over LoRA recipes for LMs.
- `Level1ArmBAdapter`: Direct LoRA weight perturbation / hypernetwork interface for `LoadedTarget`.
- `run_level1_experiment(...)`: runnable on CPU (`MM_TINY=1`) or GPU (real pretrained LLMs).
"""
from __future__ import annotations

import json
import math
import os
import random
import time
from typing import Any

import torch
import torch.nn as nn

from .. import data, lora, recipes
from ..evaluate import evaluate as lm_evaluate
from ..executors.recipe_lora import train as lm_train
from ..hw import get_device
from ..targets import LoadedTarget
from ..tasks.suite import Task, TaskView, build_task, select_tasks
from .arms import LoRABackboneMLP

L1_SPACE: dict[str, list[Any]] = {
    "lr": [1e-4, 3e-4, 1e-3, 3e-3],
    "steps": [20, 40, 80],
    "rank": [4, 8, 16],
    "alpha_ratio": [1.0, 2.0],
    "modules": ["attn", "mlp", "all"],
    "selection": ["random", "short", "long"],
    "weight_decay": [0.0, 0.01],
    "schedule": ["constant", "cosine"],
}
L1_KEYS = list(L1_SPACE.keys())

FAMILIES_ORDER = ("alg", "fmt", "cls", "math", "ext", "tool")


@torch.no_grad()
def extract_lm_task_features(target: LoadedTarget, view: TaskView) -> torch.Tensor:
    """Extract a 16-dim diagnostic vector from `TaskView` (train+dev only, zero test leakage)."""
    fam_oh = [1.0 if view.family == f else 0.0 for f in FAMILIES_ORDER]
    in_lens = [len(e.x) for e in view.dev[:32]] or [1]
    out_lens = [len(e.y) for e in view.dev[:32]] or [1]
    unique_y = len({e.y for e in view.dev}) / max(len(view.dev), 1)
    mean_in = sum(in_lens) / len(in_lens) / 60.0
    mean_out = sum(out_lens) / len(out_lens) / 30.0
    instr_len = len(view.instruction) / 100.0
    n_train = math.log(max(len(view.train), 2)) / 8.0
    params_log = math.log10(max(target.n_params, 1000)) / 9.0
    # Quick dev accuracy probe (visible dev set only!)
    dev_acc, _ = lm_evaluate(target, view, view.dev[:8], batch_size=8, max_new_cap=24, device=get_device())
    feats = fam_oh + [
        mean_in, mean_out, instr_len, unique_y, n_train, params_log,
        float(dev_acc),
        1.0 if "JSON" in view.instruction else 0.0,
        1.0 if any(ch.isdigit() for ch in view.dev[0].y) else 0.0,
        float(len(target.handles)) / 64.0,
    ]
    return torch.tensor(feats, dtype=torch.float32)


class Level1ArmAPolicy(nn.Module):
    """RL-trained Model-Maker (Arm A) for Level 1 Transformer LMs."""

    def __init__(self, context_dim: int = 16, hidden_dim: int = 48, name: str = "l1_rl_arm_a"):
        super().__init__()
        self.name = name
        self.backbone = LoRABackboneMLP(context_dim, hidden_dim, r_max=8)
        self.heads = nn.ModuleDict(
            {f"h_{k}": nn.Linear(hidden_dim, len(vals)) for k, vals in L1_SPACE.items()}
        )

    def sample_recipe(
        self,
        ctx: torch.Tensor,
        deterministic: bool = False,
        n_train: int = 128,
        batch_size: int = 8,
    ) -> tuple[dict[str, Any], torch.Tensor, torch.Tensor]:
        h = self.backbone(ctx.unsqueeze(0) if ctx.dim() == 1 else ctx)
        recipe = dict(recipes.DEFAULT)
        recipe["n_train"] = n_train
        recipe["batch_size"] = batch_size
        recipe["warmup_frac"] = 0.05
        lp = torch.zeros((), dtype=torch.float32)
        ent = torch.zeros((), dtype=torch.float32)
        for k in L1_KEYS:
            dist = torch.distributions.Categorical(logits=self.heads[f"h_{k}"](h).squeeze(0))
            idx = dist.probs.argmax() if deterministic else dist.sample()
            recipe[k] = L1_SPACE[k][int(idx.item())]
            lp = lp + dist.log_prob(idx)
            ent = ent + dist.entropy()
        return recipe, lp, ent


def apply_level1_arm_b_lora_delta(
    target: LoadedTarget,
    rank: int,
    scale: float,
    seed: int = 0,
    modules: str = "attn",
) -> dict[str, Any]:
    """Arm B interface on Level 1 `LoadedTarget`: directly write structured LoRA weights in-place."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    sel = {"attn": lora.ATTN, "mlp": lora.MLP, "all": lora.ATTN + lora.MLP}[modules]
    n_active = 0
    with torch.no_grad():
        for name, h in target.handles.items():
            h.A.zero_()
            h.B.zero_()
            on = name.rsplit(".", 1)[-1] in sel
            r = min(rank, h.A.shape[0]) if on else 0
            h.active = on and r > 0
            h.r = r
            h.scale = float(scale) if h.active else 0.0
            if h.active:
                h.A[:r].copy_(torch.randn(r, h.A.shape[1], generator=g) * (0.02 / math.sqrt(h.A.shape[1])))
                h.B[:, :r].copy_(torch.randn(h.B.shape[0], r, generator=g) * (0.02 / math.sqrt(r)))
                n_active += 1
    return {"n_active_modules": n_active, "rank": rank, "scale": scale}


def run_level1_demo(
    target_name: str = "tiny-llama",
    hf_id: str = "HuggingFaceTB/SmolLM2-135M",
    task_ids: list[str] | None = None,
    iterations: int = 6,
    group_size: int = 3,
    n_train: int = 64,
    dev_n: int = 12,
    test_n: int = 16,
    seed: int = 0,
    out_dir: str = "results/level1_demo",
) -> dict[str, Any]:
    """Run a self-contained Level 1 RL loop (Arm A) + Arm B check on `LoadedTarget`.

    With `MM_TINY=1` this runs completely on CPU with zero downloads; on GPU without
    `MM_TINY=1` it runs directly on the specified HuggingFace pretrained small LLM.
    """
    os.makedirs(out_dir, exist_ok=True)
    dev = get_device()
    rng = random.Random(seed)
    torch.manual_seed(seed)

    tids = task_ids or select_tasks({"spread": 3})
    target = LoadedTarget(target_name, hf_id, recipes.R_MAX)
    tasks: dict[str, Task] = {
        tid: build_task(tid, train_pool=max(n_train, 96), dev_n=dev_n, test_n=test_n, seed=seed)
        for tid in tids
    }
    pools = {tid: data.encode(target.tok, task, task.train) for tid, task in tasks.items()}

    # Base evaluation with LoRA disabled (on dev for RL reward, test for held-out audit)
    lora.disable(target.handles)
    base_dev = {}
    base_test = {}
    for tid, task in tasks.items():
        base_dev[tid], _ = lm_evaluate(target, task, task.dev, batch_size=8, max_new_cap=24, device=dev)
        base_test[tid], _ = lm_evaluate(target, task, task.test, batch_size=8, max_new_cap=24, device=dev)

    policy = Level1ArmAPolicy()
    opt = torch.optim.Adam(policy.parameters(), lr=5e-3)
    history = []
    t0 = time.perf_counter()

    for it in range(1, iterations + 1):
        tid = tids[(it - 1) % len(tids)]
        task = tasks[tid]
        lora.disable(target.handles)
        ctx = extract_lm_task_features(target, task.view())

        lps, ents, rews = [], [], []
        for g_idx in range(group_size):
            recipe, lp, ent = policy.sample_recipe(ctx, deterministic=False, n_train=n_train, batch_size=8)
            # Short proxy budget for fast CPU/GPU iteration
            info = lm_train(target, pools[tid], recipe, seed=it * 10 + g_idx, budget_mult=0.5, time_cap_s=30.0, device=dev)
            acc_dev, _ = lm_evaluate(target, task, task.dev, batch_size=8, max_new_cap=24, device=dev)
            # Combine dev exact-match gain with negative loss reduction signal (useful even when tiny random LM has 0 exact match)
            loss_gain = max(0.0, info["loss_first"] - info["loss_last"]) * 0.05
            reward = (acc_dev - base_dev[tid]) + loss_gain
            lps.append(lp)
            ents.append(ent)
            rews.append(reward)

        r_t = torch.tensor(rews, dtype=torch.float32)
        adv = (r_t - r_t.mean()) / (r_t.std(unbiased=False) + 1e-6)
        loss = torch.stack([-lp * a for lp, a in zip(lps, adv)]).mean() - 0.01 * torch.stack(ents).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()

        history.append({
            "iter": it,
            "task": tid,
            "mean_reward": round(float(r_t.mean().item()), 5),
            "best_reward": round(float(r_t.max().item()), 5),
        })

    # Final isolated test evaluation of deterministic policy vs default recipe
    test_results = []
    for tid, task in tasks.items():
        lora.disable(target.handles)
        ctx = extract_lm_task_features(target, task.view())
        with torch.no_grad():
            rec_rl, _, _ = policy.sample_recipe(ctx, deterministic=True, n_train=n_train, batch_size=8)
        info_rl = lm_train(target, pools[tid], rec_rl, seed=seed, budget_mult=0.5, time_cap_s=30.0, device=dev)
        acc_rl, _ = lm_evaluate(target, task, task.test, batch_size=8, max_new_cap=24, device=dev)

        rec_def = dict(recipes.DEFAULT, steps=40, n_train=n_train, batch_size=8)
        info_def = lm_train(target, pools[tid], rec_def, seed=seed, budget_mult=0.5, time_cap_s=30.0, device=dev)
        acc_def, _ = lm_evaluate(target, task, task.test, batch_size=8, max_new_cap=24, device=dev)

        test_results.append({
            "task": tid,
            "base_test_acc": round(base_test[tid], 4),
            "default_test_acc": round(acc_def, 4),
            "rl_test_acc": round(acc_rl, 4),
            "default_loss_drop": round(info_def["loss_first"] - info_def["loss_last"], 4),
            "rl_loss_drop": round(info_rl["loss_first"] - info_rl["loss_last"], 4),
        })

    # Verify Arm B direct LoRA weight injection on LoadedTarget
    arm_b_info = apply_level1_arm_b_lora_delta(target, rank=4, scale=0.5, seed=seed)
    lora.disable(target.handles)

    summary = {
        "target": target_name,
        "hf_id": hf_id,
        "tiny_mode": os.environ.get("MM_TINY") == "1",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "history": history,
        "test_results": test_results,
        "arm_b_interface_check": arm_b_info,
    }
    with open(os.path.join(out_dir, "level1_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary
