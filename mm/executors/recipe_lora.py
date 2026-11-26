"""Executor for Arm A0/A1: apply a LoRA recipe to a loaded target, in place.

Speed choices for GB10 (bandwidth-bound):
- the loss applies the LM head only at answer positions (5-15 tokens of ~40-80),
  which removes most of the vocab-projection work and logits memory traffic;
- fused AdamW, no per-step host syncs (loss is read every 25 steps);
- training data is device-resident (see data.to_device).
"""
from __future__ import annotations

import math
import time

import torch
import torch.nn.functional as F

from .. import data, lora


def _loss(model, backbone, head, ids, mask, labels):
    tgt = labels[:, 1:]
    sel = tgt != -100
    if backbone is not None:
        h = backbone(input_ids=ids, attention_mask=mask).last_hidden_state
        logits = head(h[:, :-1][sel]).float()
    else:  # generic fallback
        logits = model(input_ids=ids, attention_mask=mask).logits[:, :-1][sel].float()
    return F.cross_entropy(logits, tgt[sel])


def _lr_lambda(steps, warm, schedule):
    def f(s):
        if warm and s < warm:
            return (s + 1) / warm
        if schedule == "cosine":
            p = (s - warm) / max(1, steps - warm)
            return 0.5 * (1 + math.cos(math.pi * min(1.0, p)))
        return 1.0
    return f


def train(target, pool: data.EncodedPool, recipe: dict, seed: int, budget_mult: float,
          time_cap_s: float, device) -> dict:
    model, handles, tok = target.model, target.handles, target.tok
    torch.manual_seed(seed)
    params = lora.configure(handles, recipe["rank"], recipe["rank"] * recipe["alpha_ratio"],
                            recipe["modules"], seed)
    idxs = data.select(pool, recipe["n_train"], recipe["selection"], seed)
    src = data.to_device(pool, idxs, tok.pad_token_id, device)
    steps = max(1, int(round(recipe["steps"] * budget_mult)))
    bs = min(int(recipe["batch_size"]), len(idxs))
    fused = {"fused": True} if device.type == "cuda" else {}
    opt = torch.optim.AdamW(params, lr=recipe["lr"], weight_decay=recipe["weight_decay"], **fused)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, _lr_lambda(steps, int(steps * recipe["warmup_frac"]), recipe["schedule"]))
    backbone = getattr(model, "model", None)
    head = model.get_output_embeddings()

    g = torch.Generator().manual_seed(seed)
    order, ptr = torch.randperm(len(idxs), generator=g).tolist(), 0
    losses, n_tok, t0, step = [], 0, time.perf_counter(), 0
    for step in range(steps):
        if ptr + bs > len(order):
            order, ptr = torch.randperm(len(idxs), generator=g).tolist(), 0
        b = order[ptr: ptr + bs]
        ptr += bs
        L = max(src.lengths[j] for j in b)
        bi = torch.tensor(b, device=device)
        loss = _loss(model, backbone, head, src.ids.index_select(0, bi)[:, :L],
                     src.mask.index_select(0, bi)[:, :L], src.labels.index_select(0, bi)[:, :L])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        n_tok += sum(src.lengths[j] for j in b)
        if step % 25 == 0 or step == steps - 1:
            losses.append(round(loss.detach().item(), 4))
            if time.perf_counter() - t0 > time_cap_s:
                break
    if device.type == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    return {"steps_planned": steps, "steps_done": step + 1, "train_s": round(dt, 2),
            "train_tok_per_s": round(n_tok / max(dt, 1e-9)), "loss_first": losses[0],
            "loss_last": losses[-1], "n_train_used": len(idxs),
            "time_capped": (step + 1) < steps}
