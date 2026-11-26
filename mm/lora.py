"""Minimal in-place LoRA, written for speed on one shared GPU.

Each target model gets LoRA wrappers ONCE, with rank up to R_MAX. A job only
re-initialises and enables the modules and rank its recipe asks for, so no
model reload or re-wrap happens between jobs. Base weights stay bf16 and frozen;
LoRA masters are fp32 and are cast to the activation dtype in the forward pass.
The same tensors are the interface for Arm B (writing weights directly).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

ATTN = ("q_proj", "k_proj", "v_proj", "o_proj")
MLP = ("gate_proj", "up_proj", "down_proj")


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r_max: int):
        super().__init__()
        self.base = base
        dev = base.weight.device
        self.A = nn.Parameter(torch.zeros(r_max, base.in_features, device=dev, dtype=torch.float32))
        self.B = nn.Parameter(torch.zeros(base.out_features, r_max, device=dev, dtype=torch.float32))
        self.r = 0
        self.scale = 0.0
        self.active = False

    def forward(self, x):
        y = self.base(x)
        if self.active and self.r > 0:
            a = self.A[: self.r].to(x.dtype)
            b = self.B[:, : self.r].to(x.dtype)
            y = y + F.linear(F.linear(x, a), b) * self.scale
        return y


def inject(model: nn.Module, r_max: int) -> dict[str, LoRALinear]:
    handles = {}
    for name, mod in list(model.named_modules()):
        for cname, child in list(mod.named_children()):
            if isinstance(child, nn.Linear) and cname in ATTN + MLP:
                w = LoRALinear(child, r_max)
                setattr(mod, cname, w)
                handles[f"{name}.{cname}" if name else cname] = w
    if not handles:
        raise RuntimeError("no q/k/v/o or gate/up/down projections found to wrap")
    return handles


def configure(handles, r: int, alpha: float, modules: str, seed: int) -> list[nn.Parameter]:
    sel = {"attn": ATTN, "mlp": MLP, "all": ATTN + MLP}[modules]
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    params = []
    with torch.no_grad():
        for name, h in handles.items():
            h.A.zero_()
            h.B.zero_()
            on = name.rsplit(".", 1)[-1] in sel
            h.active, h.r, h.scale = on, (r if on else 0), (alpha / r if on else 0.0)
            if on:
                bound = 1.0 / math.sqrt(h.A.shape[1])  # PEFT-style kaiming-uniform(a=sqrt(5))
                init = (torch.rand(r, h.A.shape[1], generator=g) * 2 - 1) * bound
                h.A[:r].copy_(init)
                params += [h.A, h.B]
    return params


def disable(handles) -> None:
    for h in handles.values():
        h.active, h.r, h.scale = False, 0, 0.0


def export_state(handles) -> dict:
    return {n: (h.A[: h.r].detach().cpu().clone(), h.B[:, : h.r].detach().cpu().clone(), h.scale)
            for n, h in handles.items() if h.active}
