"""Arm A (Training Generation) and Arm B (Direct Weight Generation) implementations.

Arm A:
- `ArmAExecutor`: applies a training/curriculum/LoRA recipe using ONLY TaskView.train_data.
- `ArmAPolicy`: RL-trained factorized categorical policy with LoRA-adaptable backbone.

Arm B:
- `ArmBExecutor`: applies direct LoRA weight deltas (A, B, scale) to a cloned target.
- `ArmBHypernetPolicy` (B1): RL-trained continuous Gaussian hypernetwork generating
  architecture-adaptive LoRA adapters from black-box rewards (no target backprop).
- `ArmBWeightTokenPolicy` (B2): RL-trained autoregressive discrete weight-token GRU decoder.
- `ArmBTextWeightAdapter` (B3): bridge to `mm.weightspace.tiny` text-based MLP weight writing.
"""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..lora import LoRALinear
from ..weightspace import tiny as tiny_ws
from .interfaces import Improver, Intervention, InterventionExecutor, TargetModel, TaskView
from .level0_env import (
    TensorSplit,
    TinyMLPTarget,
    extract_arm_b_features,
    extract_context_features,
)

# ------------------------------------------------------------------ Arm A space
ARM_A_SPACE: dict[str, list[Any]] = {
    "lr": [3e-3, 1e-2, 3e-2, 8e-2],
    "steps": [25, 60, 120],
    "rank": [2, 4, 8],
    "weight_decay": [0.0, 1e-3, 1e-2, 5e-2],
    "loss_type": ["standard", "robust"],
    "curriculum": ["uniform", "clean_trim", "augment_jitter", "hard_mining"],
    "grad_clip": [0.5, 2.0, 10.0],
}
ARM_A_KEYS = list(ARM_A_SPACE.keys())

ARM_A_DEFAULT: dict[str, Any] = {
    "lr": 1e-2,
    "steps": 60,
    "rank": 4,
    "weight_decay": 1e-3,
    "loss_type": "standard",
    "curriculum": "uniform",
    "grad_clip": 2.0,
}


class ArmAExecutor(InterventionExecutor):
    """Applies an Arm A training intervention strictly on TaskView.train_data."""

    def apply(
        self,
        target: TargetModel,
        task_view: TaskView,
        intervention: Intervention,
        seed: int = 0,
    ) -> tuple[TargetModel, dict[str, Any]]:
        if not isinstance(target, TinyMLPTarget):
            raise TypeError(f"ArmAExecutor expects TinyMLPTarget, got {type(target).__name__}")
        t_prime = target.clone()
        cfg = {**ARM_A_DEFAULT, **intervention.payload}
        tr: TensorSplit = task_view.train_data
        X, y = tr.X.clone(), tr.y.clone()

        torch.manual_seed(seed)
        g = torch.Generator().manual_seed(seed)

        rank = int(cfg["rank"])
        params = t_prime.configure_lora(rank=rank, alpha=float(rank) * 2.0, modules="all", seed=seed)
        opt = torch.optim.AdamW(params, lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]))

        # Curriculum: clean_trim filters extreme target outliers using robust MAD (train-only)
        curriculum = str(cfg["curriculum"])
        if curriculum == "clean_trim" and task_view.task_type == "regression":
            yf = y.float()
            med = yf.median()
            mad = (yf - med).abs().median().clamp(min=1e-4)
            keep = ((yf - med).abs() / (1.4826 * mad)) <= 3.0
            if int(keep.sum().item()) >= max(8, X.shape[0] // 2):
                X, y = X[keep], y[keep]

        steps = int(cfg["steps"])
        loss_type = str(cfg["loss_type"])
        grad_clip = float(cfg["grad_clip"])
        n = X.shape[0]
        bs = min(32, n)
        x_std = X.std(dim=0, keepdim=True).clamp(min=1e-3)

        t_prime.net.train()
        first_loss, last_loss = 0.0, 0.0
        for step in range(steps):
            if bs < n:
                idx = torch.randint(0, n, (bs,), generator=g)
                xb, yb = X[idx], y[idx]
            else:
                xb, yb = X, y

            if curriculum == "augment_jitter":
                xb = xb + torch.randn(xb.shape, generator=g) * (0.08 * x_std)

            pred = t_prime.net(xb).squeeze(-1)
            if task_view.task_type == "classification":
                yf = yb.float()
                if loss_type == "robust":
                    yf = yf * 0.9 + 0.05  # label smoothing
                per_item = F.binary_cross_entropy_with_logits(pred, yf, reduction="none")
            else:
                yf = yb.float()
                if loss_type == "robust":
                    per_item = F.smooth_l1_loss(pred, yf, beta=1.0, reduction="none")
                else:
                    per_item = (pred - yf) ** 2

            if curriculum == "hard_mining" and step >= steps // 2:
                weights = (per_item.detach() / (per_item.detach().mean() + 1e-6)).clamp(0.5, 2.5)
                loss = (per_item * weights).mean()
            elif curriculum == "clean_trim" and step >= steps // 3 and per_item.numel() >= 8:
                k = max(4, int(round(0.8 * per_item.numel())))
                vals, _ = torch.topk(per_item, k, largest=False)
                loss = vals.mean()
            else:
                loss = per_item.mean()

            if step == 0:
                first_loss = float(loss.detach().item())
            last_loss = float(loss.detach().item())
            if not math.isfinite(last_loss):
                raise ValueError("Non-finite training loss")

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, grad_clip)
            opt.step()

        t_prime.net.eval()
        return t_prime, {
            "steps_done": steps,
            "n_train_used": int(X.shape[0]),
            "loss_first": round(first_loss, 4),
            "loss_last": round(last_loss, 4),
        }


class LoRABackboneMLP(nn.Module):
    """Policy backbone whose linear layers carry LoRALinear wrappers for Level 2 self-improvement."""

    def __init__(self, in_dim: int = 24, hidden_dim: int = 64, r_max: int = 8):
        super().__init__()
        self.fc1 = LoRALinear(nn.Linear(in_dim, hidden_dim), r_max=r_max)
        self.fc2 = LoRALinear(nn.Linear(hidden_dim, hidden_dim), r_max=r_max)
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.ln2 = nn.LayerNorm(hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.ln1(self.fc1(x)))
        return F.gelu(self.ln2(self.fc2(h)))

    def lora_handles(self) -> dict[str, LoRALinear]:
        return {"fc1": self.fc1, "fc2": self.fc2}


class ArmAPolicy(nn.Module, Improver):
    """RL-trained Model-Maker for Arm A (factorized discrete training recipe generation)."""

    def __init__(
        self,
        context_dim: int = 24,
        hidden_dim: int = 64,
        name: str = "rl_arm_a",
        lora_r_max: int = 8,
    ):
        super().__init__()
        self.name = name
        self.arm = "arm_a"
        self.context_dim = context_dim
        self.hidden_dim = hidden_dim
        self.backbone = LoRABackboneMLP(context_dim, hidden_dim, r_max=lora_r_max)
        self.heads = nn.ModuleDict(
            {k: nn.Linear(hidden_dim, len(vals)) for k, vals in ARM_A_SPACE.items()}
        )

    def forward_logits(self, ctx: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.backbone(ctx)
        return {k: head(h) for k, head in self.heads.items()}

    def sample_action(
        self,
        ctx: torch.Tensor,
        deterministic: bool = False,
    ) -> tuple[dict[str, int], dict[str, Any], torch.Tensor, torch.Tensor]:
        logits = self.forward_logits(ctx.unsqueeze(0) if ctx.dim() == 1 else ctx)
        action_idx: dict[str, int] = {}
        payload: dict[str, Any] = {}
        log_prob = torch.zeros((), dtype=torch.float32)
        entropy = torch.zeros((), dtype=torch.float32)
        for k in ARM_A_KEYS:
            dist = torch.distributions.Categorical(logits=logits[k].squeeze(0))
            idx = dist.probs.argmax() if deterministic else dist.sample()
            action_idx[k] = int(idx.item())
            payload[k] = ARM_A_SPACE[k][action_idx[k]]
            log_prob = log_prob + dist.log_prob(idx)
            entropy = entropy + dist.entropy()
        return action_idx, payload, log_prob, entropy

    def evaluate_action(
        self,
        ctx: torch.Tensor,
        action_idx: dict[str, int],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.forward_logits(ctx.unsqueeze(0) if ctx.dim() == 1 else ctx)
        log_prob = torch.zeros((), dtype=torch.float32)
        entropy = torch.zeros((), dtype=torch.float32)
        for k in ARM_A_KEYS:
            dist = torch.distributions.Categorical(logits=logits[k].squeeze(0))
            idx = torch.tensor(action_idx[k], dtype=torch.long)
            log_prob = log_prob + dist.log_prob(idx)
            entropy = entropy + dist.entropy()
        return log_prob, entropy

    @torch.no_grad()
    def propose(
        self,
        target: TargetModel,
        task_view: TaskView,
        seed: int = 0,
        deterministic: bool = False,
    ) -> Intervention:
        if not isinstance(target, TinyMLPTarget):
            raise TypeError("ArmAPolicy expects TinyMLPTarget")
        torch.manual_seed(seed)
        ctx = extract_context_features(target, task_view)
        _, payload, _, _ = self.sample_action(ctx, deterministic=deterministic)
        return Intervention(arm=self.arm, payload=payload, maker_name=self.name)


# ------------------------------------------------------------------ Arm B
def _synthesize_lora_from_code(
    target: TinyMLPTarget,
    b_feats: dict[str, torch.Tensor],
    code: torch.Tensor,
) -> dict[str, tuple[torch.Tensor, torch.Tensor, float]]:
    """Decode a compact 10-dim policy code into shape-adaptive LoRA matrices for any TinyMLPTarget.

    Code layout (10 floats):
      code[0..2]: mixture weights over [head_basis_low_reg, head_basis_mid_reg, head_basis_high_reg]
      code[3]: global head scale (softplus-bounded)
      code[4]: rank-1 hidden_0 update scale
      code[5]: rank-2 hidden_0 update scale
      code[6]: hidden LoRA global scale
      code[7]: damping / sign flip on head basis residual
      code[8..9]: optional second-layer hidden scale / modulation
    """
    h_low = b_feats["head_basis_low_reg"]
    h_mid = b_feats["head_basis_mid_reg"]
    h_high = b_feats["head_basis_high_reg"]
    hid_basis = b_feats["hidden_basis"]  # (hidden_dim, input_dim)

    mix = torch.softmax(code[:3], dim=0)
    w_head = mix[0] * h_low + mix[1] * h_mid + mix[2] * h_high
    head_scale = float(torch.clamp(code[3], -2.5, 2.5).item())
    # Represent head delta (1, hidden_dim) as rank-1 LoRA: B @ A * scale
    A_head = w_head.unsqueeze(0)  # (1, hidden_dim)
    B_head = torch.ones((target.net.output_dim, 1), dtype=torch.float32) * (
        1.0 + 0.3 * float(torch.tanh(code[7]).item())
    )
    weights: dict[str, tuple[torch.Tensor, torch.Tensor, float]] = {
        "head": (A_head, B_head, head_scale),
    }

    # Hidden layer 0: top-2 SVD directions of hidden_basis -> rank-2 LoRA (works for any hidden_dim!)
    try:
        U, S, Vh = torch.linalg.svd(hid_basis, full_matrices=False)
        k = min(2, S.shape[0], target.net.r_max)
        s_mod = torch.stack([torch.tanh(code[4]), torch.tanh(code[5])])[:k]
        A_hid = Vh[:k]  # (k, input_dim)
        B_hid = U[:, :k] * (S[:k] * s_mod).unsqueeze(0)  # (hidden_dim, k)
        hid_scale = float(torch.clamp(code[6], -1.5, 1.5).item())
        weights["hidden_0"] = (A_hid, B_hid, hid_scale)
    except RuntimeError:
        pass

    return weights


class ArmBExecutor(InterventionExecutor):
    """Applies generated LoRA weight matrices directly to a cloned TinyMLPTarget."""

    def __init__(self, warm_start_steps: int = 0, warm_lr: float = 1e-2):
        self.warm_start_steps = int(warm_start_steps)
        self.warm_lr = float(warm_lr)

    def apply(
        self,
        target: TargetModel,
        task_view: TaskView,
        intervention: Intervention,
        seed: int = 0,
    ) -> tuple[TargetModel, dict[str, Any]]:
        if not isinstance(target, TinyMLPTarget):
            raise TypeError(f"ArmBExecutor expects TinyMLPTarget, got {type(target).__name__}")
        t_prime = target.clone()
        lora_weights = intervention.payload["lora_weights"]
        for name, (A, B, scale) in lora_weights.items():
            if not (torch.isfinite(A).all() and torch.isfinite(B).all() and math.isfinite(scale)):
                raise ValueError(f"Non-finite LoRA weight in {name}")
        t_prime.set_lora_weights(lora_weights)

        if self.warm_start_steps > 0:
            tr: TensorSplit = task_view.train_data
            params = [
                p for h in t_prime.handles.values() if h.active for p in (h.A, h.B)
            ]
            opt = torch.optim.AdamW(params, lr=self.warm_lr, weight_decay=1e-3)
            t_prime.net.train()
            for _ in range(self.warm_start_steps):
                pred = t_prime.net(tr.X).squeeze(-1)
                if task_view.task_type == "classification":
                    loss = F.binary_cross_entropy_with_logits(pred, tr.y.float())
                else:
                    loss = F.smooth_l1_loss(pred, tr.y.float(), beta=1.0)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 2.0)
                opt.step()
        t_prime.net.eval()
        return t_prime, {"n_modules": len(lora_weights), "warm_start_steps": self.warm_start_steps}


class ArmBHypernetPolicy(nn.Module, Improver):
    """Arm B1: RL-trained continuous Gaussian hypernetwork generating LoRA adapters.

    Trained strictly via black-box RL reward R = S(T', tau) - S(T, tau) — NEVER via
    backpropagation through the target model.
    """

    CODE_DIM = 10

    def __init__(
        self,
        context_dim: int = 24,
        hidden_dim: int = 64,
        name: str = "rl_arm_b_hypernet",
        lora_r_max: int = 8,
    ):
        super().__init__()
        self.name = name
        self.arm = "arm_b_hypernet"
        self.context_dim = context_dim
        self.backbone = LoRABackboneMLP(context_dim, hidden_dim, r_max=lora_r_max)
        self.mean_head = nn.Linear(hidden_dim, self.CODE_DIM)
        self.log_std = nn.Parameter(torch.full((self.CODE_DIM,), -0.6))
        # Initialize mean head small so initial actions are moderate
        nn.init.normal_(self.mean_head.weight, std=0.05)
        nn.init.zeros_(self.mean_head.bias)

    def distribution(self, ctx: torch.Tensor) -> torch.distributions.Normal:
        h = self.backbone(ctx.unsqueeze(0) if ctx.dim() == 1 else ctx)
        mean = self.mean_head(h).squeeze(0)
        std = torch.exp(self.log_std.clamp(-2.5, 0.5))
        return torch.distributions.Normal(mean, std)

    def sample_action(
        self,
        ctx: torch.Tensor,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dist = self.distribution(ctx)
        code = dist.mean if deterministic else dist.sample()
        log_prob = dist.log_prob(code).sum()
        entropy = dist.entropy().sum()
        return code.detach(), log_prob, entropy

    def evaluate_action(
        self,
        ctx: torch.Tensor,
        code: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dist = self.distribution(ctx)
        return dist.log_prob(code).sum(), dist.entropy().sum()

    @torch.no_grad()
    def propose(
        self,
        target: TargetModel,
        task_view: TaskView,
        seed: int = 0,
        deterministic: bool = False,
    ) -> Intervention:
        if not isinstance(target, TinyMLPTarget):
            raise TypeError("ArmBHypernetPolicy expects TinyMLPTarget")
        torch.manual_seed(seed)
        b_feats = extract_arm_b_features(target, task_view)
        code, _, _ = self.sample_action(b_feats["context"], deterministic=deterministic)
        lora_weights = _synthesize_lora_from_code(target, b_feats, code)
        return Intervention(
            arm=self.arm,
            payload={"lora_weights": lora_weights, "code": code.tolist()},
            maker_name=self.name,
        )


class ArmBWeightTokenPolicy(nn.Module, Improver):
    """Arm B2: RL-trained autoregressive discrete weight-token decoder generating LoRA adapters.

    Emits a sequence of 10 discrete weight tokens from a 17-value quantized codebook via a
    small GRU decoder conditioned on the task+target context, then decodes them into LoRA
    weights. Trained strictly via black-box RL reward.
    """

    CODEBOOK = torch.tensor(
        [-2.0, -1.2, -0.7, -0.4, -0.2, -0.08, -0.02, 0.0, 0.02, 0.08, 0.2, 0.4, 0.7, 1.0, 1.3, 1.8, 2.5],
        dtype=torch.float32,
    )
    SEQ_LEN = 10

    def __init__(
        self,
        context_dim: int = 24,
        hidden_dim: int = 64,
        name: str = "rl_arm_b_tokens",
        lora_r_max: int = 8,
    ):
        super().__init__()
        self.name = name
        self.arm = "arm_b_tokens"
        self.vocab_size = len(self.CODEBOOK)
        self.backbone = LoRABackboneMLP(context_dim, hidden_dim, r_max=lora_r_max)
        self.tok_emb = nn.Embedding(self.vocab_size + 1, 16)  # +1 for BOS token
        self.pos_emb = nn.Embedding(self.SEQ_LEN, 16)
        self.gru = nn.GRUCell(32, hidden_dim)
        self.lm_head = nn.Linear(hidden_dim, self.vocab_size)

    def sample_action(
        self,
        ctx: torch.Tensor,
        deterministic: bool = False,
    ) -> tuple[list[int], torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.backbone(ctx.unsqueeze(0) if ctx.dim() == 1 else ctx).squeeze(0)
        prev_tok = torch.tensor(self.vocab_size, dtype=torch.long)  # BOS
        tokens: list[int] = []
        log_prob = torch.zeros((), dtype=torch.float32)
        entropy = torch.zeros((), dtype=torch.float32)

        for pos in range(self.SEQ_LEN):
            inp = torch.cat([self.tok_emb(prev_tok), self.pos_emb(torch.tensor(pos))], dim=-1)
            h = self.gru(inp.unsqueeze(0), h.unsqueeze(0)).squeeze(0)
            dist = torch.distributions.Categorical(logits=self.lm_head(h))
            tok = dist.probs.argmax() if deterministic else dist.sample()
            tokens.append(int(tok.item()))
            log_prob = log_prob + dist.log_prob(tok)
            entropy = entropy + dist.entropy()
            prev_tok = tok

        code = self.CODEBOOK[torch.tensor(tokens, dtype=torch.long)]
        return tokens, code, log_prob, entropy

    def evaluate_action(
        self,
        ctx: torch.Tensor,
        tokens: list[int],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.backbone(ctx.unsqueeze(0) if ctx.dim() == 1 else ctx).squeeze(0)
        prev_tok = torch.tensor(self.vocab_size, dtype=torch.long)
        log_prob = torch.zeros((), dtype=torch.float32)
        entropy = torch.zeros((), dtype=torch.float32)

        for pos, t_id in enumerate(tokens):
            inp = torch.cat([self.tok_emb(prev_tok), self.pos_emb(torch.tensor(pos))], dim=-1)
            h = self.gru(inp.unsqueeze(0), h.unsqueeze(0)).squeeze(0)
            dist = torch.distributions.Categorical(logits=self.lm_head(h))
            tok = torch.tensor(t_id, dtype=torch.long)
            log_prob = log_prob + dist.log_prob(tok)
            entropy = entropy + dist.entropy()
            prev_tok = tok

        return log_prob, entropy

    @torch.no_grad()
    def propose(
        self,
        target: TargetModel,
        task_view: TaskView,
        seed: int = 0,
        deterministic: bool = False,
    ) -> Intervention:
        if not isinstance(target, TinyMLPTarget):
            raise TypeError("ArmBWeightTokenPolicy expects TinyMLPTarget")
        torch.manual_seed(seed)
        b_feats = extract_arm_b_features(target, task_view)
        tokens, code, _, _ = self.sample_action(b_feats["context"], deterministic=deterministic)
        lora_weights = _synthesize_lora_from_code(target, b_feats, code)
        return Intervention(
            arm=self.arm,
            payload={"lora_weights": lora_weights, "tokens": tokens, "code": code.tolist()},
            maker_name=self.name,
        )


class ArmBTextWeightAdapter:
    """Arm B3: Bridge to `mm.weightspace.tiny` text-based MLP weight writing (E09)."""

    def __init__(self, sgd_steps: int = 200, n_seeds: int = 3):
        self.sgd_steps = max(105, int(sgd_steps))
        self.n_seeds = n_seeds
        self._baselines: dict[str, tiny_ws.Baselines] = {}

    def get_baseline(self, fid: str) -> tiny_ws.Baselines:
        if fid not in self._baselines:
            self._baselines[fid] = tiny_ws.Baselines(fid, sgd_steps=self.sgd_steps, n_seeds=self.n_seeds)
        return self._baselines[fid]

    def evaluate_text_weights(self, fid: str, json_text: str) -> dict[str, Any]:
        base = self.get_baseline(fid)
        row = tiny_ws.score(fid, json_text, base)
        if row["parse"] == "ok":
            # Reward = R^2 improvement over random init baseline
            base_r2 = 1.0 - base.mse_rand / max(base.var, 1e-9)
            row["reward_r2"] = round(row["r2"] - base_r2, 4)
        else:
            row["reward_r2"] = -0.25
        return row
