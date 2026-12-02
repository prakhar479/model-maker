"""Level 0 CPU-first synthetic environment: small LoRA-wrapped MLPs & diverse tasks.

Reuses `mm.lora.LoRALinear` so Arm A (LoRA training recipes) and Arm B (direct LoRA
weight generation) share the exact same adapter interface as Level 1 LLMs.

Task design goals:
- Disjoint splits: train, dev (visible in TaskView), reward_val (RL reward only),
  test (final held-out evaluation only).
- Genuine regime diversity so static/default recipes are suboptimal:
  * clean vs high label-noise / outlier regimes (rewards outlier trimming + regularization)
  * small-sample vs large-sample regimes (rewards appropriate rank, steps, jitter)
  * ill-conditioned feature scales (rewards smaller LR + grad clipping)
  * linear vs nonlinear curvature (rewards appropriate rank and step budget)
- Unseen task families and unseen target architectures for testing H1 generalization.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..lora import LoRALinear
from .interfaces import TargetModel, TargetSpec, TaskBundle, TaskView


@dataclass
class TensorSplit:
    X: torch.Tensor
    y: torch.Tensor


class TinyLoRAMLP(nn.Module):
    """Small MLP whose linear layers are wrapped with `mm.lora.LoRALinear`."""

    def __init__(
        self,
        input_dim: int = 4,
        hidden_dim: int = 16,
        output_dim: int = 1,
        n_layers: int = 1,
        activation: str = "tanh",
        r_max: int = 8,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.n_layers = n_layers
        self.activation_name = activation
        self.r_max = r_max

        self.act = {"tanh": torch.tanh, "relu": F.relu, "gelu": F.gelu}[activation]
        layers = []
        in_d = input_dim
        for _ in range(n_layers):
            base = nn.Linear(in_d, hidden_dim)
            layers.append(LoRALinear(base, r_max=r_max))
            in_d = hidden_dim
        self.hidden_layers = nn.ModuleList(layers)
        self.head = LoRALinear(nn.Linear(in_d, output_dim), r_max=r_max)

        # Freeze base weights; LoRA adapters A/B carry interventions.
        for name, p in self.named_parameters():
            if not name.endswith((".A", ".B")):
                p.requires_grad_(False)

    def lora_handles(self) -> dict[str, LoRALinear]:
        handles = {f"hidden_{i}": layer for i, layer in enumerate(self.hidden_layers)}
        handles["head"] = self.head
        return handles

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for layer in self.hidden_layers:
            h = self.act(layer(h))
        return h

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.forward_features(x)
        return self.head(h)


class TinyMLPTarget(TargetModel):
    """Level 0 TargetModel wrapping `TinyLoRAMLP`."""

    def __init__(
        self,
        model_id: str,
        arch: str,
        input_dim: int = 4,
        hidden_dim: int = 16,
        output_dim: int = 1,
        n_layers: int = 1,
        activation: str = "tanh",
        r_max: int = 8,
        seed: int = 0,
        init_scale: float = 1.0,
    ):
        self.model_id = model_id
        self.arch = arch
        torch.manual_seed(seed)
        self.net = TinyLoRAMLP(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            output_dim=output_dim,
            n_layers=n_layers,
            activation=activation,
            r_max=r_max,
        )
        if init_scale != 1.0:
            with torch.no_grad():
                for n, p in self.net.named_parameters():
                    if not n.endswith((".A", ".B")):
                        p.mul_(init_scale)
        self.handles = self.net.lora_handles()

    def spec(self) -> TargetSpec:
        n_params = sum(
            p.numel()
            for n, p in self.net.named_parameters()
            if not n.endswith((".A", ".B"))
        )
        return TargetSpec(
            model_id=self.model_id,
            arch=self.arch,
            n_params=n_params,
            lora_r_max=self.net.r_max,
            input_dim=self.net.input_dim,
            output_dim=self.net.output_dim,
            hidden_dim=self.net.hidden_dim,
            n_layers=self.net.n_layers,
            extra={"activation": self.net.activation_name},
        )

    def clone(self) -> TinyMLPTarget:
        cloned = copy.deepcopy(self)
        cloned.handles = cloned.net.lora_handles()
        return cloned

    def configure_lora(self, rank: int, alpha: float, modules: str, seed: int) -> list[nn.Parameter]:
        r = min(int(rank), self.net.r_max)
        g = torch.Generator(device="cpu").manual_seed(int(seed))
        params: list[nn.Parameter] = []
        with torch.no_grad():
            for name, h in self.handles.items():
                h.A.zero_()
                h.B.zero_()
                on = (
                    modules == "all"
                    or (modules == "head" and name == "head")
                    or (modules == "hidden" and name.startswith("hidden"))
                )
                h.active = on
                h.r = r if on else 0
                h.scale = (alpha / r) if (on and r > 0) else 0.0
                if on and r > 0:
                    bound = 1.0 / math.sqrt(h.A.shape[1])
                    init = (torch.rand(r, h.A.shape[1], generator=g) * 2 - 1) * bound
                    h.A[:r].copy_(init)
                    params.extend([h.A, h.B])
        return params

    def set_lora_weights(self, weights: dict[str, tuple[torch.Tensor, torch.Tensor, float]]) -> None:
        """Directly write LoRA (A, B, scale) matrices (Arm B interface)."""
        with torch.no_grad():
            for name, h in self.handles.items():
                if name in weights:
                    A, B, scale = weights[name]
                    r = min(A.shape[0], B.shape[1], self.net.r_max)
                    h.A.zero_()
                    h.B.zero_()
                    h.A[:r].copy_(A[:r].to(h.A.dtype))
                    h.B[:, :r].copy_(B[:, :r].to(h.B.dtype))
                    h.r = r
                    h.scale = float(scale)
                    h.active = r > 0
                else:
                    h.A.zero_()
                    h.B.zero_()
                    h.r = 0
                    h.scale = 0.0
                    h.active = False

    def disable_lora(self) -> None:
        for h in self.handles.values():
            h.active, h.r, h.scale = False, 0, 0.0

    @torch.no_grad()
    def predict(self, X: torch.Tensor) -> torch.Tensor:
        self.net.eval()
        return self.net(X)

    @torch.no_grad()
    def score(self, data: TensorSplit, task_type: str) -> float:
        self.net.eval()
        out = self.net(data.X)
        if task_type == "classification":
            if out.shape[-1] == 1:
                preds = (out.squeeze(-1) > 0.0).long()
            else:
                preds = out.argmax(dim=-1)
            return float((preds == data.y.long()).float().mean().item())
        # Bounded R^2 in [-1.0, 1.0] for regression stability
        pred = out.squeeze(-1)
        mse = float(((pred - data.y) ** 2).mean().item())
        var = float(data.y.var(unbiased=False).item())
        if not math.isfinite(mse):
            return -1.0
        r2 = 1.0 - mse / max(var, 1e-6)
        return float(max(-1.0, min(1.0, r2)))


# ------------------------------------------------------------------ Target Zoo
SEEN_ARCHS = {
    "mlp_h16_tanh": dict(hidden_dim=16, n_layers=1, activation="tanh", r_max=8),
    "mlp_h24_relu": dict(hidden_dim=24, n_layers=1, activation="relu", r_max=8),
}

UNSEEN_ARCHS = {
    "mlp_h32_gelu": dict(hidden_dim=32, n_layers=1, activation="gelu", r_max=8),
    "mlp_h20_2l_tanh": dict(hidden_dim=20, n_layers=2, activation="tanh", r_max=8),
}


def build_target_model(
    arch: str,
    seed: int = 0,
    input_dim: int = 4,
    output_dim: int = 1,
    init_scale: float = 1.0,
) -> TinyMLPTarget:
    all_archs = {**SEEN_ARCHS, **UNSEEN_ARCHS}
    if arch not in all_archs:
        raise KeyError(f"Unknown arch {arch}; expected one of {list(all_archs)}")
    cfg = all_archs[arch]
    return TinyMLPTarget(
        model_id=f"{arch}_s{seed}",
        arch=arch,
        input_dim=input_dim,
        output_dim=output_dim,
        seed=seed,
        init_scale=init_scale,
        **cfg,
    )


# ------------------------------------------------------------------ Task Suite
SEEN_FAMILIES = ("linear_clean", "linear_outliers", "quad_clean", "trig_small", "ill_cond", "cls_linear")
UNSEEN_FAMILIES = ("interaction_poly", "shifted_sine", "cls_radial")


def _generate_y(family: str, X: torch.Tensor, g: torch.Generator) -> tuple[torch.Tensor, str]:
    """Generate clean ground-truth targets for a task family."""
    w = torch.randn(X.shape[1], generator=g)
    w = w / (w.norm() + 1e-8) * 1.5
    b = float(torch.randn(1, generator=g).item() * 0.5)

    if family == "linear_clean":
        y = X @ w + b
        return y, "regression"
    if family == "linear_outliers":
        y = X @ w + b
        return y, "regression"
    if family == "quad_clean":
        w2 = torch.randn(X.shape[1], generator=g) * 0.6
        y = X @ w + (X ** 2) @ w2 + b
        return y, "regression"
    if family == "trig_small":
        freq = 1.2 + float(torch.rand(1, generator=g).item()) * 0.8
        y = torch.sin(freq * (X @ w)) + 0.35 * X[:, 0] + b
        return y, "regression"
    if family == "ill_cond":
        y = X @ w + 0.4 * (X[:, 0] * X[:, 1]) + b
        return y, "regression"
    if family == "cls_linear":
        logits = 2.0 * (X @ w + b)
        y = (logits > 0.0).long()
        return y, "classification"
    if family == "interaction_poly":
        y = 0.8 * (X @ w) + 0.7 * (X[:, 0] * X[:, 1] - X[:, 2] * X[:, 3]) + b
        return y, "regression"
    if family == "shifted_sine":
        phase = float(torch.rand(1, generator=g).item() * math.pi)
        y = torch.sin(1.4 * (X @ w) + phase) + 0.25 * (X[:, 1] ** 2) + b
        return y, "regression"
    if family == "cls_radial":
        r2 = (X[:, :2] ** 2).sum(dim=-1)
        thresh = float(r2.median().item())
        y = (r2 > thresh).long()
        return y, "classification"
    raise KeyError(f"Unknown task family: {family}")


def build_level0_task(
    family: str,
    task_seed: int,
    input_dim: int = 4,
    n_train: int | None = None,
    n_dev: int = 48,
    n_reward_val: int = 128,
    n_test: int = 192,
) -> TaskBundle:
    """Create a Level 0 TaskBundle with disjoint splits and regime-specific properties."""
    g_func = torch.Generator().manual_seed(task_seed * 1009 + 17)
    g_data = torch.Generator().manual_seed(task_seed * 2027 + 31)

    # Regime-specific defaults
    outlier_frac = 0.22 if family == "linear_outliers" else 0.0
    label_noise_std = 0.08 if family in ("trig_small", "shifted_sine") else 0.03
    if n_train is None:
        n_train = 36 if family == "trig_small" else 96

    def sample_X(n: int) -> torch.Tensor:
        X = torch.randn(n, input_dim, generator=g_data)
        if family == "ill_cond":
            scales = torch.tensor([3.5, 0.25, 2.0, 0.4][:input_dim])
            X = X * scales
        return X

    total = n_train + n_dev + n_reward_val + n_test
    X_all = sample_X(total)
    y_clean, task_type = _generate_y(family, X_all, g_func)

    # Split cleanly
    i1 = n_train
    i2 = i1 + n_dev
    i3 = i2 + n_reward_val

    X_tr, y_tr = X_all[:i1].clone(), y_clean[:i1].clone()
    X_dv, y_dv = X_all[i1:i2].clone(), y_clean[i1:i2].clone()
    X_rv, y_rv = X_all[i2:i3].clone(), y_clean[i2:i3].clone()
    X_te, y_te = X_all[i3:].clone(), y_clean[i3:].clone()

    # Corrupt ONLY train split (realistic noisy training data; clean val/test evaluation!)
    if task_type == "regression":
        y_tr = y_tr + torch.randn(y_tr.shape, generator=g_data) * label_noise_std
        if outlier_frac > 0:
            n_out = max(1, int(round(outlier_frac * n_train)))
            idx = torch.randperm(n_train, generator=g_data)[:n_out]
            signs = (torch.randint(0, 2, (n_out,), generator=g_data).float() * 2 - 1)
            y_tr[idx] = y_tr[idx] + signs * (6.0 + 3.0 * torch.rand(n_out, generator=g_data))
    else:
        # 5% label noise in training set only
        n_flip = max(1, int(round(0.05 * n_train)))
        idx = torch.randperm(n_train, generator=g_data)[:n_flip]
        y_tr[idx] = 1 - y_tr[idx]

    return TaskBundle(
        task_id=f"{family}_t{task_seed}",
        family=family,
        task_type=task_type,
        train_data=TensorSplit(X_tr, y_tr),
        dev_data=TensorSplit(X_dv, y_dv),
        reward_val_data=TensorSplit(X_rv, y_rv),
        test_data=TensorSplit(X_te, y_te),
        metadata={
            "n_train": n_train,
            "outlier_frac": outlier_frac,
            "label_noise_std": label_noise_std,
            "ill_conditioned": family == "ill_cond",
        },
    )


@torch.no_grad()
def extract_context_features(target: TinyMLPTarget, task_view: TaskView) -> torch.Tensor:
    """Compute a fixed-length (24-dim) diagnostic feature vector from TaskView + Target.

    Strictly uses ONLY `task_view.train_data` and `task_view.dev_data` (zero test leakage).
    Captures:
    - sample size & task type
    - input condition number / variance spread
    - target distribution skewness, kurtosis / outlier ratio (MAD-based)
    - linear fit R^2 on train (measures linearity vs nonlinearity)
    - target model capacity (hidden_dim, n_layers, base dev score, residual stats)
    """
    tr: TensorSplit = task_view.train_data
    dv: TensorSplit = task_view.dev_data
    X, y = tr.X, tr.y.float()
    n = float(X.shape[0])

    # Input scale / conditioning
    x_std = X.std(dim=0).clamp(min=1e-4)
    cond_ratio = float((x_std.max() / x_std.min()).clamp(max=20.0).item()) / 20.0
    x_norm = float(X.norm(dim=-1).mean().item()) / 5.0

    # Target robust stats & outlier indicator
    y_med = y.median()
    mad = (y - y_med).abs().median().clamp(min=1e-4)
    z_rob = (y - y_med).abs() / (1.4826 * mad)
    outlier_rate = float((z_rob > 3.5).float().mean().item())
    y_std = float(y.std().clamp(max=20.0).item()) / 5.0
    y_max_z = float(z_rob.max().clamp(max=20.0).item()) / 20.0

    # Quick ridge linear fit on train to measure linearity & residual noise
    ones = torch.ones(X.shape[0], 1)
    Xb = torch.cat([X, ones], dim=1)
    reg = 1e-2 * torch.eye(Xb.shape[1])
    try:
        beta = torch.linalg.solve(Xb.T @ Xb + reg, Xb.T @ y)
        y_lin = Xb @ beta
        lin_resid = y - y_lin
        lin_r2 = float(max(-1.0, min(1.0, 1.0 - (lin_resid ** 2).mean().item() / max(y.var().item(), 1e-5))))
        lin_mad_ratio = float((lin_resid.abs().max() / (lin_resid.abs().median() + 1e-4)).clamp(max=25.0).item()) / 25.0
    except RuntimeError:
        lin_r2 = 0.0
        lin_mad_ratio = 0.0

    # Quadratic probe on train
    X2 = torch.cat([X, X ** 2, ones], dim=1)
    reg2 = 5e-2 * torch.eye(X2.shape[1])
    try:
        beta2 = torch.linalg.solve(X2.T @ X2 + reg2, X2.T @ y)
        q_resid = y - X2 @ beta2
        quad_r2 = float(max(-1.0, min(1.0, 1.0 - (q_resid ** 2).mean().item() / max(y.var().item(), 1e-5))))
    except RuntimeError:
        quad_r2 = lin_r2

    # Base target diagnostics on train & dev (NO test!)
    target.net.eval()
    base_tr_pred = target.net(X).squeeze(-1)
    base_dev_score = target.score(dv, task_view.task_type)
    base_tr_score = target.score(tr, task_view.task_type)
    if task_view.task_type == "classification":
        target_y = (y * 2.0 - 1.0)
    else:
        target_y = y
    resid = target_y - base_tr_pred
    resid_std = float(resid.std().clamp(max=20.0).item()) / 5.0
    resid_mean = float(resid.mean().clamp(-10.0, 10.0).item()) / 5.0

    # Per-feature correlation with residual (4 dims)
    Xc = X - X.mean(dim=0, keepdim=True)
    rc = resid - resid.mean()
    corr = (Xc.T @ rc) / (Xc.norm(dim=0).clamp(min=1e-4) * rc.norm().clamp(min=1e-4))
    corr = corr.clamp(-1.0, 1.0)

    spec = target.spec()
    is_cls = 1.0 if task_view.task_type == "classification" else 0.0
    feats = [
        math.log(max(n, 2.0)) / 6.0,
        is_cls,
        cond_ratio,
        x_norm,
        outlier_rate,
        y_std,
        y_max_z,
        lin_r2,
        quad_r2,
        quad_r2 - lin_r2,
        lin_mad_ratio,
        base_dev_score,
        base_tr_score,
        resid_std,
        resid_mean,
        spec.hidden_dim / 32.0,
        spec.n_layers / 2.0,
        spec.lora_r_max / 8.0,
        1.0 if spec.extra.get("activation") == "tanh" else 0.0,
        1.0 if spec.extra.get("activation") == "relu" else 0.0,
    ] + corr.tolist()
    return torch.tensor(feats, dtype=torch.float32)


@torch.no_grad()
def extract_arm_b_features(target: TinyMLPTarget, task_view: TaskView) -> dict[str, torch.Tensor]:
    """Compute target-aligned sufficient statistics on TaskView.train_data for Arm B.

    Returns:
      - `context`: 24-dim global task+target summary
      - `H_tr`: (N, hidden_dim) base hidden activations on train
      - `X_tr`: (N, input_dim) train inputs
      - `resid_tr`: (N,) residual (y_target - base_pred) on train
      - `head_basis`: (hidden_dim,) ridge-like correlation vector between H_tr and resid_tr
      - `hidden_basis`: (hidden_dim, input_dim) correlation matrix between H_tr*resid_tr and X_tr
    All computed strictly from `task_view.train_data` (zero test leakage).
    """
    tr: TensorSplit = task_view.train_data
    X = tr.X
    y = (tr.y.float() * 2.0 - 1.0) if task_view.task_type == "classification" else tr.y.float()
    target.net.eval()
    H = target.net.forward_features(X)  # (N, hidden_dim)
    base_pred = target.net.head(H).squeeze(-1)  # (N,)
    resid = y - base_pred

    # Robust clipping of extreme outliers in residual for stable basis estimation
    med = resid.median()
    mad = (resid - med).abs().median().clamp(min=1e-3)
    resid_rob = resid.clamp(med - 3.5 * 1.4826 * mad, med + 3.5 * 1.4826 * mad)

    # Ridge solution in hidden space: (H^T H + lam I)^-1 H^T resid_rob  -> shape (hidden_dim,)
    d_h = H.shape[1]
    eye_h = torch.eye(d_h)
    head_basis = torch.linalg.solve(H.T @ H + 1.0 * eye_h, H.T @ resid_rob)
    head_basis_weak = torch.linalg.solve(H.T @ H + 10.0 * eye_h, H.T @ resid_rob)
    head_basis_strong = torch.linalg.solve(H.T @ H + 0.1 * eye_h, H.T @ resid_rob)

    # Input-to-hidden correlation basis: (hidden_dim, input_dim)
    H_norm = H / (H.norm(dim=0, keepdim=True) + 1e-4)
    X_norm = X / (X.norm(dim=0, keepdim=True) + 1e-4)
    hidden_basis = (H_norm * resid_rob.unsqueeze(-1)).T @ X_norm / max(float(X.shape[0]), 1.0)

    return {
        "context": extract_context_features(target, task_view),
        "head_basis_low_reg": head_basis_strong,
        "head_basis_mid_reg": head_basis,
        "head_basis_high_reg": head_basis_weak,
        "hidden_basis": hidden_basis,
    }
