"""E09 (Arm B, Level 0): can a language model write useful weights as text?

Target: an MLP  d_in -> 8 (tanh) -> 1  (17-33 numbers). The maker sees the formula
and 16 sample points and returns the weights as JSON. We score the weights on 256
fresh points and compare with:
  - zero weights and default random init,
  - SGD-equivalence: how many full-batch Adam steps from random init reach the same MSE,
  - warm start: 100 Adam steps from the maker's weights vs 100 steps from random init.
Tiny nets run on the CPU (cheap); the GPU stays with the maker LLM.
"""
from __future__ import annotations

import json
import math
import re

import torch

H = 8
FUNCS = {
    "linear": (1, "0.5*x + 1", lambda X: 0.5 * X[:, 0] + 1),
    "quadratic": (1, "x**2 - 1", lambda X: X[:, 0] ** 2 - 1),
    "sine": (1, "sin(2*x)", lambda X: torch.sin(2 * X[:, 0])),
    "abs": (1, "abs(x)", lambda X: X[:, 0].abs()),
    "relu": (1, "max(0, x)", lambda X: X[:, 0].clamp(min=0)),
    "sum2": (2, "x1 + x2", lambda X: X[:, 0] + X[:, 1]),
    "prod2": (2, "x1 * x2", lambda X: X[:, 0] * X[:, 1]),
}


def make_data(fid: str, n: int, seed: int):
    d, _, f = FUNCS[fid]
    g = torch.Generator().manual_seed(seed)
    X = torch.rand(n, d, generator=g) * 4 - 2
    return X, f(X)


def forward(p: dict, X):
    return torch.tanh(X @ p["W1"].T + p["b1"]) @ p["W2"] + p["b2"]


def mse(p, X, y) -> float:
    return float(((forward(p, X) - y) ** 2).mean())


def random_init(d: int, seed: int) -> dict:
    torch.manual_seed(seed)
    l1, l2 = torch.nn.Linear(d, H), torch.nn.Linear(H, 1)
    return {"W1": l1.weight.detach().clone(), "b1": l1.bias.detach().clone(),
            "W2": l2.weight.detach()[0].clone(), "b2": l2.bias.detach()[0].clone()}


def adam_curve(p0: dict, X, y, steps: int, lr: float = 1e-2) -> list[float]:
    p = {k: v.clone().requires_grad_(True) for k, v in p0.items()}
    opt = torch.optim.Adam(p.values(), lr=lr)
    curve = []
    for _ in range(steps):
        loss = ((forward(p, X) - y) ** 2).mean()
        curve.append(loss.detach().item())
        opt.zero_grad()
        loss.backward()
        opt.step()
    return curve


def build_conv(fid: str, seed: int) -> list[dict]:
    d, formula, _ = FUNCS[fid]
    X, y = make_data(fid, 16, seed)
    xs = "x" if d == 1 else "x1, x2"
    pts = "\n".join(f"({', '.join(f'{v:.3f}' for v in X[i].tolist())}) -> {y[i]:.3f}" for i in range(16))
    user = f"""Write the weights of a small neural network so that it computes y = {formula}
for inputs {xs} in the range [-2, 2].

Network: h = tanh(W1 @ input + b1); y = W2 . h + b2
Shapes: W1 is {H} rows x {d} columns, b1 has {H} numbers, W2 has {H} numbers, b2 is one number.

Sample points (input -> y):
{pts}

Think about how tanh units can build this function. Then return only JSON:
{{"W1": [[...], ...], "b1": [...], "W2": [...], "b2": 0.0}}"""
    return [{"role": "system", "content": "You are an expert at constructing neural network weights by hand."},
            {"role": "user", "content": user}]


def parse(text: str, d: int):
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None, "no_json"
    try:
        raw = json.loads(m.group(0))
        p = {"W1": torch.tensor(raw["W1"], dtype=torch.float32), "b1": torch.tensor(raw["b1"], dtype=torch.float32),
             "W2": torch.tensor(raw["W2"], dtype=torch.float32).reshape(-1),
             "b2": torch.tensor(float(raw["b2"]), dtype=torch.float32)}
    except Exception as e:  # noqa: BLE001
        return None, f"bad_json:{type(e).__name__}"
    if p["W1"].shape != (H, d) or p["b1"].shape != (H,) or p["W2"].shape != (H,):
        return None, f"bad_shape:{tuple(p['W1'].shape)},{tuple(p['b1'].shape)},{tuple(p['W2'].shape)}"
    if not all(torch.isfinite(v).all() for v in p.values()):
        return None, "non_finite"
    return {k: v.clamp(-100, 100) for k, v in p.items()}, "ok"


class Baselines:
    """Per-function reference numbers, computed once (CPU, a few seconds each)."""

    def __init__(self, fid: str, sgd_steps: int = 2000, n_seeds: int = 5):
        d = FUNCS[fid][0]
        self.Xtr, self.ytr = make_data(fid, 64, 1)
        self.Xte, self.yte = make_data(fid, 256, 2)
        self.var = float(self.yte.var(unbiased=False))
        self.mse_zero = mse({k: torch.zeros_like(v) for k, v in random_init(d, 0).items()}, self.Xte, self.yte)
        inits = [random_init(d, s) for s in range(n_seeds)]
        self.mse_rand = sum(mse(p, self.Xte, self.yte) for p in inits) / n_seeds
        curves = [adam_curve(p, self.Xtr, self.ytr, sgd_steps) for p in inits]
        self.curve = [sum(c[i] for c in curves) / n_seeds for i in range(sgd_steps)]
        self.sgd_steps = sgd_steps

    def equiv_steps(self, train_mse: float) -> int:
        for i, v in enumerate(self.curve):
            if v <= train_mse:
                return i
        return self.sgd_steps + 1  # not reached


def score(fid: str, text: str, base: Baselines) -> dict:
    d = FUNCS[fid][0]
    p, status = parse(text, d)
    row = {"func": fid, "parse": status, "mse_zero": round(base.mse_zero, 4),
           "mse_rand_init": round(base.mse_rand, 4), "var_y": round(base.var, 4)}
    if p is None:
        return row
    m_te = mse(p, base.Xte, base.yte)
    m_tr = mse(p, base.Xtr, base.ytr)
    warm = adam_curve(p, base.Xtr, base.ytr, 101)[-1]
    row.update({"mse": round(m_te, 4), "r2": round(1 - m_te / max(base.var, 1e-9), 4),
                "beats_zero": m_te < base.mse_zero, "beats_rand_init": m_te < base.mse_rand,
                "sgd_equiv_steps": base.equiv_steps(m_tr),
                "warm100_train_mse": round(warm, 5), "rand100_train_mse": round(base.curve[100], 5),
                "warm_start_helps": warm < base.curve[100]})
    if not math.isfinite(m_te):
        row["parse"] = "non_finite_output"
    return row
