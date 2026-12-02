"""Baseline improvers for controlled comparison against RL-trained Model-Makers.

Includes:
- `RandomArmAImprover`: uniformly samples Arm A training recipes.
- `RandomArmBImprover`: samples random Gaussian LoRA weights (Arm B).
- `PromptedHeuristicArmAImprover`: non-RL rule/prompted baseline mimicking a reasonable
  static/heuristic LLM recipe selector (no RL adaptation).
- `ConventionalLoRAImprover`: fixed standard LoRA fine-tuning baseline.
- `NoOpImprover`: identity baseline (R = 0).
"""
from __future__ import annotations

import random

import torch

from .arms import ARM_A_DEFAULT, ARM_A_SPACE
from .interfaces import Improver, Intervention, TargetModel, TaskView
from .level0_env import TinyMLPTarget, extract_context_features


class RandomArmAImprover(Improver):
    """Samples random training recipes uniformly from ARM_A_SPACE."""

    def __init__(self, name: str = "random_arm_a"):
        self.name = name
        self.arm = "arm_a"

    def propose(
        self,
        target: TargetModel,
        task_view: TaskView,
        seed: int = 0,
        deterministic: bool = False,
    ) -> Intervention:
        rng = random.Random(seed)
        payload = {k: rng.choice(vals) for k, vals in ARM_A_SPACE.items()}
        return Intervention(arm=self.arm, payload=payload, maker_name=self.name)


class ConventionalLoRAImprover(Improver):
    """Standard fixed-recipe LoRA fine-tuning baseline."""

    def __init__(self, recipe: dict | None = None, name: str = "conventional_lora"):
        self.name = name
        self.arm = "arm_a"
        self.recipe = dict(ARM_A_DEFAULT if recipe is None else recipe)

    def propose(
        self,
        target: TargetModel,
        task_view: TaskView,
        seed: int = 0,
        deterministic: bool = False,
    ) -> Intervention:
        return Intervention(arm=self.arm, payload=dict(self.recipe), maker_name=self.name)


class PromptedHeuristicArmAImprover(Improver):
    """Non-RL prompted/heuristic baseline: applies hand-written rules based on basic task stats.

    Represents a reasonable zero-shot prompted LLM that adjusts LR/rank loosely by sample size
    and task type, without RL experience on the target/task distribution.
    """

    def __init__(self, name: str = "prompted_baseline_arm_a"):
        self.name = name
        self.arm = "arm_a"

    def propose(
        self,
        target: TargetModel,
        task_view: TaskView,
        seed: int = 0,
        deterministic: bool = False,
    ) -> Intervention:
        if isinstance(target, TinyMLPTarget):
            ctx = extract_context_features(target, task_view)
            is_cls = float(ctx[1].item()) > 0.5
            n_train = int(task_view.train_data.X.shape[0])
        else:
            is_cls = task_view.task_type == "classification"
            n_train = 64

        payload = dict(ARM_A_DEFAULT)
        if is_cls:
            payload["lr"] = 1e-2
            payload["rank"] = 4
            payload["steps"] = 60
        elif n_train < 50:
            payload["lr"] = 1e-2
            payload["rank"] = 2
            payload["weight_decay"] = 1e-2
            payload["steps"] = 60
        else:
            payload["lr"] = 3e-2
            payload["rank"] = 4
            payload["steps"] = 60
        return Intervention(arm=self.arm, payload=payload, maker_name=self.name)


class RandomArmBImprover(Improver):
    """Random LoRA adapter weight perturbation baseline (Arm B)."""

    def __init__(self, scale: float = 0.25, rank: int = 2, name: str = "random_arm_b"):
        self.name = name
        self.arm = "arm_b_hypernet"
        self.scale = scale
        self.rank = rank

    def propose(
        self,
        target: TargetModel,
        task_view: TaskView,
        seed: int = 0,
        deterministic: bool = False,
    ) -> Intervention:
        if not isinstance(target, TinyMLPTarget):
            raise TypeError("RandomArmBImprover expects TinyMLPTarget")
        g = torch.Generator().manual_seed(seed)
        weights = {}
        for name, h in target.handles.items():
            r = min(self.rank, target.net.r_max)
            A = torch.randn((r, h.A.shape[1]), generator=g) * (1.0 / (h.A.shape[1] ** 0.5))
            B = torch.randn((h.B.shape[0], r), generator=g) * (1.0 / (h.B.shape[0] ** 0.5))
            weights[name] = (A, B, self.scale)
        return Intervention(arm=self.arm, payload={"lora_weights": weights}, maker_name=self.name)
