"""Core abstractions and isolated evaluation contracts for Model-Maker.

Design invariants:
1. Leakage prevention: Improvers only ever receive `TaskView` (train + dev) and
   `TargetSpec`. They never receive `TaskBundle.reward_val` or `TaskBundle.test`.
2. Immutability: Applying an intervention always clones the target model so the
   original target T is never mutated in place.
3. Reward definition: R(T, T', tau) = S(T', tau) - S(T, tau), measured on an
   isolated split (`reward_val` during RL training, `test` during final audit).
"""
from __future__ import annotations

import json
import os
import time
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class TaskView:
    """Visible view of a task passed to an Improver. Contains NO reward_val or test data."""

    task_id: str
    family: str
    task_type: str  # "regression" | "classification" | "lm"
    train_data: Any
    dev_data: Any
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class TaskBundle:
    """Full task with isolated splits. Only the Evaluator may touch reward_val / test."""

    task_id: str
    family: str
    task_type: str
    train_data: Any
    dev_data: Any
    reward_val_data: Any
    test_data: Any
    metadata: dict[str, Any] = field(default_factory=dict)

    def view(self) -> TaskView:
        return TaskView(
            task_id=self.task_id,
            family=self.family,
            task_type=self.task_type,
            train_data=self.train_data,
            dev_data=self.dev_data,
            metadata=dict(self.metadata),
        )


@dataclass(frozen=True)
class TargetSpec:
    """Observable metadata describing a target model (no held-out scores)."""

    model_id: str
    arch: str
    n_params: int
    lora_r_max: int
    input_dim: int
    output_dim: int
    hidden_dim: int
    n_layers: int
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class Intervention:
    """A proposed modification to a target model produced by Arm A or Arm B."""

    arm: str  # "arm_a" | "arm_b_hypernet" | "arm_b_tokens" | "arm_b_text"
    payload: dict[str, Any]
    maker_name: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class EvalResult:
    """Outcome of applying an intervention and evaluating T vs T'."""

    task_id: str
    family: str
    model_id: str
    arch: str
    arm: str
    maker_name: str
    split: str  # "reward_val" | "test" | "dev"
    base_score: float
    new_score: float
    reward: float
    wall_s: float
    valid: bool = True
    error: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Experience:
    """Single RL transition (context, intervention, scalar reward)."""

    step: int
    task_id: str
    family: str
    model_id: str
    arm: str
    base_score: float
    new_score: float
    reward: float
    payload: dict[str, Any]
    valid: bool = True
    ts: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ExperienceBuffer:
    """Append-only structured experience store with optional JSONL persistence."""

    def __init__(self, log_path: str | None = None):
        self.items: list[Experience] = []
        self.log_path = log_path
        if log_path:
            os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)

    def add(self, exp: Experience) -> None:
        self.items.append(exp)
        if self.log_path:
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(exp.to_dict(), default=str) + "\n")

    def __len__(self) -> int:
        return len(self.items)

    def mean_reward(self, last_n: int | None = None) -> float:
        subset = self.items[-last_n:] if last_n else self.items
        if not subset:
            return 0.0
        return sum(e.reward for e in subset) / len(subset)


class TargetModel(ABC):
    """Abstract interface for a target model that can be cloned, adapted, and scored."""

    @abstractmethod
    def spec(self) -> TargetSpec:
        """Return immutable structural description of the target model."""

    @abstractmethod
    def clone(self) -> TargetModel:
        """Return an independent deep copy so interventions never mutate the base model."""

    @abstractmethod
    def score(self, data: Any, task_type: str) -> float:
        """Evaluate the model on a data split and return a scalar score (higher is better)."""


class InterventionExecutor(ABC):
    """Applies an Intervention to a cloned TargetModel using only TaskView."""

    @abstractmethod
    def apply(
        self,
        target: TargetModel,
        task_view: TaskView,
        intervention: Intervention,
        seed: int = 0,
    ) -> tuple[TargetModel, dict[str, Any]]:
        """Return (new_target_T_prime, execution_info). Must NOT mutate `target`."""


class Improver(ABC):
    """Any Model-Maker (RL policy, prompted baseline, random, or conventional trainer)."""

    name: str
    arm: str

    @abstractmethod
    def propose(
        self,
        target: TargetModel,
        task_view: TaskView,
        seed: int = 0,
        deterministic: bool = False,
    ) -> Intervention:
        """Generate an intervention using ONLY `target` (forward on train/dev) and `task_view`."""


class IsolatedEvaluator:
    """Evaluates an intervention strictly on an isolated split (`reward_val` or `test`).

    Computes R = S(T', tau) - S(T, tau) without exposing evaluation data to the maker.
    """

    def evaluate(
        self,
        target: TargetModel,
        task: TaskBundle,
        intervention: Intervention,
        executor: InterventionExecutor,
        split: str = "test",
        seed: int = 0,
        base_score_cache: float | None = None,
    ) -> EvalResult:
        if split not in ("reward_val", "test", "dev"):
            raise ValueError(f"Unsupported split: {split}")
        eval_data = {
            "reward_val": task.reward_val_data,
            "test": task.test_data,
            "dev": task.dev_data,
        }[split]
        spec = target.spec()
        t0 = time.perf_counter()
        base_score = (
            float(base_score_cache)
            if base_score_cache is not None
            else float(target.score(eval_data, task.task_type))
        )
        try:
            new_target, info = executor.apply(target, task.view(), intervention, seed=seed)
            new_score = float(new_target.score(eval_data, task.task_type))
            if new_score != new_score or abs(new_score) > 1e6:  # NaN / inf guard
                raise ValueError(f"Non-finite or exploded score: {new_score}")
            reward = new_score - base_score
            return EvalResult(
                task_id=task.task_id,
                family=task.family,
                model_id=spec.model_id,
                arch=spec.arch,
                arm=intervention.arm,
                maker_name=intervention.maker_name,
                split=split,
                base_score=base_score,
                new_score=new_score,
                reward=reward,
                wall_s=round(time.perf_counter() - t0, 4),
                valid=True,
                extra=info,
            )
        except Exception as exc:  # noqa: BLE001
            return EvalResult(
                task_id=task.task_id,
                family=task.family,
                model_id=spec.model_id,
                arch=spec.arch,
                arm=intervention.arm,
                maker_name=intervention.maker_name,
                split=split,
                base_score=base_score,
                new_score=base_score,
                reward=-0.25,
                wall_s=round(time.perf_counter() - t0, 4),
                valid=False,
                error=f"{type(exc).__name__}: {str(exc)[:200]}",
            )
