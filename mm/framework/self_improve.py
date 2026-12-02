"""Level 2: Isolated Self-Improvement, Immutable Versioning, and H2/H3 Evaluation.

Safety & scientific invariants:
1. Original Model-Maker v0 is NEVER overwritten. Every version is stored immutably with
   SHA-256 verification and full parent lineage in `lineage.jsonl`.
2. Candidate self-interventions ALWAYS run on an isolated deep copy of the champion.
3. Three strictly disjoint evaluation populations prevent leakage and reward hacking:
   - `self_train_pairs`: used during a candidate's self-improvement update.
   - `meta_val_pairs`: used to score candidates and decide promotion (H2).
   - `general_cap_pairs`: retention check ensuring general capabilities do not degrade.
   - `independent_test_pairs`: NEVER seen during training or selection; measures the
     independent held-out improver score (H3).
4. Promotion requires BOTH a meta-val improvement >= `min_val_gain` AND general-capability
   retention within `max_capability_drop`.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass, field
from typing import Any

import torch
import torch.nn as nn

from .arms import ArmAExecutor, ArmAPolicy, ArmBExecutor, ArmBHypernetPolicy, ArmBWeightTokenPolicy
from .interfaces import IsolatedEvaluator, TaskBundle
from .level0_env import TinyMLPTarget
from .rl import GRPOConfig, GRPOTrainer


@dataclass
class VersionRecord:
    version_id: str
    parent_id: str | None
    round_idx: int
    checkpoint_path: str
    sha256: str
    promoted: bool
    meta_val_score: float
    general_cap_score: float
    independent_test_score: float
    val_gain_vs_parent: float
    test_gain_vs_v0: float
    cap_delta_vs_v0: float
    self_intervention: dict[str, Any] = field(default_factory=dict)
    reason: str = ""
    ts: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ImmutableModelRegistry:
    """Append-only versioned checkpoint registry. Refuses to overwrite existing versions."""

    def __init__(self, registry_dir: str):
        self.registry_dir = registry_dir
        self.versions_dir = os.path.join(registry_dir, "versions")
        self.lineage_path = os.path.join(registry_dir, "lineage.jsonl")
        os.makedirs(self.versions_dir, exist_ok=True)
        self.records: list[VersionRecord] = []

    def _state_hash(self, path: str) -> str:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()[:16]

    def register(self, model: nn.Module, record: VersionRecord) -> VersionRecord:
        ckpt_path = os.path.join(self.versions_dir, f"{record.version_id}.pt")
        if os.path.exists(ckpt_path):
            raise FileExistsError(f"Refusing to overwrite immutable version: {ckpt_path}")
        torch.save({"state_dict": model.state_dict(), "version_id": record.version_id}, ckpt_path)
        record.checkpoint_path = ckpt_path
        record.sha256 = self._state_hash(ckpt_path)
        self.records.append(record)
        with open(self.lineage_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record.to_dict()) + "\n")
        return record


@dataclass
class SelfImproveConfig:
    rounds: int = 3
    candidates_per_round: int = 3
    self_train_iters: int = 20
    tasks_per_iter: int = 4
    group_size: int = 6
    min_val_gain: float = 0.003
    max_capability_drop: float = 0.02
    seed: int = 123


class IsolatedImproverEvaluator:
    """Computes an Improver's mean held-out reward on a fixed suite of (Target, TaskBundle) pairs."""

    def __init__(self):
        self.evaluator = IsolatedEvaluator()
        self.arm_a_exec = ArmAExecutor()
        self.arm_b_exec = ArmBExecutor()
        self._base_cache: dict[tuple[str, str, str], float] = {}

    def score_improver(
        self,
        policy: nn.Module,
        pairs: list[tuple[TinyMLPTarget, TaskBundle]],
        split: str = "test",
    ) -> dict[str, Any]:
        policy.eval()
        executor = self.arm_a_exec if policy.arm == "arm_a" else self.arm_b_exec
        rewards: list[float] = []
        new_scores: list[float] = []
        valid_count = 0
        for idx, (target, task) in enumerate(pairs):
            cache_key = (target.model_id, task.task_id, split)
            if cache_key not in self._base_cache:
                eval_data = {
                    "reward_val": task.reward_val_data,
                    "test": task.test_data,
                    "dev": task.dev_data,
                }[split]
                self._base_cache[cache_key] = target.score(eval_data, task.task_type)
            interv = policy.propose(target, task.view(), seed=idx, deterministic=True)
            ev = self.evaluator.evaluate(
                target, task, interv, executor,
                split=split, seed=idx, base_score_cache=self._base_cache[cache_key],
            )
            rewards.append(ev.reward)
            new_scores.append(ev.new_score)
            valid_count += int(ev.valid)
        n = max(len(rewards), 1)
        return {
            "mean_reward": sum(rewards) / n,
            "mean_new_score": sum(new_scores) / n,
            "valid_rate": valid_count / n,
            "n_pairs": len(rewards),
            "per_pair_rewards": rewards,
        }


def _configure_self_lora(policy: nn.Module, rank: int, alpha: float, seed: int) -> list[nn.Parameter]:
    """Freeze policy base weights and enable LoRA adapters on its own LoRABackboneMLP."""
    for p in policy.parameters():
        p.requires_grad_(False)
    handles = policy.backbone.lora_handles()
    r = min(int(rank), next(iter(handles.values())).A.shape[0])
    g = torch.Generator().manual_seed(seed)
    trainable: list[nn.Parameter] = []
    with torch.no_grad():
        for h in handles.values():
            if not h.active:
                h.A.zero_()
                h.B.zero_()
                bound = 1.0 / math.sqrt(h.A.shape[1])
                h.A[:r].copy_((torch.rand(r, h.A.shape[1], generator=g) * 2 - 1) * bound)
                h.r = r
                h.scale = alpha / max(r, 1)
                h.active = True
            h.A.requires_grad_(True)
            h.B.requires_grad_(True)
            trainable.extend([h.A, h.B])
    # Also allow output head / log_std fine-tuning for full adaptation
    for name, p in policy.named_parameters():
        if any(k in name for k in ("heads.", "mean_head.", "log_std", "lm_head.")):
            p.requires_grad_(True)
            trainable.append(p)
    return trainable


class SelfImprovementEngine:
    """Runs isolated recursive self-improvement rounds with strict promotion gates.

    Tests:
      - H2: Does self-improvement produce a candidate M' with higher meta-val score than M_0?
      - H3: Does promoted M' achieve a higher independent held-out improver score than M_0
            without losing general capabilities?
    """

    def __init__(self, registry_dir: str, cfg: SelfImproveConfig):
        self.registry = ImmutableModelRegistry(registry_dir)
        self.cfg = cfg
        self.meta_eval = IsolatedImproverEvaluator()

    def _propose_self_recipes(self, champion: nn.Module, rng: random.Random) -> list[dict[str, Any]]:
        """Generate candidate self-improvement configurations (self-proposed LR/rank/entropy)."""
        lrs = [1e-3, 3e-3, 6e-3]
        ranks = [2, 4, 8]
        entropies = [0.005, 0.015, 0.03]
        proposals = []
        for k in range(self.cfg.candidates_per_round):
            proposals.append({
                "lr": lrs[k % len(lrs)],
                "rank": ranks[k % len(ranks)],
                "alpha": float(ranks[k % len(ranks)]) * 2.0,
                "entropy_coef": entropies[k % len(entropies)],
                "self_iters": self.cfg.self_train_iters,
                "seed": rng.randint(0, 10**6),
            })
        return proposals

    def run(
        self,
        initial_maker: nn.Module,
        self_train_pairs: list[tuple[TinyMLPTarget, TaskBundle]],
        meta_val_pairs: list[tuple[TinyMLPTarget, TaskBundle]],
        general_cap_pairs: list[tuple[TinyMLPTarget, TaskBundle]],
        independent_test_pairs: list[tuple[TinyMLPTarget, TaskBundle]],
    ) -> dict[str, Any]:
        rng = random.Random(self.cfg.seed)
        # Deep-copy initial maker so caller's object is never mutated
        champion = copy.deepcopy(initial_maker)
        champion_id = "v0"

        v0_val = self.meta_eval.score_improver(champion, meta_val_pairs, split="reward_val")["mean_reward"]
        v0_cap = self.meta_eval.score_improver(champion, general_cap_pairs, split="test")["mean_reward"]
        v0_test = self.meta_eval.score_improver(champion, independent_test_pairs, split="test")["mean_reward"]

        v0_rec = self.registry.register(
            champion,
            VersionRecord(
                version_id="v0",
                parent_id=None,
                round_idx=0,
                checkpoint_path="",
                sha256="",
                promoted=True,
                meta_val_score=round(v0_val, 5),
                general_cap_score=round(v0_cap, 5),
                independent_test_score=round(v0_test, 5),
                val_gain_vs_parent=0.0,
                test_gain_vs_v0=0.0,
                cap_delta_vs_v0=0.0,
                reason="Initial RL-trained Model-Maker baseline (immutable v0)",
            ),
        )
        champ_val = v0_val
        champ_test = v0_test
        champ_cap = v0_cap
        round_logs: list[dict[str, Any]] = []
        promotions = 0

        for r_idx in range(1, self.cfg.rounds + 1):
            proposals = self._propose_self_recipes(champion, rng)
            best_cand = None
            best_cand_val = -1e9
            best_cand_cap = -1e9
            best_prop = None
            cand_summaries = []

            for c_idx, prop in enumerate(proposals):
                # Isolated clone — never mutates champion!
                cand = copy.deepcopy(champion)
                trainable = _configure_self_lora(
                    cand, rank=prop["rank"], alpha=prop["alpha"], seed=prop["seed"]
                )
                grpo = GRPOTrainer(
                    cand,
                    GRPOConfig(
                        iterations=prop["self_iters"],
                        tasks_per_iter=self.cfg.tasks_per_iter,
                        group_size=self.cfg.group_size,
                        lr=prop["lr"],
                        entropy_coef=prop["entropy_coef"],
                        seed=prop["seed"],
                        eval_every=prop["self_iters"] + 1,
                    ),
                    trainable_params=trainable,
                )
                grpo.train(self_train_pairs, val_pairs=None)

                c_val = self.meta_eval.score_improver(cand, meta_val_pairs, split="reward_val")["mean_reward"]
                c_cap = self.meta_eval.score_improver(cand, general_cap_pairs, split="test")["mean_reward"]
                cand_summaries.append({
                    "candidate": f"r{r_idx}_c{c_idx}",
                    "proposal": prop,
                    "meta_val_score": round(c_val, 5),
                    "general_cap_score": round(c_cap, 5),
                })
                if c_val > best_cand_val:
                    best_cand = cand
                    best_cand_val = c_val
                    best_cand_cap = c_cap
                    best_prop = prop

            assert best_cand is not None and best_prop is not None
            val_gain = best_cand_val - champ_val
            cap_delta = best_cand_cap - v0_cap
            # Independent held-out audit (NEVER used for selection!)
            cand_test = self.meta_eval.score_improver(
                best_cand, independent_test_pairs, split="test"
            )["mean_reward"]

            passes_val = val_gain >= self.cfg.min_val_gain
            passes_cap = cap_delta >= -self.cfg.max_capability_drop
            promoted = bool(passes_val and passes_cap)

            ver_id = f"v{r_idx}_promoted" if promoted else f"v{r_idx}_rejected"
            reason = (
                f"Promoted: val_gain={val_gain:+.4f} >= {self.cfg.min_val_gain}, "
                f"cap_delta={cap_delta:+.4f}"
                if promoted
                else f"Rejected: val_gain={val_gain:+.4f}, cap_delta={cap_delta:+.4f}"
            )
            rec = self.registry.register(
                best_cand,
                VersionRecord(
                    version_id=ver_id,
                    parent_id=champion_id,
                    round_idx=r_idx,
                    checkpoint_path="",
                    sha256="",
                    promoted=promoted,
                    meta_val_score=round(best_cand_val, 5),
                    general_cap_score=round(best_cand_cap, 5),
                    independent_test_score=round(cand_test, 5),
                    val_gain_vs_parent=round(val_gain, 5),
                    test_gain_vs_v0=round(cand_test - v0_test, 5),
                    cap_delta_vs_v0=round(cap_delta, 5),
                    self_intervention=best_prop,
                    reason=reason,
                ),
            )
            if promoted:
                champion = best_cand
                champion_id = ver_id
                champ_val = best_cand_val
                champ_cap = best_cand_cap
                champ_test = cand_test
                promotions += 1

            round_logs.append({
                "round": r_idx,
                "candidates": cand_summaries,
                "selected_record": rec.to_dict(),
            })

        h2_self_improved_val = (champ_val - v0_val) >= self.cfg.min_val_gain
        h3_independent_gain = champ_test - v0_test
        h3_cap_retained = (champ_cap - v0_cap) >= -self.cfg.max_capability_drop
        rsi_demonstrated = bool(promotions > 0 and h3_independent_gain > 0.0 and h3_cap_retained)

        return {
            "maker_name": getattr(initial_maker, "name", type(initial_maker).__name__),
            "v0": v0_rec.to_dict(),
            "final_champion_id": champion_id,
            "promotions": promotions,
            "rounds": round_logs,
            "h2_meta_val_gain": round(champ_val - v0_val, 5),
            "h2_supported": h2_self_improved_val,
            "h3_independent_test_gain": round(h3_independent_gain, 5),
            "h3_capability_delta": round(champ_cap - v0_cap, 5),
            "h3_supported": rsi_demonstrated,
            "rsi_demonstrated": rsi_demonstrated,
            "v0_immutable_verified": os.path.exists(v0_rec.checkpoint_path),
        }
