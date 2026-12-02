"""Reinforcement Learning loop for Model-Maker (GRPO / Group-Relative Policy Optimization).

Trains any RL Model-Maker (`ArmAPolicy`, `ArmBHypernetPolicy`, `ArmBWeightTokenPolicy`)
strictly from black-box rewards:
    R = S(T', tau) - S(T, tau)
computed on the isolated `reward_val` split. Never accesses `TaskBundle.test_data` and
never backpropagates through the target model's loss.
"""
from __future__ import annotations

import json
import os
import random
import time
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

from .arms import (
    ArmAExecutor,
    ArmAPolicy,
    ArmBExecutor,
    ArmBHypernetPolicy,
    ArmBWeightTokenPolicy,
    _synthesize_lora_from_code,
)
from .interfaces import Experience, ExperienceBuffer, Intervention, IsolatedEvaluator, TaskBundle
from .level0_env import TinyMLPTarget, extract_arm_b_features, extract_context_features


@dataclass
class GRPOConfig:
    iterations: int = 80
    tasks_per_iter: int = 4
    group_size: int = 6
    lr: float = 3e-3
    entropy_coef: float = 0.015
    kl_coef: float = 0.0
    grad_clip: float = 1.0
    seed: int = 42
    eval_every: int = 10
    checkpoint_dir: str | None = None
    log_path: str | None = None


class GRPOTrainer:
    """Group-Relative Policy Optimization (REINFORCE with per-task group baseline).

    For each sampled (target, task) pair:
      1. Sample G interventions from the current policy using ONLY `task.view()`.
      2. Execute each intervention on an isolated clone of `target`.
      3. Measure scalar reward R_i = S(T'_i, tau) - S(T, tau) on `task.reward_val_data`.
      4. Compute group-relative advantage A_i = (R_i - mean(R)) / (std(R) + eps).
      5. Update policy parameters via -mean(A_i * log pi(a_i | s)) - entropy_coef * H.
    """

    def __init__(
        self,
        policy: nn.Module,
        cfg: GRPOConfig,
        trainable_params: list[nn.Parameter] | None = None,
    ):
        self.policy = policy
        self.cfg = cfg
        self.evaluator = IsolatedEvaluator()
        self.arm_a_exec = ArmAExecutor()
        self.arm_b_exec = ArmBExecutor()
        params = list(trainable_params) if trainable_params is not None else [
            p for p in policy.parameters() if p.requires_grad
        ]
        self.optimizer = torch.optim.Adam(params, lr=cfg.lr)
        self.params = params
        self.buffer = ExperienceBuffer(
            log_path=os.path.join(os.path.dirname(cfg.log_path), "experiences.jsonl")
            if cfg.log_path
            else None
        )
        if cfg.log_path:
            os.makedirs(os.path.dirname(os.path.abspath(cfg.log_path)), exist_ok=True)
        if cfg.checkpoint_dir:
            os.makedirs(cfg.checkpoint_dir, exist_ok=True)

    def _rollout_group(
        self,
        target: TinyMLPTarget,
        task: TaskBundle,
        group_size: int,
        step: int,
        rng: random.Random,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], list[float], float]:
        view = task.view()
        base_score = target.score(task.reward_val_data, task.task_type)
        log_probs: list[torch.Tensor] = []
        entropies: list[torch.Tensor] = []
        rewards: list[float] = []

        if isinstance(self.policy, ArmAPolicy):
            ctx = extract_context_features(target, view)
            for g_idx in range(group_size):
                _, payload, lp, ent = self.policy.sample_action(ctx, deterministic=False)
                interv = Intervention(arm="arm_a", payload=payload, maker_name=self.policy.name)
                ev = self.evaluator.evaluate(
                    target, task, interv, self.arm_a_exec,
                    split="reward_val", seed=rng.randint(0, 10**6), base_score_cache=base_score,
                )
                log_probs.append(lp)
                entropies.append(ent)
                rewards.append(ev.reward)
                self.buffer.add(
                    Experience(
                        step=step, task_id=task.task_id, family=task.family,
                        model_id=target.model_id, arm="arm_a",
                        base_score=ev.base_score, new_score=ev.new_score,
                        reward=ev.reward, payload=payload, valid=ev.valid,
                    )
                )
        elif isinstance(self.policy, ArmBHypernetPolicy):
            b_feats = extract_arm_b_features(target, view)
            ctx = b_feats["context"]
            for g_idx in range(group_size):
                code, lp, ent = self.policy.sample_action(ctx, deterministic=False)
                lora_w = _synthesize_lora_from_code(target, b_feats, code)
                interv = Intervention(
                    arm="arm_b_hypernet",
                    payload={"lora_weights": lora_w, "code": code.tolist()},
                    maker_name=self.policy.name,
                )
                ev = self.evaluator.evaluate(
                    target, task, interv, self.arm_b_exec,
                    split="reward_val", seed=rng.randint(0, 10**6), base_score_cache=base_score,
                )
                log_probs.append(lp)
                entropies.append(ent)
                rewards.append(ev.reward)
                self.buffer.add(
                    Experience(
                        step=step, task_id=task.task_id, family=task.family,
                        model_id=target.model_id, arm="arm_b_hypernet",
                        base_score=ev.base_score, new_score=ev.new_score,
                        reward=ev.reward, payload={"code": [round(x, 3) for x in code.tolist()]},
                        valid=ev.valid,
                    )
                )
        elif isinstance(self.policy, ArmBWeightTokenPolicy):
            b_feats = extract_arm_b_features(target, view)
            ctx = b_feats["context"]
            for g_idx in range(group_size):
                tokens, code, lp, ent = self.policy.sample_action(ctx, deterministic=False)
                lora_w = _synthesize_lora_from_code(target, b_feats, code)
                interv = Intervention(
                    arm="arm_b_tokens",
                    payload={"lora_weights": lora_w, "tokens": tokens},
                    maker_name=self.policy.name,
                )
                ev = self.evaluator.evaluate(
                    target, task, interv, self.arm_b_exec,
                    split="reward_val", seed=rng.randint(0, 10**6), base_score_cache=base_score,
                )
                log_probs.append(lp)
                entropies.append(ent)
                rewards.append(ev.reward)
                self.buffer.add(
                    Experience(
                        step=step, task_id=task.task_id, family=task.family,
                        model_id=target.model_id, arm="arm_b_tokens",
                        base_score=ev.base_score, new_score=ev.new_score,
                        reward=ev.reward, payload={"tokens": tokens},
                        valid=ev.valid,
                    )
                )
        else:
            raise TypeError(f"Unsupported policy type: {type(self.policy).__name__}")

        return log_probs, entropies, rewards, base_score

    def train(
        self,
        train_pairs: list[tuple[TinyMLPTarget, TaskBundle]],
        val_pairs: list[tuple[TinyMLPTarget, TaskBundle]] | None = None,
    ) -> list[dict[str, Any]]:
        """Run the GRPO RL training loop and return structured per-iteration history."""
        rng = random.Random(self.cfg.seed)
        torch.manual_seed(self.cfg.seed)
        history: list[dict[str, Any]] = []
        best_val = -1e9
        t_start = time.perf_counter()

        for it in range(1, self.cfg.iterations + 1):
            self.policy.train()
            batch_pairs = rng.sample(train_pairs, k=min(self.cfg.tasks_per_iter, len(train_pairs)))
            pg_losses: list[torch.Tensor] = []
            ent_terms: list[torch.Tensor] = []
            all_rewards: list[float] = []
            best_group_rewards: list[float] = []

            for target, task in batch_pairs:
                lps, ents, rews, _ = self._rollout_group(target, task, self.cfg.group_size, it, rng)
                all_rewards.extend(rews)
                best_group_rewards.append(max(rews))
                r_t = torch.tensor(rews, dtype=torch.float32)
                std = r_t.std(unbiased=False)
                if float(std.item()) > 1e-6:
                    adv = (r_t - r_t.mean()) / (std + 1e-6)
                else:
                    adv = r_t - r_t.mean()
                for lp, ent, a in zip(lps, ents, adv):
                    pg_losses.append(-lp * a)
                    ent_terms.append(ent)

            pg_loss = torch.stack(pg_losses).mean()
            ent_mean = torch.stack(ent_terms).mean()
            loss = pg_loss - self.cfg.entropy_coef * ent_mean

            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.params, self.cfg.grad_clip)
            self.optimizer.step()

            rec: dict[str, Any] = {
                "iter": it,
                "mean_reward": round(sum(all_rewards) / max(len(all_rewards), 1), 5),
                "best_group_reward": round(sum(best_group_rewards) / max(len(best_group_rewards), 1), 5),
                "pg_loss": round(float(pg_loss.detach().item()), 5),
                "entropy": round(float(ent_mean.detach().item()), 5),
                "elapsed_s": round(time.perf_counter() - t_start, 2),
            }

            if val_pairs and (it == 1 or it % self.cfg.eval_every == 0 or it == self.cfg.iterations):
                val_reward = self.evaluate_deterministic(val_pairs, split="reward_val")
                rec["val_reward"] = round(val_reward, 5)
                if val_reward > best_val and self.cfg.checkpoint_dir:
                    best_val = val_reward
                    torch.save(
                        {"state_dict": self.policy.state_dict(), "iter": it, "val_reward": val_reward},
                        os.path.join(self.cfg.checkpoint_dir, f"{self.policy.name}_best.pt"),
                    )

            history.append(rec)
            if self.cfg.log_path:
                with open(self.cfg.log_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")

        if self.cfg.checkpoint_dir:
            torch.save(
                {"state_dict": self.policy.state_dict(), "iter": self.cfg.iterations},
                os.path.join(self.cfg.checkpoint_dir, f"{self.policy.name}_final.pt"),
            )
        return history

    def evaluate_deterministic(
        self,
        pairs: list[tuple[TinyMLPTarget, TaskBundle]],
        split: str = "test",
    ) -> float:
        self.policy.eval()
        executor = self.arm_a_exec if self.policy.arm == "arm_a" else self.arm_b_exec
        rewards = []
        for idx, (target, task) in enumerate(pairs):
            interv = self.policy.propose(target, task.view(), seed=idx, deterministic=True)
            ev = self.evaluator.evaluate(target, task, interv, executor, split=split, seed=idx)
            rewards.append(ev.reward)
        return sum(rewards) / max(len(rewards), 1)
