"""Unit and integration tests for the Model-Maker framework (Level 0, Level 1, Level 2)."""
from __future__ import annotations

import json
import os

os.environ["MM_TINY"] = "1"

import pytest
import torch

from mm.framework.arms import (
    ArmAExecutor,
    ArmAPolicy,
    ArmBExecutor,
    ArmBHypernetPolicy,
    ArmBTextWeightAdapter,
    ArmBWeightTokenPolicy,
)
from mm.framework.baselines import (
    ConventionalLoRAImprover,
    PromptedHeuristicArmAImprover,
    RandomArmAImprover,
    RandomArmBImprover,
)
from mm.framework.interfaces import Experience, ExperienceBuffer, IsolatedEvaluator
from mm.framework.level0_env import build_level0_task, build_target_model
from mm.framework.level1_llm import run_level1_demo
from mm.framework.rl import GRPOConfig, GRPOTrainer
from mm.framework.self_improve import (
    ImmutableModelRegistry,
    SelfImproveConfig,
    SelfImprovementEngine,
    VersionRecord,
)


def test_task_view_isolation_and_no_leakage():
    task = build_level0_task("linear_outliers", task_seed=7)
    view = task.view()
    assert not hasattr(view, "test_data")
    assert not hasattr(view, "reward_val_data")
    assert view.train_data.X.shape[0] == 96
    assert task.test_data.X.shape[0] == 192
    assert task.reward_val_data.X.shape[0] == 128


def test_target_immutability_under_arm_a_and_arm_b():
    target = build_target_model("mlp_h16_tanh", seed=3)
    task = build_level0_task("quad_clean", task_seed=5)
    before_pred = target.predict(task.test_data.X).clone()

    # Arm A
    arm_a_interv = ConventionalLoRAImprover().propose(target, task.view(), seed=0)
    t_a, info_a = ArmAExecutor().apply(target, task.view(), arm_a_interv, seed=0)
    assert torch.allclose(before_pred, target.predict(task.test_data.X))
    assert not torch.allclose(before_pred, t_a.predict(task.test_data.X))
    assert info_a["steps_done"] > 0

    # Arm B1 (Hypernet)
    pol_b1 = ArmBHypernetPolicy()
    arm_b_interv = pol_b1.propose(target, task.view(), seed=0, deterministic=True)
    t_b, info_b = ArmBExecutor().apply(target, task.view(), arm_b_interv, seed=0)
    assert torch.allclose(before_pred, target.predict(task.test_data.X))
    assert info_b["n_modules"] >= 1
    assert torch.isfinite(t_b.predict(task.test_data.X)).all()


def test_arm_b_generalizes_to_unseen_target_architectures():
    task = build_level0_task("interaction_poly", task_seed=11)
    unseen_t = build_target_model("mlp_h20_2l_tanh", seed=9)
    for pol in (ArmBHypernetPolicy(), ArmBWeightTokenPolicy()):
        interv = pol.propose(unseen_t, task.view(), seed=1, deterministic=True)
        ev = IsolatedEvaluator().evaluate(unseen_t, task, interv, ArmBExecutor(), split="test", seed=1)
        assert ev.valid
        assert -2.0 <= ev.reward <= 2.0


def test_arm_b3_text_weight_adapter():
    b3 = ArmBTextWeightAdapter(sgd_steps=100, n_seeds=2)
    W1 = [[0.0]] * 8
    W1[0] = [0.5]
    txt = json.dumps({"W1": W1, "b1": [0.0] * 8, "W2": [1.0] + [0.0] * 7, "b2": 1.0})
    row = b3.evaluate_text_weights("linear", txt)
    assert row["parse"] == "ok" and row["r2"] > 0.5 and row["reward_r2"] > 0.0


def test_baselines_and_experience_buffer(tmp_path):
    target = build_target_model("mlp_h24_relu", seed=1)
    task = build_level0_task("cls_linear", task_seed=2)
    ev = IsolatedEvaluator()
    for imp, exc in [
        (RandomArmAImprover(), ArmAExecutor()),
        (PromptedHeuristicArmAImprover(), ArmAExecutor()),
        (ConventionalLoRAImprover(), ArmAExecutor()),
        (RandomArmBImprover(), ArmBExecutor()),
    ]:
        res = ev.evaluate(target, task, imp.propose(target, task.view(), seed=0), exc, split="test", seed=0)
        assert res.valid and 0.0 <= res.new_score <= 1.0

    log_path = str(tmp_path / "exp.jsonl")
    buf = ExperienceBuffer(log_path=log_path)
    buf.add(Experience(1, task.task_id, task.family, target.model_id, "arm_a", 0.5, 0.8, 0.3, {"lr": 0.01}))
    assert len(buf) == 1 and buf.mean_reward() == pytest.approx(0.3)
    assert os.path.exists(log_path)


def test_grpo_rl_updates_parameters_all_policies(tmp_path):
    pairs = [
        (build_target_model("mlp_h16_tanh", seed=0), build_level0_task("linear_clean", task_seed=1)),
        (build_target_model("mlp_h24_relu", seed=1), build_level0_task("linear_outliers", task_seed=2)),
    ]
    for pol_cls in (ArmAPolicy, ArmBHypernetPolicy, ArmBWeightTokenPolicy):
        pol = pol_cls()
        before = [p.detach().clone() for p in pol.parameters()]
        trainer = GRPOTrainer(
            pol,
            GRPOConfig(
                iterations=2, tasks_per_iter=2, group_size=3, eval_every=2,
                checkpoint_dir=str(tmp_path), log_path=str(tmp_path / f"{pol.name}.jsonl"),
            ),
        )
        hist = trainer.train(pairs, val_pairs=pairs)
        assert len(hist) == 2 and "val_reward" in hist[-1]
        changed = any(not torch.allclose(a, b) for a, b in zip(before, pol.parameters()))
        assert changed, f"{pol.name} parameters did not update during GRPO"


def test_level2_immutable_registry_and_self_improvement(tmp_path):
    reg = ImmutableModelRegistry(str(tmp_path / "reg"))
    m0 = ArmBHypernetPolicy(name="v0_test")
    rec0 = VersionRecord("v0", None, 0, "", "", True, 0.1, 0.1, 0.1, 0.0, 0.0, 0.0)
    saved = reg.register(m0, rec0)
    assert os.path.exists(saved.checkpoint_path) and len(saved.sha256) == 16
    with pytest.raises(FileExistsError):
        reg.register(m0, rec0)  # Must refuse overwriting v0!

    # Run 1-round isolated self-improvement engine
    pairs_tr = [(build_target_model("mlp_h16_tanh", seed=0), build_level0_task("linear_clean", task_seed=1))]
    pairs_val = [(build_target_model("mlp_h16_tanh", seed=1), build_level0_task("quad_clean", task_seed=2))]
    pairs_cap = [(build_target_model("mlp_h24_relu", seed=2), build_level0_task("cls_linear", task_seed=3))]
    pairs_te = [(build_target_model("mlp_h32_gelu", seed=3), build_level0_task("interaction_poly", task_seed=4))]

    engine = SelfImprovementEngine(
        str(tmp_path / "rsi"),
        SelfImproveConfig(rounds=1, candidates_per_round=2, self_train_iters=2, tasks_per_iter=1, group_size=2),
    )
    orig_state = {k: v.clone() for k, v in m0.state_dict().items()}
    res = engine.run(m0, pairs_tr, pairs_val, pairs_cap, pairs_te)
    # Original maker in memory must be untouched
    for k, v in m0.state_dict().items():
        assert torch.allclose(orig_state[k], v)
    assert res["v0_immutable_verified"]
    assert len(res["rounds"]) == 1


def test_level1_tiny_lm_integration(tmp_path):
    rep = run_level1_demo(
        task_ids=["alg/reverse_word", "cls/parity"],
        iterations=2,
        group_size=2,
        n_train=24,
        dev_n=6,
        test_n=8,
        seed=0,
        out_dir=str(tmp_path / "l1"),
    )
    assert rep["tiny_mode"] is True
    assert len(rep["history"]) == 2
    assert len(rep["test_results"]) == 2
    assert rep["arm_b_interface_check"]["n_active_modules"] > 0
