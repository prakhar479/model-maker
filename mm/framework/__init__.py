"""Model-Maker core framework: RL-trained model improvement and isolated self-improvement.

Public architecture:
- interfaces: TargetModel, TaskView (no test leakage), Intervention, ExperienceBuffer, Improver
- level0_env: CPU-first synthetic tasks and LoRA-wrapped small neural networks
- arms: Arm A (training/curriculum generation) & Arm B (RL LoRA hypernet, weight-token decoder, text weights)
- baselines: Random, Prompted/Heuristic, Conventional LoRA, Warm-start LoRA
- rl: GRPO / REINFORCE policy-gradient trainer on black-box reward R = S(T', tau) - S(T, tau)
- self_improve: Level 2 isolated self-improvement, immutable registry, independent meta-evaluation
- level1_llm: Level 1 extension to Transformer LMs via mm.lora and mm.tasks.suite
"""
from .interfaces import (
    EvalResult,
    Experience,
    ExperienceBuffer,
    Improver,
    Intervention,
    IsolatedEvaluator,
    TargetModel,
    TargetSpec,
    TaskBundle,
    TaskView,
)

__all__ = [
    "EvalResult",
    "Experience",
    "ExperienceBuffer",
    "Improver",
    "Intervention",
    "IsolatedEvaluator",
    "TargetModel",
    "TargetSpec",
    "TaskBundle",
    "TaskView",
]
