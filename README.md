# Model-Maker

**Can a model learn to make other models better—and then improve itself?**

Model-Maker is a reinforcement learning (RL) research project and benchmark suite that tests whether a learned *maker* policy can improve *target* neural networks on new tasks without backpropagating through the target models, and whether that maker can safely improve itself under strict, isolated evaluation.

---

## What We Are Trying to Achieve

We test three progressive levels of capability:

1. **Level 0 (Synthetic Neural Networks, CPU):** Can an RL maker learn to improve small MLPs on unseen tasks and unseen architectures using only black-box held-out rewards?
2. **Level 1 (Pretrained Small LLMs, GPU):** Does this scale to real language models (`SmolLM2-135M`, `SmolLM2-360M`, `Qwen3-0.6B-Base`) across 24 procedural tasks, both by **generating training recipes (Arm A)** and by **directly synthesizing LoRA weights with zero target gradient steps (Arm B)**?
3. **Level 2 (Isolated Self-Improvement, CPU & GPU):** Can the maker apply its own adaptation mechanism to itself, pass a strict validation + capability-retention gate, and generalize to an independent held-out test suite?

Every experiment enforces strict split isolation (`train`/`dev` visible to the maker; `test` strictly hidden), immutable target clones, and black-box GRPO rewards $R = S(T', \tau) - S(T, \tau)$.

---

## Key Results at a Glance

| Question | Experiment | Headline Finding |
| :--- | :--- | :--- |
| **Does black-box RL work on synthetic networks?** | `L0-H1` (CPU) | **Yes.** RL Arm A (`+0.7008`) beats Prompted (`+0.5793`) and Conventional LoRA (`+0.5674`); zero-shot RL Arm B reaches `+0.5982` without target gradient steps. |
| **Can RL synthesize LoRA weights directly for LLMs?** | `G2`, `G2-Transfer`, `G4` (L4) | **Yes, with multi-architecture training.** Single-model Arm B (`+0.3568` on `135M`) degrades on unseen models, but joint multi-architecture training (`G4`) beats naive 1-step LoRA across all 72 pairs (`+0.3548` vs `+0.2179`) including unseen `SmolLM2-360M`. |
| **How does RL Arm A compare to heuristics & prompted LLMs?** | `G1`, `G5`, `G7` (A100) | Single-model RL (`G1`, `+0.6832`) overfits to `SmolLM2`. Joint multi-architecture training + 4 model-geometry features (`G7`) raises RL Arm A to **`+0.7354`** (no significant difference vs. Heuristic `+0.7329`, trailing Prompted `Qwen3-4B` `+0.7500`). |
| **What happens when data is noisy and scarce?** | `G6` (A100) | Under 25% label corruption, RL Noisy-Aware Arm A reaches **`+0.6888`** on noisy pairs vs. `+0.5859` for Heuristic (91.7% win rate, $p_w = 0.00488$) by selecting `loss_trim_frac = 0.3` *(trimming vs. RL policy ablation ready in `scripts/run_g6_ablation.py`)*. |
| **Can an LLM write neural network weights as text?** | `G5 Part B / E09` (A100) | Emergent with scale: `Qwen3-4B` passes the $\ge 50\%$ gate (`82.1%` valid JSON, `52.2%` beating random init), whereas `Qwen3-1.7B` fails (`0/28` parsed). |
| **Can the maker recursively self-improve?** | `L2-CPU`, `G3` (A100) | **Single-step only so far.** CPU Arm A achieved 1 verified promotion (`+0.0461` independent H3 gain). GPU `G3` started from a saturated `v0` (`+0.9635` meta-val) and recorded 0 promotions across 4 rounds. |

---

## Where to Read More

- **Full Experimental Report:** [`docs/FINDINGS.md`](docs/FINDINGS.md) — methodology, tables, captured figures, and limitations across `L0`, `L2`, and `G1`–`G7`.
- **Refined Deep-Dive Analysis:** [`docs/ANALYSIS.md`](docs/ANALYSIS.md) — task-family heatmaps, 75% ceiling-saturation analysis, and cross-architecture progression.
- **Machine-Readable Registry:** [`results/experiment_registry.json`](results/experiment_registry.json) and [`results/experiment_registry.csv`](results/experiment_registry.csv) — all 13 verified experiment entries with metrics, hardware, and artifact paths.

---

## Quick Start

```bash
# Install package
pip install -e . --no-build-isolation --no-deps

# Run CPU tests & experiments
MM_TINY=1 pytest -q tests/
python scripts/run_level0_h1.py
python scripts/run_level2_rsi.py

# Run GPU experiments (A100 / L4)
HF_HUB_DISABLE_XET=1 python scripts/run_g1_deep_l1.py
HF_HUB_DISABLE_XET=1 python scripts/run_g2_arm_b_llm.py
HF_HUB_DISABLE_XET=1 python scripts/run_g4_multimodel_arm_b.py
HF_HUB_DISABLE_XET=1 python scripts/run_g7_multimodel_arm_a.py

# Rebuild registry & refined analysis
python scripts/build_experiment_registry.py
python scripts/generate_refined_analysis.py
```

---

## Repository Layout

- `mm/` — Core RL framework (`mm/framework/`), in-place LoRA (`mm/lora.py`), 24 procedural tasks (`mm/tasks/suite.py`), prompted makers (`mm/makers/`), and tiny-MLP weightspace benchmark (`mm/weightspace/tiny.py`).
- `scripts/` — Reproducible experiment runners (`run_level0_h1.py`, `run_level2_rsi.py`, `run_g1_*` through `run_g7_*`), registry builder, and refined analysis script.
- `results/` — Raw evaluation logs (`eval_rows.jsonl`), summaries (`summary.json`), checkpoints, figures, and `experiment_registry.{json,csv}`.
- `docs/` — Human-readable reports (`FINDINGS.md`, `ANALYSIS.md`) and figure assets.
