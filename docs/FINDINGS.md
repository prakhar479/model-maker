---
qualia: writeup
---

# Model-Maker Experimental Findings (Levels 0, 1, and 2)

This report records the experimental results of **Model-Maker**, a reinforcement learning (RL) framework that trains a policy (the *maker*) to improve other neural networks (the *targets*) on downstream tasks and then tests whether the maker can improve itself under isolated evaluation. All experiments measure target improvement as the scalar reward

$$
R(T, T', \tau) = S(T', \tau) - S(T, \tau)
$$

where $T$ is the unmodified target model, $T'$ is an isolated clone of $T$ after applying the maker's intervention, and $S(\cdot, \tau)$ is a held-out task score (bounded $R^2 \in [-1, 1]$ for synthetic regression, accuracy in $[0, 1]$ for synthetic classification, and exact-match accuracy in $[0, 1]$ for language model tasks).

Across both CPU-based synthetic neural networks (Level 0) and pretrained small language models on an NVIDIA A100-SXM4-80GB GPU (Level 1), black-box Group-Relative Policy Optimization (GRPO) trained makers that generalized to unseen task families and unseen target architectures [[claim:C-f02623915f99]] [[claim:C-6cb91dad0ef3]] [[claim:C-3b6fdfc17500]]. In isolated self-improvement (Level 2), a strict promotion gate with immutable versioning produced a single generalizing promotion (`v0` to `v1_promoted`) for the training-recipe maker on both synthetic networks and pretrained language models while rejecting subsequent regressing rounds [[claim:C-e4a4f69c13db]] [[claim:C-9410afa7cbfd]]. Multi-round compounding recursive self-improvement (RSI) was not observed in either Level 2 suite [[claim:C-e4a4f69c13db]] [[claim:C-9410afa7cbfd]].

---

## 1. Experimental Design and Leakage Controls

Every experiment enforces three structural invariants implemented in `mm/framework/interfaces.py` and `mm/framework/self_improve.py`:

1. **Strict split isolation.** Each task is partitioned into disjoint splits: `train` and `dev` are exposed to the maker through an immutable `TaskView`, whereas `reward_val` (used only for RL reward during training) and `test` (used only for final reporting) are never passed to the maker.
2. **Target immutability.** Every intervention operates on a deep copy of the target model (`TargetModel.clone()`), leaving the base target $T$ unmodified.
3. **Black-box RL training.** All RL makers are trained via GRPO using only the scalar reward $R$ returned by the isolated evaluator. No gradients are backpropagated through any target model's loss into the maker.

We evaluate two modular intervention strategies:

- **Arm A (Training generation):** The maker inspects `TaskView` summary statistics and target metadata, then outputs a LoRA fine-tuning recipe (learning rate, step budget, LoRA rank, weight decay, loss robustness, data selection or curriculum, and gradient clipping). An executor applies conventional gradient-based LoRA training to $T$ using only `TaskView.train`.
- **Arm B (Direct weight generation):** The maker outputs LoRA adapter matrices $(A, B, \text{scale})$ directly without running target gradient steps. We test three variants: a continuous Gaussian hypernetwork (**Arm B1**), an autoregressive discrete GRU weight-token decoder over a 17-value quantized codebook (**Arm B2**), and a JSON text-based MLP weight-writing bridge (**Arm B3**, reusing `mm/weightspace/tiny.py`).

All machine-readable experiment records are indexed in `results/experiment_registry.json` and `results/experiment_registry.csv`.

---

## 2. Level 0 (CPU): Synthetic Neural Networks and Hypothesis H1

### Setup

Level 0 evaluates small `LoRALinear`-wrapped MLPs (`batches/level0_h1.yaml`, 3 independent RL training seeds) across 36 training pairs (`mlp_h16_tanh`, `mlp_h24_relu` on 6 seen task families covering clean linear, outlier-corrupted linear, quadratic, small-sample trigonometric, ill-conditioned, and linear classification regimes) and 72 strictly held-out test pairs spanning 4 generalization regimes: seen/unseen task families (`interaction_poly`, `shifted_sine`, `cls_radial`) crossed with seen/unseen target architectures (`mlp_h32_gelu`, 2-layer `mlp_h20_2l_tanh`).

### Results

| Method | Overall Held-Out $R$ (mean ± SD) | Unseen Generalization $R$ | Mean Final Score |
| :--- | :---: | :---: | :---: |
| Random Arm B | -0.0043 ± 0.0142 | -0.0092 ± 0.0115 | 0.0141 |
| Random Arm A | +0.5531 ± 0.0108 | +0.4941 ± 0.0231 | 0.5714 |
| Conventional LoRA (60 steps) | +0.5674 ± 0.0030 | +0.5419 ± 0.0012 | 0.5858 |
| Prompted Baseline (Arm A) | +0.5793 ± 0.0097 | +0.5691 ± 0.0044 | 0.5977 |
| RL Hypernet (Arm B1, 0 steps) | +0.5934 ± 0.0048 | +0.5546 ± 0.0169 | 0.6118 |
| RL Weight-Token (Arm B2, 0 steps) | +0.5982 ± 0.0038 | +0.5624 ± 0.0065 | 0.6166 |
| RL Hypernet + 15 LoRA steps | +0.6310 ± 0.0086 | +0.5963 ± 0.0207 | 0.6494 |
| RL Model-Maker (Arm A) | +0.7008 ± 0.0131 | +0.6793 ± 0.0103 | 0.7192 |

Table: Level 0 held-out target improvement reward across 72 target-task pairs and 3 RL seeds. [live] [[claim:C-5f51e42fb602]]

- **Arm A supports H1:** The RL-trained Arm A maker achieved the highest overall held-out reward (+0.7008 ± 0.0131) and unseen-regime reward (+0.6793 ± 0.0103), outperforming the non-RL prompted heuristic baseline by +0.1215 (84.72% win rate, paired $t$-test $p = 0.00081$, Wilcoxon $p < 10^{-5}$), conventional 60-step LoRA by +0.1334 (86.11% win rate, $p < 10^{-5}$), and random Arm A recipes by +0.1478 (87.50% win rate, $p < 10^{-5}$) [[claim:C-f02623915f99]] [[claim:C-1fa9959cc2f6]].
- **Arm B supports H1 (zero-shot weight generation and warm-start synergy):** Without running any gradient steps on the target model, both the discrete Weight-Token Decoder (Arm B2, +0.5982 ± 0.0038) and the continuous LoRA Hypernetwork (Arm B1, +0.5934 ± 0.0048) beat random LoRA weights (-0.0043, 93.06% win rate, Wilcoxon $p < 10^{-5}$) and 60-step conventional LoRA (+0.5674) [[claim:C-6cb91dad0ef3]] [[claim:C-1fa9959cc2f6]]. Adding 15 conventional LoRA steps from the Arm B1 initialization reached +0.6310 ± 0.0086, beating 60-step cold-start conventional LoRA by +0.0636 (73.61% win rate, Wilcoxon $p = 0.00018$) in one-fourth the target gradient steps [[claim:C-6cb91dad0ef3]].

[[figure:C-dcf776748d84]]

Figure: Held-out target improvement reward $R = S(T', \tau) - S(T, \tau)$ across 8 improvers and 4 generalization regimes in Level 0 (mean ± SD across 3 RL seeds).

[[figure:C-d07da634aa2e]]

Figure: Validation reward learning curves during GRPO training across 3 seeds for RL Arm A (60 iterations), RL Arm B1 Hypernetwork (140 iterations), and RL Arm B2 Weight-Token Decoder (140 iterations).

---

## 3. Level 1 (A100 GPU): Pretrained Small LLMs and Hypothesis H1

### Setup

Level 1 (`batches/level1_gpu_h1.yaml`, executed on an NVIDIA A100-SXM4-80GB GPU in 3,257 s) trains `Level1ArmAPolicy` via GRPO for 24 iterations on `HuggingFaceTB/SmolLM2-135M` across 8 seen procedural tasks from `mm/tasks/suite.py` (`alg/reverse_word`, `alg/sort_digits`, `fmt/date_iso_to_dmy`, `fmt/snake_to_camel`, `cls/sentiment`, `cls/parity`, `ext/email`, `ext/order_id`), using only `Task.dev` exact-match gain for RL reward. Final evaluation measures held-out `Task.test` exact-match gain across all 12 tasks — adding 4 unseen tasks from 2 unseen families (`math/add`, `math/mod`, `tool/timer`, `tool/weather`) — on both `SmolLM2-135M` (seen) and `HuggingFaceTB/SmolLM2-360M` (unseen, 2.7× larger; 24 held-out model-task pairs total).

### Results

| Method | Overall Held-Out $R$ | Mean Held-Out Accuracy | Unseen Generalization $R$ |
| :--- | :---: | :---: | :---: |
| Random Arm B (0 steps) | -0.0006 | 0.1016 | +0.0010 |
| Random Arm A | +0.5430 | 0.6452 | +0.5771 |
| Conventional LoRA | +0.7005 | 0.8027 | +0.6777 |
| Prompted Heuristic (Arm A) | +0.7350 | 0.8372 | +0.6992 |
| RL Model-Maker (Arm A) | +0.7422 | 0.8444 | +0.6953 |

Table: Level 1 GPU held-out exact-match accuracy gain across 24 `(model, task)` pairs (`SmolLM2-135M` and `SmolLM2-360M`). [live] [[claim:C-106f65440391]]

- **Significant gains over conventional LoRA and random baselines:** RL Level 1 Arm A achieved the highest overall held-out exact-match gain (+0.7422, 84.44% mean accuracy from 10.22% base accuracy), outperforming conventional LoRA by +0.0417 (37.5% win, 58.3% tie, Wilcoxon $p = 0.01437$), random Arm A by +0.1992 (54.2% win, $p = 0.00696$), and random Arm B by +0.7428 (100.0% win, $p = 0.00002$) [[claim:C-3b6fdfc17500]] [[claim:C-3a600beaa57e]].
- **Ceiling saturation against the prompted heuristic:** Overall RL Arm A edged ahead of the domain-tuned prompted heuristic by +0.0072, but the difference was not statistically significant (16.7% win, 58.3% tie, Wilcoxon $p = 0.57506$), and unseen-regime performance was essentially tied (+0.6953 vs +0.6992) [[claim:C-3b6fdfc17500]] [[claim:C-3a600beaa57e]]. Because many procedural tasks reach 1.00 exact-match accuracy under both policies (58.3% exact ties), separating RL from a well-tuned heuristic at Level 1 requires harder, non-saturating evaluation suites.

[[figure:C-d64e7ab0d16f]]

Figure: Level 1 GPU held-out exact-match gain across 4 generalization regimes (seen/unseen task families crossed with seen `SmolLM2-135M` and unseen `SmolLM2-360M`).

[[figure:C-acd281d8a2c8]]

Figure: GRPO training curve on `SmolLM2-135M` (8 seen tasks, dev exact-match reward): the 4-iteration moving average rose from +0.012 to ~0.82 over 24 iterations [[claim:C-acd281d8a2c8]].

---

## 4. Level 2: Isolated Self-Improvement (Hypotheses H2 and H3)

### Mechanism and Promotion Gate

In Level 2 (`mm/framework/self_improve.py`), the current champion maker $M_t$ is cloned to isolate every candidate self-intervention; the original checkpoint `v0` is stored in `ImmutableModelRegistry` with a SHA-256 digest and cannot be overwritten. Each candidate freezes $M_t$'s base weights and applies GRPO LoRA self-adaptation to $M_t$'s own `LoRABackboneMLP` layers using a disjoint `self_train` task pool. Promotion requires both:

1. **Meta-validation gain (H2):** $\text{ImproverScore}_{\text{val}}(M') - \text{ImproverScore}_{\text{val}}(M_t) \ge \delta_{\min}$.
2. **General-capability retention:** Score on a seen-task retention suite must not drop by more than $\epsilon_{\text{cap}}$ relative to `v0`.

An **independent held-out meta-test suite** (unseen task families on unseen target architectures, never used for training or promotion selection) audits **H3**.

### Level 2 CPU Results (Synthetic MLPs, 3 Rounds)

| Arm | Version | Promoted | Meta-Val (H2) | General Cap | Independent H3 Test | Gain vs `v0` (H3) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Arm A | `v0` | Yes (base) | 1.0671 | 0.8802 | 0.8491 | 0.0000 |
| Arm A | `v1_promoted` | Yes | 1.1157 | 0.8794 | 0.8952 | +0.0461 |
| Arm A | `v2_rejected` | No | 1.1148 | 0.9061 | 0.8688 | +0.0197 |
| Arm A | `v3_rejected` | No | 1.0934 | 0.8848 | 0.9023 | +0.0532 |
| Arm B1 | `v0` | Yes (base) | 0.9236 | 0.7175 | 0.6994 | 0.0000 |
| Arm B1 | `v1_rejected` | No | 0.9217 | 0.7318 | 0.6872 | -0.0123 |

Table: Level 2 CPU isolated self-improvement audit across 18 independent unseen-family × unseen-architecture pairs. [live] [[claim:C-1f318173038c]]

For Arm A, Round 1 promoted `v1_promoted` with +0.0486 meta-val gain (H2), +0.0461 independent held-out H3 gain, and -0.0008 capability delta, while Rounds 2 and 3 failed the validation gate and were rejected [[claim:C-e4a4f69c13db]]. For Arm B1, `v0` was already saturated and all 3 rounds were rejected, preserving `v0` [[claim:C-e4a4f69c13db]].

[[figure:C-8885c8345381]]

Figure: Level 2 CPU isolated self-improvement trajectories over 3 rounds for Arm A (left) and Arm B1 Hypernetwork (right).

### Level 2 GPU Results (`SmolLM2-135M` → Unseen `SmolLM2-360M`, 2 Rounds)

Starting from the Level 1 GPU champion `v0`, we ran 2 isolated self-improvement rounds on the A100-80GB, auditing H3 on the 4 unseen `math`/`tool` tasks on unseen `SmolLM2-360M` [[claim:C-88b787694508]]:

| Version | Promoted | Meta-Val (`135M` dev) | General Cap (`135M` seen test) | Independent H3 (`360M` unseen test) | Gain vs `v0` (H3) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `v0` | Yes (base) | 0.8047 | 0.7500 | 0.5508 | 0.0000 |
| `v1_promoted` | Yes | 0.8359 | 0.7383 | 0.5703 | +0.0195 |
| `v2_rejected` | No | 0.8047 | 0.7461 | 0.5508 | 0.0000 |

Table: Level 2 GPU isolated self-improvement audit on pretrained `SmolLM2` models. [live] [[claim:C-88b787694508]]

Round 1 promoted `v1_promoted` (+0.03125 meta-val gain, +0.01953 independent H3 gain on unseen `SmolLM2-360M` tasks, -0.01172 capability delta within the -0.030 tolerance), and Round 2 cleanly rejected a regressing candidate whose independent H3 score also fell back to 0.5508 [[claim:C-9410afa7cbfd]].

[[figure:C-1b1562bcc903]]

Figure: Level 2 GPU isolated self-improvement trajectory over 2 rounds on the `SmolLM2` Arm A Model-Maker.

---

## 5. Limitations and Open Questions

- **Single-step self-improvement only; no compounding RSI:** Both Level 2 CPU (Arm A) and Level 2 GPU (`SmolLM2` Arm A) achieved one validated promotion (`v0` → `v1_promoted`) followed by saturation and rejection in later rounds [[claim:C-e4a4f69c13db]] [[claim:C-9410afa7cbfd]]. Because the maker's action space and context features remain fixed across rounds, self-adaptation acts primarily as gated policy refinement rather than open-ended capability compounding.
- **Exact-match ceiling at Level 1:** On 58.3% of Level 1 `(model, task)` pairs, RL Arm A and the prompted heuristic tied at ceiling accuracy [[claim:C-3a600beaa57e]]. Harder reasoning or multi-step benchmarks with lower ceiling saturation are needed to measure larger RL-vs-heuristic margins on LLMs.
- **Direct weight generation at LLM scale:** Level 1 Arm B verified direct in-place LoRA weight injection on `LoadedTarget`, but learned zero-shot weight generation (Arm B1/B2) was evaluated only at Level 0. Scaling RL hypernetworks or weight-token decoders to hundreds of millions of Transformer parameters remains open.

---

## 6. Reproduction Commands

```bash
pip install -e . --no-build-isolation --no-deps
MM_TINY=1 pytest -q tests/                                       # 17/17 unit & integration tests
python scripts/run_level0_h1.py                                  # Level 0 H1 (CPU, 3 seeds)
python scripts/run_level2_rsi.py                                 # Level 2 RSI (CPU, H2 & H3)
HF_HUB_DISABLE_XET=1 python scripts/run_level1_gpu.py            # Level 1 H1 (GPU, SmolLM2-135M & 360M)
HF_HUB_DISABLE_XET=1 python scripts/run_level2_gpu_rsi.py        # Level 2 RSI (GPU, SmolLM2)
python scripts/build_experiment_registry.py                      # Rebuild results/experiment_registry.{json,csv}
```
