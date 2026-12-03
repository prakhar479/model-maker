---
qualia: writeup
---

# Model-Maker Experimental Findings (Levels 0, 1, and 2; Campaign G1–G6)

This report presents the complete experimental evaluation of **Model-Maker**, a reinforcement learning (RL) framework that trains a policy (the *maker*) to improve other neural networks (the *targets*) on downstream tasks and then audits whether the maker can improve itself under isolated evaluation. All experiments measure target improvement as the held-out scalar reward

$$
R(T, T', \tau) = S(T', \tau) - S(T, \tau)
$$

where $T$ is the unmodified target model, $T'$ is an isolated clone of $T$ after applying the maker's intervention, and $S(\cdot, \tau)$ is the held-out task score (bounded $R^2 \in [-1, 1]$ for synthetic regression, accuracy in $[0, 1]$ for synthetic classification, and exact-match accuracy in $[0, 1]$ for language model tasks).

Across 9 completed experiments spanning CPU synthetic networks (`Level 0 H1`, `Level 2 CPU RSI`) and GPU pretrained small language models (`G1`–`G6` on `SmolLM2-135M`, `SmolLM2-360M`, and `Qwen3-0.6B-Base`), four empirical conclusions emerge [[claim:C-6bfc408acc61]] [[claim:C-9e18ca8edb44]] [[claim:C-7e4e21798f0d]] [[claim:C-8ea90b84f45e]]:

1. **Black-box RL learns effective training recipes (Arm A) and direct LoRA weights (Arm B)** without backpropagating through any target model, outperforming baselines on synthetic networks (`+0.7008` Arm A, `+0.5982` zero-shot Arm B) [[claim:C-6bfc408acc61]] and on `SmolLM2-135M` (`+0.3568` zero-shot Arm B, `+0.7044` warm-start 20-step) [[claim:C-28685cd3c2a1]] [[claim:C-7db880595aa1]].
2. **Single-architecture meta-training overfits to model-family dynamics, and multi-architecture conditioning fixes it:** both Arm A (`G1`) and Arm B (`G2-Transfer`) degrade when transferred zero-shot from `SmolLM2-135M` to unseen `Qwen3-0.6B-Base`, whereas joint multi-architecture training with model-geometry features (`G4`) learns architecture-specific LoRA scales and restores significant zero-shot gains across all 72 pairs including completely unseen `SmolLM2-360M` [[claim:C-9e18ca8edb44]] [[claim:C-26a9d2db43a3]].
3. **RL beats heuristics decisively when ceiling saturation is broken, while scaled prompting leads on clean multi-family recipes:** under 25% label corruption and scarce data (`G6`), RL Noisy-Aware Arm A beats the domain heuristic on 91.7% of noisy pairs (`+0.6888` vs `+0.5859`, Wilcoxon $p = 0.00488$) by learning `loss_trim_frac = 0.3` [[claim:C-7e4e21798f0d]]. Conversely, on clean 72-pair recipes (`G5 Part A`), scaling the prompted maker to `Qwen3-4B` reaches `+0.7500` and outperforms single-architecture RL (`+0.6832`, $p_w = 0.00014$) [[claim:C-8ea90b84f45e]].
4. **Isolated Level 2 self-improvement requires an unsaturated meta-validation signal:** CPU Arm A achieved a verified single-step promotion (`v0` $\to$ `v1`, `+0.0461` independent H3 gain) [[claim:C-700bfab9cd12]], whereas 4-round curriculum GPU RSI (`G3`) started from a saturated `v0` (`+0.9635` meta-val) and recorded 0 promotions across all 4 rounds [[claim:C-f3036b96ba8d]].

All machine-readable experiment records are indexed in `results/experiment_registry.json` and `results/experiment_registry.csv`.

---

## 1. Experimental Design and Leakage Controls

Every experiment enforces three structural invariants implemented in `mm/framework/interfaces.py` and `mm/framework/self_improve.py`:

- **Strict split isolation:** Each task is partitioned into disjoint splits. `train` and `dev` are exposed to the maker through an immutable `TaskView`, whereas `reward_val` (used only for RL reward) and `test` (used only for final reporting) are never passed to the maker.
- **Target immutability:** Every intervention operates on a deep copy of the target model (`TargetModel.clone()`), leaving the base target $T$ unmodified.
- **Black-box RL training:** All RL makers are trained via Group-Relative Policy Optimization (GRPO) using only scalar rewards from the isolated evaluator, with no gradients backpropagated through target losses.

---

## 2. Level 0 (CPU): Synthetic Neural Networks and Hypothesis H1

Level 0 (`batches/level0_h1.yaml`, 3 RL seeds) evaluates 72 strictly held-out `(architecture, task)` pairs crossing 2 seen and 2 unseen MLP architectures with 6 seen and 3 unseen procedural task families.

| Method | Overall Held-Out $R$ | Unseen Generalization $R$ | Mean Final Score |
| :--- | :---: | :---: | :---: |
| Random Arm B | -0.0043 | -0.0092 | 0.0141 |
| Random Arm A | +0.5531 | +0.4941 | 0.5714 |
| Conventional LoRA (60 steps) | +0.5674 | +0.5419 | 0.5858 |
| Prompted Baseline (Arm A) | +0.5793 | +0.5691 | 0.5977 |
| RL Hypernet (Arm B1, 0 steps) | +0.5934 | +0.5546 | 0.6118 |
| RL Weight-Token (Arm B2, 0 steps) | +0.5982 | +0.5624 | 0.6166 |
| RL Hypernet + 15 LoRA steps | +0.6310 | +0.5963 | 0.6494 |
| RL Model-Maker (Arm A) | +0.7008 | +0.6793 | 0.7192 |

Table: Level 0 held-out target improvement reward across 72 target-task pairs and 3 RL seeds. [live] [[claim:C-48bfc7cec0b9]]

RL Model-Maker (Arm A) achieved the highest overall held-out reward (`+0.7008`, `+0.6793` unseen), significantly outperforming the prompted baseline (`+0.1215`, $p_t = 0.00081$), conventional 60-step LoRA (`+0.1334`, $p_t = 0.00001$), and random Arm A (`+0.1478`, $p_t < 10^{-5}$) [[claim:C-6bfc408acc61]]. Zero-shot RL Arm B methods (`+0.5982` Weight-Token, `+0.5934` Hypernet) beat random Arm B by ~`+0.60` ($p_t < 10^{-5}$), and warm-starting 15 LoRA steps from RL Hypernet (`+0.6310`) beat 60-step conventional LoRA (`+0.0636`, $p_w = 0.00018$) [[claim:C-6bfc408acc61]].

[[figure:C-36698fa258aa]]

Figure: Level 0 held-out target improvement reward $R$ across 8 improvers and 4 generalization regimes (mean $\pm$ SD across 3 RL seeds).

[[figure:C-dda8c74568e2]]

Figure: Level 0 GRPO validation reward learning curves across 3 seeds for RL Arm A, RL Arm B1 Hypernetwork, and RL Arm B2 Weight-Token Decoder.

---

## 3. Level 1 (GPU): Deep Multi-Family Arm A (G1), Prompted Scaling & E09 (G5), and Noisy Stress Test (G6)

### 3.1 Experiment G1 & G5 Part A: 72-Pair Cross-Architecture Recipe Generation

Experiment G1 (`batches/level1_g1_deep.yaml`, A100-80GB) evaluates 72 strictly held-out `(target_model, task)` pairs crossing 24 procedural tasks (12 seen, 12 unseen) with 3 target models: `SmolLM2-135M` (seen), `SmolLM2-360M` (unseen size), and `Qwen3-0.6B-Base` (unseen family). Experiment G5 Part A adds `Qwen3-4B` as a scaled prompted recipe maker on the exact same 72 pairs.

| Method | Overall Held-Out $R$ | Unseen $R$ | Notes |
| :--- | :---: | :---: | :--- |
| Prompted Qwen3-1.7B | +0.6129 | +0.5852 | Weaker cross-family recipes on Qwen3-0.6B |
| Random Arm A | +0.6244 | +0.6029 | Uniform random recipe from G1 space |
| RL Model-Maker (G1, trained on 135M) | +0.6832 | — | Leads `135M` seen (+0.8516) & `360M` seen (+0.7591); weak on unseen `Qwen3-0.6B` (+0.4857) |
| Conventional LoRA (100 steps) | +0.7192 | +0.7076 | Strong fixed default across all 3 models |
| Heuristic Arm A | +0.7329 | — | Hand-crafted domain heuristic |
| Prompted Qwen3-4B (G5 Part A) | +0.7500 | +0.7183 | 100% parse rate; leads overall and transfers cleanly to `Qwen3-0.6B` (+0.7005 unseen) |

Table: Experiment G1 and G5 Part A held-out exact-match accuracy gain across 72 `(model, task)` pairs. [live] [[claim:C-62f3410d9b56]] [[claim:C-c812781fce56]]

Single-architecture RL Arm A (`G1`) led on `SmolLM2-135M` seen (`+0.8516`) and `SmolLM2-360M` seen (`+0.7591`) and beat Prompted `Qwen3-1.7B` (`+0.6832` vs `+0.6129`, $p_t = 0.02986$) and Random Arm A on the 20 hard pairs (`+0.3766` vs `+0.2164`, $p_w = 0.01957$), but trailed Heuristic Arm A (`+0.7329`, $p_t = 0.03157$) and Conventional LoRA (`+0.7192`) overall because recipes tuned on `SmolLM2-135M` transferred poorly zero-shot to unseen `Qwen3-0.6B-Base` (`+0.4857` unseen vs `+0.7201` for Conventional LoRA) [[claim:C-989751ebb593]]. Scaling the prompted maker to `Qwen3-4B` (`G5 Part A`) reached `+0.7500` overall (`89.17%` post-LoRA accuracy, `100%` parse rate), significantly outperforming G1 RL Arm A (`+0.0668`, $p_w = 0.00014$), Prompted `Qwen3-1.7B` (`+0.1372`, $p_t = 0.00020$), Conventional LoRA (`+0.0308`, $p_t = 0.03763$), and Heuristic Arm A (`+0.0171`, $p_t = 0.03767$) [[claim:C-8ea90b84f45e]].

[[figure:C-22689120cd2d]]

Figure: Experiment G1 held-out exact-match gain across 72 pairs (24 tasks $\times$ 3 LLMs).

[[figure:C-8ba0e27622ee]]

Figure: Experiment G5 Part A `Qwen3-4B` prompted maker compared against G1 baselines across 72 pairs.

### 3.2 Experiment G6: Breaking Ceiling Saturation Under Label Corruption and Scarce Data

Experiment G6 (`scripts/run_g6_noisy_hard_l1.py`, 24 pairs across `SmolLM2-135M` and `SmolLM2-360M`) corrupts 25% of training outputs on half the tasks with small `n_train = 96` while keeping dev and test splits 100% clean, augmenting Arm A with train-only corruption diagnostics and per-example high-loss trimming (`loss_trim_frac` $\in \{0.0, 0.2, 0.3\}$).

Under this non-saturating regime (ceiling ties drop to 16.7–37.5%), RL Noisy-Aware Arm A achieved the highest overall gain (`+0.6562`) and noisy-task gain (`+0.6888`), significantly outperforming Heuristic Arm A on the 12 noisy pairs (`+0.6888` vs `+0.5859`, diff = `+0.1029`, **91.7% win rate**, $p_t = 0.00163$, $p_w = 0.00488$) by learning `loss_trim_frac = 0.3` [[claim:C-7e4e21798f0d]].

[[figure:C-3a15dd4bac6d]]

Figure: Experiment G6 noisy/hard Level 1 stress test across 24 held-out pairs (`SmolLM2-135M` and `SmolLM2-360M`).

---

## 4. Level 1 (GPU): Direct LoRA Weight Synthesis (Arm B: G2, G2-Transfer, G4) and Text Weight Writing (E09: G5 Part B)

### 4.1 G2 (Single-Model), G2-Transfer (Cross-Model Collapse), and G4 (Multi-Architecture Fix)

- **G2 (`SmolLM2-135M`, 24 tasks):** Black-box GRPO training of `Level1ArmBHypernet` synthesized zero-shot LoRA weights (`+0.3568`) that significantly beat Random Arm B (`+0.3561` diff, $p_w = 0.00053$) and Naive 1-step LoRA (`+0.2311` diff, $p_w = 0.00982$) [[claim:C-28685cd3c2a1]]. Warm-starting 20 LoRA steps from RL Arm B weights (`+0.7044`) outperformed 20-step cold-start LoRA (`+0.6738`, diff = `+0.0306`, $p_w = 0.02898$) [[claim:C-7db880595aa1]].
- **G2-Transfer (48 unseen-model pairs on `SmolLM2-360M` and `Qwen3-0.6B-Base`):** Transferring the `135M`-trained hypernet zero-shot still beat Random Arm B (`+0.2266` vs `-0.0007`, $p_w = 0.00162$), but failed to beat Naive 1-step LoRA (`+0.2614`, $p_t = 0.55247$) and gave no significant warm-start gain over cold 20-step LoRA (`+0.6546` vs `+0.6507`) [[claim:C-a845c88029a0]].
- **G4 (Multi-Architecture RL Arm B, 72 pairs):** Jointly training `Level1ArmBHypernet` on `SmolLM2-135M` and `Qwen3-0.6B-Base` with 4 model-geometry features solved cross-model collapse, beating Naive 1-step LoRA across all 72 pairs (`+0.3548` vs `+0.2179`, diff = `+0.1369`, $p_w = 0.000143$) and on **completely unseen `SmolLM2-360M`** (`+0.2786` vs `+0.1094`, diff = `+0.1693`, $p_w = 0.018645$) by learning architecture-specific `B` scales (`0.1418` for `135M`, `0.0357` for `Qwen3-0.6B`, `0.1358` for `360M`) [[claim:C-26a9d2db43a3]].

[[figure:C-a00592afadf7]]

Figure: Experiment G2 zero-shot and warm-start RL Arm B LoRA weight synthesis on `SmolLM2-135M` (24 tasks).

[[figure:C-7160ead13c2c]]

Figure: Experiment G2-Transfer zero-shot cross-model transfer of the `SmolLM2-135M` hypernet to `SmolLM2-360M` and `Qwen3-0.6B-Base` (48 pairs).

[[figure:C-09d65c86c425]]

Figure: Experiment G4 multi-architecture RL Arm B LoRA weight synthesis across all 72 pairs including completely unseen `SmolLM2-360M`.

### 4.2 Experiment G5 Part B: E09 Text-Based Tiny-MLP Weight Writing (Arm B3)

On the E09 benchmark (7 functions in `mm/weightspace/tiny.py`, 4 samples/function), `Qwen3-4B` passed the $\ge 50\%$ E09 gate with `82.1%` valid JSON parsing (`23/28`) and `52.2%` of parsed samples beating random initialization (mean `78.6` SGD-equivalent steps; led by `sum2` at `100%` beats random, mean $R^2 = 0.9761$, and `linear` at `66.7%`), whereas `Qwen3-1.7B` failed completely (`0/28` parsed) [[claim:C-d01ce472cc27]]. Direct text-based weight writing is emergent with maker scale but remains weak on nonlinear functions (overall mean $R^2 = -1.2769$) [[claim:C-d01ce472cc27]].

[[figure:C-c2153d54bada]]

Figure: Experiment G5 Part B (E09) text-based tiny-MLP weight writing across 7 functions for `Qwen3-1.7B` and `Qwen3-4B`.

---

## 5. Level 2: Isolated Self-Improvement (H2 and H3 Audit)

- **Level 2 CPU RSI (3 rounds, synthetic MLPs):** Arm A promoted `v1` with `+0.0486` meta-val gain (H2), `+0.0461` independent unseen-family $\times$ unseen-architecture H3 gain, and `-0.0008` capability delta (within the `0.025` retention bound), while Arm B1 promoted 0 rounds and retained `v0` [[claim:C-700bfab9cd12]].
- **Experiment G3 (4-round curriculum GPU RSI, `SmolLM2` + `Qwen3-0.6B`):** Starting from the 60-iteration G1 RL Arm A champion `v0`, meta-validation on `SmolLM2-135M` dev already saturated at `+0.9635`, yielding **0 promotions across all 4 rounds** (`val_gain = +0.0000`) while rejected candidates degraded independent H3 transfer (`0.3340`–`0.5156` vs `0.5303` for `v0`) [[claim:C-f3036b96ba8d]].

[[figure:C-61ea27e8b23f]]

Figure: Level 2 CPU isolated self-improvement trajectories over 3 rounds for Arm A and Arm B1.

[[figure:C-4442e745c05b]]

Figure: Experiment G3 4-round curriculum Level 2 GPU RSI trajectory starting from saturated G1 `v0`.

---

## 6. Experiment G7: Controlled Multi-Architecture RL Arm A & Geometry Ablation

To test whether multi-architecture meta-training and model-geometry conditioning close the cross-architecture gap observed in G1, Experiment G7 (`scripts/run_g7_multimodel_arm_a.py`, A100-80GB, 2 RL seeds) trained RL Arm A jointly on `SmolLM2-135M` and `Qwen3-0.6B-Base` with and without the 4 model-geometry features and evaluated all 72 held-out pairs (including completely unseen `SmolLM2-360M`).

- **Multi-architecture + geometry conditioning closes G1's gap:** Jointly trained RL Arm A with 4 model-geometry features achieved `+0.7354` overall (`+0.7171` on `Qwen3-0.6B`), significantly outperforming G1 single-architecture RL (`+0.6832`, $p_t = 0.01676$, $p_w = 0.01484$; `+0.1670` on `Qwen3-0.6B`, $p_w = 0.00053$) and the controlled No-Geometry ablation (`+0.7164` overall, $p_t = 0.03250$; `+0.6576` on `Qwen3-0.6B`, $p_w = 0.00286$) [[claim:C-551a57b5cf23]].
- **Standing against Heuristic and Prompted `Qwen3-4B`:** Multi-architecture + geometry RL Arm A (`+0.7354`) showed no statistically significant difference from Heuristic Arm A (`+0.7329`, $p_t = 0.744$; non-significance does not establish equivalence) while trailing Prompted `Qwen3-4B` (`+0.7500`, $p_w = 0.00049$) on the clean 72-pair suite [[claim:C-551a57b5cf23]].

[[figure:C-4cfb1b29d9c4]]

Figure: Experiment G7 controlled comparison of Multi-Architecture RL Arm A with and without model-geometry conditioning across 72 held-out pairs.

---

## 7. Limitations, Causal Scope, and Prioritized Follow-Up Plan

- **Unablated trimming effect in G6 (GPU-credit blocker):** Under 25% label corruption (`G6`), RL Noisy-Aware Arm A beat Heuristic Arm A by `+0.1029` on noisy pairs (`p_w = 0.00488`) while selecting `loss_trim_frac = 0.3` [[claim:C-7e4e21798f0d]]. The controlled trimming ablation script (`scripts/run_g6_ablation.py`, syntax-verified on CPU) was queued (`T-6df4ff997c77`) but stopped when workspace GPU compute credits were exhausted; separating RL policy selection from enabling `loss_trim_frac = 0.3` is therefore **Priority 1** once GPU credits are replenished.
- **Multi-factor vs. isolated ablations:** In Arm A, `G7` isolated a `+0.0190` overall (`+0.0595` on `Qwen3-0.6B`, $p_w = 0.00286$) gain from adding the 4 model-geometry features under the same multi-architecture training budget [[claim:C-551a57b5cf23]]. In Arm B, `G4` changed both training-model diversity and geometry features relative to `G2-Transfer`, so their individual causal contributions are not separated in Arm B [[claim:C-26a9d2db43a3]] (**Priority 2**: Arm B geometry ablation + 3-seed replication).
- **Level 2 RSI saturation:** In `G3`, `v0` started at `+0.9635` meta-val and recorded 0 promotions across 4 rounds [[claim:C-f3036b96ba8d]]. This is consistent with—though does not alone prove—meta-validation saturation limiting self-improvement (**Priority 3**: Level 2 GPU RSI starting from an unsaturated noisy/hard `G6` regime).
