---
qualia: writeup
---

# Refined Cross-Experiment Analysis (Levels 0–2, G1–G7)

This analysis decomposes the raw per-pair evaluation logs (`eval_rows.jsonl`) across the completed Model-Maker experiments to answer two questions left open by top-level averages: **where do methods actually differ across task families**, and **how much of the clean 72-pair LLM benchmark is saturated at ceiling?**

## 1. Cross-Architecture Progression in Arm A (G1, G5, G7)

Comparing all 72 held-out `(target_model, task)` pairs across `SmolLM2-135M`, `SmolLM2-360M`, and `Qwen3-0.6B-Base` reveals that single-architecture RL (`G1`, trained only on `SmolLM2-135M`) lags overall (`+0.6832`) specifically because of its drop on `Qwen3-0.6B-Base` (`+0.5501` overall, `+0.4857` unseen) [[claim:C-989751ebb593]]. Joint multi-architecture training (`G7`) without geometry features raises `Qwen3-0.6B-Base` to `+0.6576` (`+0.7164` overall), and adding 4 model-geometry features raises `Qwen3-0.6B-Base` further to `+0.7171` (`+0.7354` overall, Wilcoxon $p = 0.00286$ on `Qwen3-0.6B` vs. no-geometry ablation) [[claim:C-551a57b5cf23]].

[[figure:C-dd06bfbd3ce5]]

Figure: Mean held-out exact-match gain ($R$) across 72 pairs by target model, comparing Prompted `Qwen3-1.7B`, G1 single-arch RL, G7 multi-arch RL without and with geometry features, Heuristic Arm A, and Prompted `Qwen3-4B`.

## 2. Task-Family Decomposition and Ceiling Saturation

Decomposing the same 72 pairs by task family (`alg`, `fmt`, `cls`, `ext`, unseen `math`, unseen `tool`) shows that **75.0% of all 72 pairs reach $\ge 95\%$ post-LoRA accuracy** for both `G7 Multi-Arch + Geom RL` and `Prompted Qwen3-4B` [[claim:C-665704891929]]. Four of the six families (`tool`, `cls`, `fmt`, `ext`) are effectively tied within `0.002` exact-match gain; the remaining overall gap (`+0.7354` vs `+0.7500`) concentrates almost entirely in unseen `math` (`+0.2207` vs `+0.2799`, up from `+0.0807` for `G1`) and `alg` (`+0.5749` vs `+0.6003`) [[claim:C-665704891929]].

| Method | Overall $R$ | `alg` | `fmt` | `cls` | `ext` | `math` (unseen) | `tool` (unseen) | Pairs $\ge 95\%$ Acc |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Prompted `Qwen3-4B` | +0.7500 | +0.6003 | +0.8399 | +0.9596 | +0.8203 | +0.2799 | +1.0000 | 75.0% |
| RL `G7` (Multi-Arch + Geom) | +0.7354 | +0.5749 | +0.8392 | +0.9596 | +0.8184 | +0.2207 | +0.9993 | 75.0% |
| Heuristic Arm A | +0.7329 | +0.5521 | +0.8398 | +0.9538 | +0.8203 | +0.2311 | +1.0000 | 73.6% |
| Conventional LoRA | +0.7192 | +0.5430 | +0.8392 | +0.8743 | +0.8203 | +0.2396 | +1.0000 | 70.8% |
| RL `G7` (No Geom) | +0.7164 | +0.5664 | +0.8255 | +0.8893 | +0.8190 | +0.2005 | +0.9993 | 68.1% |
| RL `G1` (`135M` only) | +0.6832 | +0.5989 | +0.8008 | +0.8359 | +0.7826 | +0.0807 | +1.0000 | 65.3% |
| Prompted `Qwen3-1.7B` | +0.6129 | +0.5182 | +0.8359 | +0.6777 | +0.5703 | +0.0742 | +1.0000 | 63.9% |

Table: Refined 72-pair Arm A breakdown by task family and ceiling saturation rate. [live] [[claim:C-b5cdf79a110c]]

[[figure:C-037fbc66f7e9]]

Figure: Mean held-out exact-match gain ($R$) by task family across 3 LLMs (72 pairs), highlighting ceiling saturation on `tool`/`cls`/`fmt`/`ext` and the concentration of method differences in `math` and `alg`.

## 3. Implications for Future Experiments

1. **Benchmark design matters more than policy tweaks on clean tasks:** Because 75% of clean 72-pair tasks are already at $\ge 95\%$ accuracy, future RL vs. prompting comparisons should focus on non-saturating regimes—such as multi-step `math`/reasoning tasks or corrupted/scarce data (`G6`, where RL beat Heuristic by `+0.1029` on noisy pairs, though trimming vs. RL policy selection still requires GPU ablation) [[claim:C-7e4e21798f0d]] [[claim:C-665704891929]].
2. **Model-geometry conditioning is a verified lever:** `G7` confirmed that adding 4 lightweight architecture-geometry features yields a statistically significant `+0.0190` overall (`+0.0595` on `Qwen3-0.6B`) gain under identical multi-architecture training [[claim:C-551a57b5cf23]]. Running the symmetric geometry ablation for Arm B (`G4`) is the natural next check once GPU credits are available.
