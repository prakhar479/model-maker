# Model-Maker: RL Framework & Loop 0 Harness

Exploratory harness and RL framework for the question: **can a model learn to make other models better, and then itself?**

## Model-Maker Framework (Level 0, Level 1, Level 2)

The `mm/framework/` package implements an end-to-end, CPU-first reinforcement learning framework for Model-Maker built on top of `mm/lora.py`, `mm/recipes.py`, `mm/tasks/suite.py`, `mm/weightspace/tiny.py`, and `mm/executors/recipe_lora.py`:

- **Core contracts (`mm/framework/interfaces.py`)**: Isolated `TaskView` (train/dev only, no `reward_val` or `test` leakage), immutable `TargetModel.clone()`, `IsolatedEvaluator` computing $R = S(T', \tau) - S(T, \tau)$, and JSONL-backed `ExperienceBuffer`.
- **Level 0 CPU environment (`mm/framework/level0_env.py`)**: Small `LoRALinear`-wrapped MLPs across 2 seen + 2 unseen architectures (`mlp_h16_tanh`, `mlp_h24_relu`, `mlp_h32_gelu`, `mlp_h20_2l_tanh`) and 6 seen + 3 unseen procedural task families (regression and classification with clean, noisy/outlier, small-sample, and ill-conditioned regimes).
- **Intervention Arms (`mm/framework/arms.py`)**:
  - **Arm A (Training generation)**: `ArmAPolicy` + `ArmAExecutor` generating LoRA training recipes, loss types, and curricula (`uniform`, `clean_trim`, `augment_jitter`, `hard_mining`).
  - **Arm B (Direct weight generation)**:
    - **B1 (`ArmBHypernetPolicy`)**: RL-trained Gaussian hypernetwork generating architecture-adaptive LoRA weights `(A, B, scale)` strictly from black-box rewards (no target backprop).
    - **B2 (`ArmBWeightTokenPolicy`)**: RL-trained autoregressive discrete weight-token GRU decoder over a 17-value quantized codebook.
    - **B3 (`ArmBTextWeightAdapter`)**: Bridge to `mm/weightspace/tiny.py` text-based MLP weight writing.
- **Baselines (`mm/framework/baselines.py`)**: `RandomArmAImprover`, `ConventionalLoRAImprover`, `PromptedHeuristicArmAImprover`, and `RandomArmBImprover`.
- **RL Loop (`mm/framework/rl.py`)**: `GRPOTrainer` (Group-Relative Policy Optimization with per-task group baselines, entropy regularization, JSONL logging, and validation checkpointing).
- **Level 1 Extension (`mm/framework/level1_llm.py`)**: Connects `Level1ArmAPolicy` and direct LoRA weight injection to `LoadedTarget` (runs on CPU with `MM_TINY=1` or on GPU with pretrained HF small LLMs).
- **Level 2 Isolated Self-Improvement (`mm/framework/self_improve.py`)**: `ImmutableModelRegistry` (SHA-256 verified, refuses overwriting `v0`), isolated candidate cloning, LoRA self-adaptation on the maker's own backbone, general-capability retention checks, and an independent held-out H3 meta-test suite.

### Systematic Experiment Records & Findings

- **Research report**: [`docs/FINDINGS.md`](docs/FINDINGS.md) — full methodology, statistical comparisons, captured figures, limitations, and Level 0 / Level 1 GPU / Level 2 RSI results.
- **Master experiment registry**: [`results/experiment_registry.json`](results/experiment_registry.json) and [`results/experiment_registry.csv`](results/experiment_registry.csv) — machine-readable index of every run, hardware, config, headline metric, verdict, and artifact path (rebuilt via `python scripts/build_experiment_registry.py`).

### Quick start (CPU & GPU)

```bash
pip install -e . --no-build-isolation --no-deps
python scripts/run_level0_h1.py                    # Level 0 H1 experiment (CPU, 3 RL seeds)
python scripts/run_level2_rsi.py                   # Level 2 isolated self-improvement (CPU, H2 & H3)
HF_HUB_DISABLE_XET=1 python scripts/run_level1_gpu.py      # Level 1 H1 on GPU (SmolLM2-135M & 360M)
HF_HUB_DISABLE_XET=1 python scripts/run_level2_gpu_rsi.py  # Level 2 isolated RSI on GPU (SmolLM2)
python scripts/build_experiment_registry.py        # Rebuild master experiment registry
python -m mm l1-demo --tiny                        # Level 1 Transformer LM RL + LoRA demo on CPU
MM_TINY=1 pytest -q tests/                         # Full unit & integration test suite (17 tests)
```

---

## Loop 0 Calibration Harness (Azure / DGX Spark)

This repo also runs **loop 0 (calibrate)** of the plan on **Azure GPU VMs** and an
**NVIDIA DGX Spark**. The code is the same; a hardware profile (`--profile`) sets the differences.

## Quick start on Azure

Everything below `local$` runs on your own machine (Azure CLI logged in). Everything below `vm$` runs on a VM.

**Once per subscription**
1. In the portal, open **Quotas → Compute** and request vCPU quota in your region for the GPU family
   (for example "Standard NCADSH100v5 Family vCPUs": 40 per NC40ads H100 VM). For spot VMs, also request
   "Total Regional Spot vCPUs". Approval can take a few days.
2. In **Cost Management → Budgets**, add alerts at 50 %, 80 % and 100 % of the credits.

**Each batch**
```bash
local$ cp scripts/azure/azure.env.example scripts/azure/azure.env   # edit: subscription, storage name, VM size
local$ bash scripts/azure/create.sh                                 # RG, storage, N VMs with identities
local$ scp modelmaker.zip azureuser@<vm-ip>:  &&  ssh azureuser@<vm-ip>
vm$    unzip modelmaker.zip && cd modelmaker && bash scripts/azure/vm_setup.sh
vm$    source ~/mmenv/bin/activate
vm$    python -m mm env
vm$    python -m mm bench batches/b00.yaml --profile azure-h100      # once per GPU type (~10 min)
vm$    python -m mm smoke batches/b00.yaml --profile azure-h100      # must print SMOKE PASS
vm$    sudo systemctl enable --now mm                                # start; survives reboot and eviction
vm$    tail -f logs/run_s*.log
local$ tmux new -s watch 'bash scripts/azure/watch.sh'              # restarts evicted spot VMs
```
Each VM **deallocates itself** when its shards finish, so it stops billing. Then:
```bash
local$ bash scripts/azure/fetch.sh        # downloads all shards, builds results/b00_bundle.zip
local$ bash scripts/azure/teardown.sh     # deletes the VMs; results stay in storage
```
Upload `results/b00_bundle.zip` to the chat.

**How the Azure run works**
- **Shards.** `--shard i/n` gives a process a fixed, hash-based slice of the jobs. There is one process per
  GPU, across one or more VMs. Shard 0 also runs the maker-LLM phase and the jobs that use its outputs.
- **Spot-safe.** On eviction, Azure deallocates the VM. `watch.sh` starts it again when capacity returns,
  and systemd reruns `run_vm.sh`. Every shard then skips jobs already in its ledger. A job that was
  running at eviction is simply run again.
- **Results.** They sync to Blob storage every 5 minutes and at the end. A fresh disk restores from Blob.
- **Cost guard.** The profile sets `price_per_gpu_hour` and `max_cost_usd`. Each shard stops starting new
  jobs when its share is spent. Time is counted while `mm run` is active, at the on-demand price, so spot
  runs are over-counted on purpose. Azure budget alerts remain the real guard.
- **Failures.** After 5 failed starts, a VM tags itself `failed` and deallocates, so it never idles
  while billing.

## Quick start on the DGX Spark

```bash
bash scripts/setup_spark.sh           # NVIDIA PyTorch container, repo + HF cache mounted
python -m mm env                      # must show "native_kernels_for_this_gpu": true
tmux new -s mm 'bash scripts/loop.sh b00'
```
(Add `--profile spark` to the `mm` commands if you run them by hand.)

`scripts/loop.sh` does the whole loop: `env` → `bench` (first time only) → `smoke` → `run` → `bundle`.
At the end, upload `results/b00_bundle.zip` (target: below 5 MB) to the chat.

If the smoke test fails, the script stops. Send `logs/b00_smoke.txt` and `results/b00_smoke/summary.md`.

## Commands

| Command | What it does | Time |
|---|---|---|
| `python -m mm env` | Versions, GPU, sm_121 kernel check | seconds |
| `python -m mm bench batches/b00.yaml` | E00: matmul TFLOPS, copy bandwidth, SDPA and torch.compile check, seconds per 100 steps per target, jobs/hour for 1–4 workers, maker tokens/s. Writes `results/bench.json` | ~15 min |
| `python -m mm smoke batches/b00.yaml` | Every experiment at tiny size with the real models. Prints `SMOKE PASS` or the problems | ~10–20 min |
| `python -m mm run batches/b00.yaml` | The batch. Resumable: rerun the same command after a crash, finished jobs are skipped | ≤ 40 h |
| `python -m mm report batches/b00.yaml` | Rebuild `summary.md` and `tables/` from the ledger (works mid-run) | seconds |
| `python -m mm bundle batches/b00.yaml` | Zip for upload | seconds |

Options: `--profile NAME` (spark, azure-h100, azure-a100) · `--shard i/n` · `--workers N` overrides the
bench choice · `--smoke` makes `report`/`bundle` use the smoke results.

## What loop 0 measures

| ID | Question | Decision rule (written before the run) |
|---|---|---|
| E00 | What does this box deliver, and how many concurrent workers maximise jobs/hour? | Use the recommended worker count |
| E01 | Base score and default-recipe score for 24 tasks × 3 targets | — |
| E02 | Reward noise: same recipe, 5 seeds | Seed std ≤ 0.25 × median headroom |
| E03 | Do ¼-length inner runs rank recipes like full runs? | Mean Spearman ρ ≥ 0.7 → use short runs in loop 1 |
| E04 | Oracle per task × target (25 recipes); random-search baseline at k = 1, 4, 16 | ≥ 12 pairs with headroom ≥ 0.10 |
| E06p | Preview: one-shot recipes from a prompted Qwen3-4B | — (pipeline check, first numbers) |
| E09 | Can Qwen3-1.7B/4B write useful weights for tiny MLPs as text? | Beats random init in ≥ 50 % of parsed samples → keep text output; else weight head |

Main metric: normalised gain `g = (score − base) / (oracle − base)`, on a hidden test set that makers never see.

## Design choices for the GB10

The Spark has plenty of memory but only 273 GB/s of bandwidth and about 100 BF16 TFLOPS. So:

- **Small targets, many jobs.** Loop-0 targets are 135M–600M. All of them fit in every worker's memory, so there is no reload between jobs.
- **Several workers on one GPU.** Small models leave the GPU idle during Python overhead and short decode steps. `mm bench` measures 1–4 workers and picks the best.
- **No reload between recipes.** LoRA wrappers (rank ≤ 32) are injected once per model. Each job only re-initialises and enables the modules and rank it needs.
- **Device-resident data.** The training subset is padded once and kept on the GPU. Each step only indexes into it.
- **LM head only where the loss is.** The vocab projection runs only on answer tokens, about 1/5 of positions. This matters most for Qwen3's 151k vocab.
- **Fused AdamW, bf16 weights, fp32 LoRA masters, TF32, SDPA.** There are no host syncs except every 25 steps.
- **Large-batch greedy evaluation that stops at newline.** Decode is bandwidth-bound, so more rows per weight read is almost free.
- **The maker LLM runs first, alone, in its own process.** Its memory is fully freed before the training workers start.
- **Portable stack.** No flash-attn, bitsandbytes or Triton dependency, since these often lack aarch64 + sm_121 builds. torch.compile is off; `mm bench` reports whether it works on your image.

## Layout

```
mm/
  cli.py              commands
  config.py           batch loading, smoke overrides
  hw.py               runtime flags, env report, micro-benchmarks
  tasks/suite.py      24 procedural tasks (6 families); hidden test split
  recipes.py          Arm A0 action space (LoRA recipe)
  lora.py             in-place LoRA (also the Arm B weight interface)
  data.py             tokenisation, device-resident batches
  executors/recipe_lora.py   training loop
  evaluate.py         exact-match evaluation
  makers/llm.py       maker backend (HF; vLLM optional with fallback)
  makers/prompted_recipe.py  Arm A0 prompted maker
  weightspace/tiny.py E09 tiny-MLP weight writing
  llm_phase.py        phase 1: all maker-LLM work
  run/                job expansion, ledger, workers, scheduler
  analysis/report.py  summary.md, tables, gate checks
batches/b00.yaml      loop 0
tests/test_cpu.py     CPU tests with tiny random models
```

## Outputs (`results/b00/`)

`summary.md` (gates first) · `tables/*.csv` (runs, costs, oracle, noise, proxy, E09, prompted preview, failures) · `runs.jsonl` (ledger) · `ww_*.jsonl` (E09 rows) · `artifacts/*.jsonl` (maker outputs) · `env.json` · `config.json` · `llm_phase.json`.

## Troubleshooting

- **`native_kernels_for_this_gpu: false`.** The PyTorch build is too old for sm_121. Use a newer NVIDIA PyTorch container.
- **vLLM.** It is off by default (`llm.backend: hf`). To try it, set `backend: vllm`. Any start-up error falls back to HF and is recorded in `llm_phase.json`. Community sm_121 vLLM builds exist if the stock one fails.
- **CUDA MPS (optional).** If `nvidia-cuda-mps-control -d` works on your Spark, kernels from several workers can overlap. Start it, delete `results/bench.json`, and rerun `mm bench` to see if the recommended worker count goes up.
- **Out of time.** Jobs run in priority order (E01 → E02 → E03 → E04 → E06p), cheapest first. At the deadline, no new jobs start, and the report uses what finished.
- **A worker dies.** Its job is logged as failed and the worker restarts. A failed job is retried once on the next `mm run`.

## Tests (CPU, no downloads)

```bash
MM_TINY=1 pytest -q tests/
```
