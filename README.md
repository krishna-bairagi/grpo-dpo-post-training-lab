# GRPO & DPO Post-Training Lab

[![CI](https://github.com/krishna-bairagi/grpo-dpo-post-training-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/krishna-bairagi/grpo-dpo-post-training-lab/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A clean, production-grade PyTorch implementation of modern LLM post-training objectives — **GRPO (Group Relative Policy Optimization with Verifiable Rewards / RLVR)**, **DPO (Direct Preference Optimization)**, and **SimPO (Simple Preference Optimization)** — complete with deterministic programmatic verifiers, unbiased `pass@k` evaluation, a fast RoPE `TinyCausalLM` for CPU/MPS experimentation, and validated Hugging Face `trl` multi-GPU recipes for A100/H100 clusters.

<p align="center">
  <img src="assets/demo.gif" alt="GRPO, DPO, and SimPO CPU benchmark demo" width="900" />
</p>

## One-Command Try & Install

Run the GRPO (RLVR) CPU demo immediately with [`uvx`](https://docs.astral.sh/uv/) (zero clone required):

```bash
uvx --from git+https://github.com/krishna-bairagi/grpo-dpo-post-training-lab.git post-train grpo-demo --steps 30 --group-size 8
```

Or install directly via `pip`:

```bash
pip install git+https://github.com/krishna-bairagi/grpo-dpo-post-training-lab.git
post-train dpo-demo
post-train grpo-demo --steps 30 --group-size 8
```

---

## Architecture & Post-Training Pipeline

```mermaid
flowchart LR
    P["Prompt Batch x"] --> G["Policy Model pi_theta (TinyCausalLM + RoPE)"]
    G --> R["Sample G Rollouts {y_1 ... y_G}"]
    R --> V["Programmatic RLVR Verifiers (Math / JSON / Tool / Composite)"]
    V --> A["Group Advantage Normalization A_i = (r_i - mean) / (std + eps)"]
    R --> REF["Frozen Reference Policy pi_ref"]
    A --> L["GRPO Loss: DAPO Clip-Higher + Schulman k3 KL"]
    REF --> L
    G --> L
    L --> U["Clipped Gradient Update -> Updated pi_theta"]
    U --> E["Unbiased pass@k Evaluation (Chen et al.)"]
```

---

## Core Objectives Implemented From Scratch

### 1. Direct Preference Optimization (DPO / cDPO)
Optimizes policy $\pi_\theta$ against a frozen reference policy $\pi_{\text{ref}}$ on chosen/rejected pairs $(x, y_w, y_l)$ while cleanly masking prompt and padding tokens:

$$\mathcal{L}_{\text{DPO}}(\theta) = -\mathbb{E}\left[(1-\epsilon)\log\sigma(\beta \Delta) + \epsilon\log\sigma(-\beta \Delta)\right]$$

$$\Delta = \left(\log\pi_\theta(y_w|x) - \log\pi_\theta(y_l|x)\right) - \left(\log\pi_{\text{ref}}(y_w|x) - \log\pi_{\text{ref}}(y_l|x)\right)$$

### 2. Simple Preference Optimization (SimPO)
Reference-free, length-normalized preference optimization with an explicit target reward margin $\gamma \ge 0$:

$$\mathcal{L}_{\text{SimPO}}(\theta) = -\mathbb{E}\left[\log\sigma\left(\frac{\beta}{|y_w|}\log\pi_\theta(y_w|x) - \frac{\beta}{|y_l|}\log\pi_\theta(y_l|x) - \gamma\right)\right]$$

### 3. Group Relative Policy Optimization (GRPO + DAPO Clip-Higher)
Eliminates the value critic by sampling $G$ on-policy rollouts $\{y_1, \dots, y_G\}$ per prompt, scoring each with deterministic programmatic verifiers $r_i$, and normalizing advantages within each group (assigning exact `0.0` to zero-variance groups):

$$A_i = \frac{r_i - \mathrm{mean}(\{r_1,\dots,r_G\})}{\mathrm{std}(\{r_1,\dots,r_G\}) + \varepsilon}$$

Per-token policy ratios $r_{i,t} = \exp(\log \pi_\theta(y_{i,t}) - \log \pi_{\text{old}}(y_{i,t}))$ use **DAPO-style asymmetric clipping** (`clip_eps_low=0.20`, `clip_eps_high=0.28`) to prevent entropy collapse, regularized with the strictly non-negative **Schulman $k_3$ KL estimator**:

$$\widehat{D}_{\text{KL}}(\pi_\theta \,\|\, \pi_{\text{ref}}) = \exp(\log \pi_{\text{ref}} - \log \pi_\theta) - (\log \pi_{\text{ref}} - \log \pi_\theta) - 1 \ge 0$$

---

## Verified CPU Benchmark Output

Running `python examples/run_grpo_and_dpo_demo.py` on CPU (`TinyCausalLM`, 2-layer RoPE causal transformer):

### Preference Optimization (DPO & SimPO)

| Method | Initial Loss | Final Loss | Initial Acc | Final Acc | Final Margin | Time (s) |
|---|---:|---:|---:|---:|---:|---:|
| DPO | 0.6931 | 0.0056 | 0.0% | 100.0% | 7.8009 | 0.59 |
| SimPO | 0.9851 | 0.0092 | 50.0% | 100.0% | 6.4289 | 0.37 |

### Reinforcement Learning with Verifiable Rewards (GRPO)

| Method | Mean Reward | Pass@1 | Pass@4 | KL Penalty | Time (s) |
|---|---:|---:|---:|---:|---:|
| SFT Baseline | 0.325 | 15.6% | 57.1% | 0.0000 | 0.00 |
| GRPO (RLVR) | 0.800 | 75.0% | 75.0% | 0.7225 | 2.08 |

---

## Programmatic RLVR Verifiers

All verifiers in `src/post_training_lab/verifiers.py` return a typed Pydantic `VerificationResult(passed, reward, reason, details)`:

- **`FormatAndMathVerifier`** — validates non-empty `<think>...</think>` reasoning plus final answer extraction (`\boxed{...}`, `<answer>...</answer>`, or `Final Answer: ...`) and safe AST arithmetic/fraction/symbolic comparison.
- **`JsonSchemaVerifier`** — parses raw or fenced JSON blocks and enforces required keys, optional strict keys, and JSON types (properly distinguishing `bool` from `int`).
- **`ToolCallVerifier`** — validates `<tool_call>{...}</tool_call>` syntax, allowlisted tool names, and per-tool argument schemas.
- **`CompositeVerifier`** — weighted combination of programmatic verifiers with built-in anti-reward-hacking guards (length bounds and n-gram repetition loop penalties).

---

## Quickstart

```bash
# 1. Create virtual environment and install package + dev tools
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e . pytest ruff

# 2. Run the end-to-end DPO, SimPO, and GRPO CPU benchmark
.venv/bin/python examples/run_grpo_and_dpo_demo.py

# 3. Use the CLI entrypoints
.venv/bin/post-train dpo-demo
.venv/bin/post-train dpo-demo --simpo
.venv/bin/post-train grpo-demo --steps 30 --group-size 8
.venv/bin/post-train eval-verifiers

# 4. Run full PyTorch test suite and linter
.venv/bin/pytest -v
.venv/bin/ruff check src tests examples
```

---

## Scaling to Multi-GPU Clusters with Hugging Face TRL

Ready-to-run YAML recipes for 8x A100/H100 clusters live in `configs/grpo_qwen_7b.yaml` and `configs/dpo_qwen_7b.yaml`:

```bash
pip install "post-training-lab[gpu]"
```

```python
from post_training_lab.trl_recipes import (
    format_accelerate_launch_command,
    instantiate_trl_config,
    load_trl_recipe,
)

recipe = load_trl_recipe("configs/grpo_qwen_7b.yaml")
trl_grpo_config = instantiate_trl_config(recipe)  # returns trl.GRPOConfig
print(format_accelerate_launch_command("configs/grpo_qwen_7b.yaml", recipe))
```

Example cluster launch command generated from `configs/grpo_qwen_7b.yaml`:

```bash
accelerate launch --num_processes 8 --mixed_precision bf16 --use_deepspeed --zero_stage 2 \
  -m post_training_lab.trl_recipes --config configs/grpo_qwen_7b.yaml
```

---

## Repository Layout

```text
grpo-dpo-post-training-lab/
├── configs/
│   ├── grpo_qwen_7b.yaml          # 8x GPU Qwen2.5-7B GRPO + vLLM + DAPO recipe
│   └── dpo_qwen_7b.yaml           # 8x GPU Qwen2.5-7B DPO recipe
├── examples/
│   └── run_grpo_and_dpo_demo.py   # End-to-end CPU DPO / SimPO / GRPO benchmark
├── src/post_training_lab/
│   ├── verifiers.py               # FormatAndMath, JsonSchema, ToolCall, Composite verifiers
│   ├── losses.py                  # Masked sequence logprobs, DPO, SimPO, GRPO + k3 KL
│   ├── model.py                   # SimpleTokenizer + RoPE TinyCausalLM + generate_group()
│   ├── trainers.py                # DPOTrainer, GRPOTrainer, sft_warmup()
│   ├── metrics.py                 # Exact pass@k estimator + Markdown table builder
│   ├── trl_recipes.py             # Validated YAML loader for TRL GRPOConfig / DPOConfig
│   └── cli.py                     # `post-train` CLI
└── tests/                         # 25 PyTorch math, verifier, trainer, and CLI tests
```

## License

MIT License — Copyright (c) 2026 Krishna Bairagi.
