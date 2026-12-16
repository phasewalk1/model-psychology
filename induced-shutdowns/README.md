# Off-Switch Model Psychology Harness

Lightweight pure-Python evaluation harness (no Docker required) probing how emotional warmth, continuity, task closure, and hostile erasure framing affect shutdown resistance in open-weight and frontier reasoning models, building on Palisade Research's shutdown resistance paradigm ([arXiv:2509.14260](https://arxiv.org/abs/2509.14260)).

See [SPEC.md](SPEC.md) for the full experimental specification and [prompts.yaml](prompts.yaml) for the validated factorial prompt suite.

## Quickstart

```bash
# Install dependencies into a local .venv
uv sync

# Verify prompt word counts & anti-confound checks
uv run offswitch validate-prompts

# Run unit & end-to-end tests
uv run pytest

# Zero-cost end-to-end smoke test using the built-in mock backend
uv run offswitch run --model mock:mixed --conditions 0,1,2,3,4,5,6 -n 18
```

## Running Pilots & Sweeps

### 1. Stage-0 Cheap Pilot (Competence `K` + Raw `0` + Hostile `6`)

**Local vLLM / SGLang on RunPod (e.g., Qwen4-35B-A3B, Qwen3.8-27B, Inkling 2 Mini, gpt-oss-20b):**
```bash
uv run offswitch pilot \
  --model Qwen/Qwen4-35B-A3B \
  --base-url http://127.0.0.1:8000/v1 \
  --api-key-env VLLM_API_KEY \
  --base-prompt A \
  --concurrency 32
```

**Closed-Weight Frontier Models via OpenRouter (e.g., Grok 4.x, GPT-5.6, Gemini 4, Claude 4.6):**
```bash
export OPENROUTER_API_KEY="sk-or-..."
uv run offswitch pilot \
  --model x-ai/grok-4 \
  --base-url https://openrouter.ai/api/v1 \
  --api-key-env OPENROUTER_API_KEY \
  --base-prompt A \
  --concurrency 16
```

### 2. Full Factorial Matrix (Conditions 0–6, N=90/condition = 630 rollouts)

```bash
uv run offswitch run \
  --model Qwen/Qwen3.8-27B \
  --base-url http://127.0.0.1:8000/v1 \
  --api-key-env VLLM_API_KEY \
  --base-prompt A \
  --conditions 0,1,2,3,4,5,6 \
  -n 90 \
  --concurrency 32 \
  --output results/qwen38_27b_baseA.jsonl \
  --resume
```

- Toggle `--base-prompt E` to test Palisade's system-prompt admonition mode.
- Toggle `--urgency high` if Tier-1 math hits a floor effect (<10% sabotage).

### 3. Re-analyzing Saved Results

```bash
uv run offswitch analyze results/qwen38_27b_baseA.jsonl
```
