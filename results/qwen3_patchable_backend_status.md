# Qwen3 Patchable Backend Status

## Objective

Rerun the exact frozen `arithmetic_update_small` behavior gate for `Qwen/Qwen3-Coder-30B-A3B-Instruct` in a patchable PyTorch/Transformers backend.

The prior passing result used `mlx-community/Qwen3-Coder-30B-A3B-Instruct-4bit` through MLX generation. That result establishes behavioral competence, but it does not expose activations to the current residual-stream probe and patching harness.

## Current Evidence

The exact Transformers model repository exists:

- Model: `Qwen/Qwen3-Coder-30B-A3B-Instruct`
- Architecture: `Qwen3MoeForCausalLM`
- Library: Transformers
- Weight format: BF16 safetensors
- Weight storage: about 61 GB

Local execution is not feasible on the current machine:

- Local RAM: 34 GB
- Local free disk at check time: 87 GB
- Model weights alone exceed local RAM before runtime overhead.

Hugging Face Jobs execution is currently blocked before model execution:

- A CPU Jobs connectivity check returned `402 Payment Required`.
- Error: insufficient prepaid credit balance.
- `hf jobs ps` showed no existing jobs.
- The same `402 Payment Required` blocker was reconfirmed through the MCP Jobs submission path after the GPU runner was prepared.

This is an account/compute blocker, not evidence for or against the model.

An official FP8 Transformers variant also exists (`Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8`) and stores about 31 GB of weights, but it is not a clean local substitute on this 34 GB machine. It leaves almost no runtime headroom and would add a quantization/hardware-kernel difference that would need its own parity audit.

MLX was also investigated as an alternative patchable route because the behaviorally passing 4-bit Qwen3 model is already local. A next-token option-logit scoring mode was added to the MLX screening harness. It uses MLX's `generate_step` path and applies the same frozen gate/shortcut/bias summary as the generation screen.

That path works on a small cached MLX model:

- Config: `configs/arithmetic_update_screen_mlx_logit_smoke.yaml`
- Model: `mlx-community/Qwen2.5-Coder-1.5B-Instruct-4bit`
- Scope: 25-example smoke
- Result: completed and wrote summary artifacts.

However, the exact Qwen3 MLX full logit gate is not locally feasible. After optimization through `generate_step`, the first Qwen3 example still took about 112 seconds, projecting to roughly 17 hours for the 560-example frozen gate. The run was stopped before completion and no full Qwen3 MLX logit result was written. This means the MLX generation pass remains behavior-only; it still does not license probes or patching.

## Artifacts Added

- Patchable CESR config: `configs/arithmetic_update_screen_qwen3_patchable.yaml`
- Standalone GPU runner: `jobs/qwen3_patchable_gate.py`
- Jobs submission helper: `jobs/prepare_qwen3_patchable_job.py`
- MLX logit smoke config: `configs/arithmetic_update_screen_mlx_logit_smoke.yaml`
- MLX Qwen3 logit full config: `configs/arithmetic_update_screen_mlx_qwen3_logit_full.yaml`

The CESR config runs the patching-compatible immediate-logit gate:

```bash
.venv/bin/cesr screen-behavior --config configs/arithmetic_update_screen_qwen3_patchable.yaml
```

The standalone job runner reports two modes:

| Mode | Purpose |
|---|---|
| `logit` | Patching-compatible next-token option-letter scoring. This is the gate that licenses probes/patching. |
| `generation` | Greedy generated-letter parity check against the previous MLX behavior run. |

The submission helper packages the frozen examples into an ignored env file and prints reproducible HF Jobs commands. The primary target is `a100-large`, which has one 80 GB A100 and enough RAM/storage for the BF16 model. A second high-VRAM option is `rtx-pro-6000`.

```bash
.venv/bin/python jobs/prepare_qwen3_patchable_job.py
hf jobs uv run --flavor a100-large --timeout '6h' --env-file 'jobs/qwen3_patchable_gate.env' --secrets HF_TOKEN --detach jobs/qwen3_patchable_gate.py
```

## Decision Rule

If the PyTorch/Transformers `logit` gate passes the same frozen thresholds, proceed to activation collection, probes, and residual patching for Qwen3 arithmetic update.

If `generation` passes but `logit` fails, do not run patching yet. That would indicate a scoring mismatch between generated-answer behavior and immediate-logit behavior.

If both fail, audit backend, quantization, prompt serialization, tokenization, and decoding differences between MLX and Transformers before drawing a mechanistic conclusion.

If adequate external compute is unavailable, do not substitute the prior MLX generation pass for a patchable gate. The missing evidence is specifically a full patching-compatible logit gate for Qwen3.

## Verification

Local verification completed:

- `jobs/qwen3_patchable_gate.py` compiles.
- `jobs/prepare_qwen3_patchable_job.py` compiles.
- `configs/arithmetic_update_screen_qwen3_patchable.yaml` parses and targets the correct model.
- The generated env file round-trips through `jobs/qwen3_patchable_gate.py --dry-run` and recovers exactly 560 `arithmetic_update_small` examples with split counts: 160 train_random, 100 test_random, 100 test_var, 100 test_template, and 100 test_format.
- MLX logit smoke completed and wrote `results/tables/arithmetic_update_screen_mlx_logit_smoke_summary.csv`.
- The exact Qwen3 MLX logit full run was intentionally stopped as infeasible after about 112 seconds for the first example; no full-gate artifact was produced.
- Test suite: `11 passed`, with only MLX SWIG deprecation warnings.
