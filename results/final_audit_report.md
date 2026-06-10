# Final Audit Report: Causal Execution-State Representations

## Scope Actually Reached

The core infrastructure from `research-plan.md` was implemented: dataset generation, multiple-choice prompts, clean/corrupt pairs, behavioral logit scoring, activation capture, linear probes with shuffled/random-activation controls, residual-stream patching, specificity controls, component patching for the copy diagnostic, figures, and run reports.

The original arithmetic/control-flow hypothesis was not supported in this environment because the tested Gemma models did not clear the behavioral gate on arithmetic, branches, loops, or the broader mixed task ladder. It would not be scientifically defensible to run causal activation analysis on tasks the model does not reliably solve.

After task-ladder diagnostics, two narrower tasks cleared enough behavioral competence for mechanistic analysis:

1. `copy_value`: one assignment followed by `print(x)`.
2. `overwrite_state`: one variable is assigned, overwritten, then printed.

The overwrite task is the stronger diagnostic because it separates stale first assignment from current state after reassignment.

The next rung, `arithmetic_update_small`, was then implemented and tested:

```python
x = a
x = x + b
print(x)
```

with nonzero `a`, nonzero `b`, and `a + b <= 9`. This rung did not clear the behavioral gate, so probes and activation patching were intentionally not run for it.

## Behavioral Gate

Primary mechanistic model analyzed: `google/gemma-4-E2B-it`, Transformers 5.10.2, PyTorch MPS, float16.

The original prompt/task mix failed: Gemma 4 E2B had 18.8% accuracy on the mixed smoke sample. A stricter prompt improved some straight-line diagnostics but still did not reach the plan threshold. The simplified `single_variable_easy` family reached only 43.4% overall because one-step add/multiply remained weak.

The larger checked model, `google/gemma-4-E4B-it`, loaded locally but reached only 26.3% overall accuracy on the mixed strict-prompt smoke sample, with straight-line also at 26.3%. E4B did not rescue the original task ladder under this prompt/evaluation setup.

Copy-only cleared the gate at 82.2% overall accuracy:

| Split | Accuracy |
|---|---:|
| train_random | 83.5% |
| test_random | 77.9% |
| test_var | 83.9% |
| test_template | 86.6% |
| test_format | 78.8% |

Overwrite-state also cleared the gate at 81.9% overall accuracy:

| Split | Accuracy |
|---|---:|
| train_random | 80.0% |
| test_random | 86.4% |
| test_var | 74.2% |
| test_template | 86.6% |
| test_format | 84.1% |

Overwrite diagnostic check: model predictions matched the updated second assignment 81.9% of the time and the stale first assignment only 13.1% of the time. So the overwrite behavior is not explained by simply copying the first visible literal.

Arithmetic-update did not clear the gate:

| Split | Accuracy |
|---|---:|
| train_random | 24.8% |
| test_random | 22.6% |
| test_var | 23.1% |
| test_template | 25.4% |
| test_format | 34.4% |

Overall arithmetic-update accuracy: 25.8%.

Failure-mode audit:

| Diagnostic | Rate |
|---|---:|
| Prediction equals computed `a + b` | 25.8% |
| Prediction equals stale `a` | 11.4% |
| Prediction equals operand `b` | 12.8% |
| Wrong prediction equals stale `a` | 15.4% |
| Wrong prediction equals operand `b` | 17.2% |

This is not a clean stale-state failure. The model is mostly near chance rather than systematically preserving old state or copying the update operand.

Targeted arithmetic diagnostics on all 36 nonzero single-digit additions confirmed the bottleneck:

| Variant | Accuracy |
|---|---:|
| `x = final; print(x)` | 77.8% |
| `x = x + b` update | 30.6% |
| `print(a + b)` | 13.9% |
| `x = a + b; print(x)` | 5.6% |

So the failure is best explained by arithmetic computation under this immediate multiple-choice scoring setup, not by answer-choice scoring, prompt schema, dataset construction, or state-overwrite mechanics.

An E4B arithmetic-update behavior gate was attempted, but on this local MPS environment it ran at roughly 25-30 seconds per example after loading. The full 360-example gate would have taken several hours, so the run was stopped before any behavior table was written. This is not evidence for or against E4B on arithmetic-update; it is a compute feasibility limitation in the current environment.

## Arithmetic-Update Model Screen

Because the arithmetic-update failure was negative evidence against Gemma 4 E2B, not necessarily against the task or hypothesis, a separate behavior-only screening harness was added for `arithmetic_update_small`. The frozen behavior gate was:

| Criterion | Threshold |
|---|---:|
| Overall accuracy | >= 75.0% |
| Every held-out split accuracy | >= 70.0% |
| Computed-output rate minus best shortcut rate | >= 50.0% |
| Maximum predicted-letter share | <= 55.0% |

The screen intentionally does not run mechanistic probes or patching. It only asks whether a candidate model/backend solves the task well enough to justify later causal analysis.

Local Transformers screening found no immediately usable patchable candidate:

| Candidate | Scope | Overall accuracy | Minimum held-out accuracy | Result |
|---|---:|---:|---:|---|
| `Qwen/Qwen2.5-Coder-1.5B-Instruct` | 100-example smoke | 55.0% | 35.0% | Failed |
| `deepseek-ai/deepseek-coder-1.3b-instruct` | smoke | n/a | n/a | Local cache lacked model weights |

A Hugging Face Jobs run for `Qwen/Qwen2.5-Coder-7B-Instruct` on an L4 GPU was attempted as the next patchable-backend route, but the job could not start because the account had insufficient prepaid credit. This is a compute/account limitation, not a model result.

MLX screening then tested locally available quantized models:

| Candidate | Scope | Overall accuracy | Minimum held-out accuracy | Computed-output rate | Stale shortcut rate | Operand shortcut rate | Result |
|---|---:|---:|---:|---:|---:|---:|---|
| `mlx-community/Qwen2.5-Coder-7B-Instruct-4bit` | 100-example smoke | 78.0% | 70.0% | 78.0% | 0.0% | 0.0% | Smoke pass |
| `mlx-community/Qwen3-Coder-30B-A3B-Instruct-4bit` | 100-example smoke | 93.0% | 85.0% | 93.0% | 0.0% | 0.0% | Smoke pass |
| `mlx-community/Qwen3-Coder-30B-A3B-Instruct-4bit` | full 560-example gate | 96.96% | 94.0% | 96.96% | 0.0% | 0.0% | Full gate pass |

Full-gate split accuracies for the Qwen3 MLX candidate:

| Split | Accuracy |
|---|---:|
| train_random | 96.875% |
| test_random | 98.0% |
| test_var | 99.0% |
| test_template | 94.0% |
| test_format | 97.0% |

The full-gate answer distribution was balanced enough for the pre-registered anti-collapse check: the most common predicted letter was 28.75%, well below the 55.0% maximum. None of the 560 predictions mapped to the stale first-line value or the update operand as a shortcut. Among the 17 wrong answers, 4 generations included the correct numeric value but paired it with the wrong option letter, so the letter-only gate is conservative rather than permissive.

This means `arithmetic_update_small` is behaviorally solvable under the frozen task and gate by a stronger local model/backend. It does not yet license mechanistic claims, because the passing run used MLX generation while the existing activation capture, probe, and residual patching harness is built around the PyTorch/Transformers `ModelRunner`.

## Probe Results

For the copy task, `x` was linearly decodable from residual-stream activations and generalized across splits. The best probes reached 100% on held-out examples, while controls were near class-frequency baselines. The caveat is that in the copy task, `x`, the final output, and the visible literal digit are the same value.

Overwrite probes addressed that caveat. At `after_line_1`, the current `x` probe decoded the first assignment, but the final output was near chance. At `after_line_2`, both current `x` and final output were perfectly or near-perfectly decodable across held-out splits.

Best mean overwrite probe accuracy by position:

| Target | Position | Best layer | Mean accuracy |
|---|---|---:|---:|
| current `x` | `after_line_1` | 0 | 1.000 |
| final output | `after_line_1` | 34 | 0.138 |
| current `x` | `after_line_2` | 0 | 1.000 |
| final output | `after_line_2` | 0 | 1.000 |
| current `x` | `after_print` | 10 | 0.804 |
| current `x` | `answer` | 30 | 0.775 |

This is the expected state-transition pattern: before the overwrite, the final answer is not recoverable; after the overwrite, the updated value is recoverable.

## Causal Patching

Copy residual patching used 60 clean/corrupt pairs; 59 pairs had valid clean-corrupt logit-difference denominators after filtering. Key residual-stream copy results:

| Site | Mean rescue |
|---|---:|
| `answer`, layer 30 | 0.895 |
| `answer`, layer 34 | 0.844 |
| `answer`, layer 25 | 0.805 |
| `after_line_1`, layer 0 | 0.434 |
| `after_line_1`, layer 5 | 0.144 |
| `after_print`, all selected layers | ~0.005 |

Overwrite residual patching used 60 clean/corrupt pairs, all valid, with line 1 held fixed and line 2 changed. This pair design directly tests whether the causal effect follows the updated state rather than the first assignment.

Key overwrite residual-stream results:

| Site | Mean rescue | Median rescue | Patched prediction equals clean |
|---|---:|---:|---:|
| `after_line_1`, best layer | 0.000 | 0.000 | 5.0% |
| `after_line_2`, layer 0 | 0.656 | 0.757 | 68.3% |
| `after_line_2`, layer 5 | 0.272 | 0.271 | 28.3% |
| `after_print`, best layer | 0.003 | 0.000 | 5.0% |
| `answer`, layer 25 | 0.741 | 0.844 | 68.3% |
| `answer`, layer 30 | 0.856 | 0.914 | 73.3% |
| `answer`, layer 34 | 1.518 | 0.892 | 86.7% |

The `answer`, layer 34 mean is inflated by positive outliers, so the median and patched-clean rate are more stable summaries. The effect is still strong under those robust summaries.

Specificity control on 30 overwrite pairs added `after_instruction`:

| Position/layer | Mean rescue | Median rescue | Patched prediction equals clean |
|---|---:|---:|---:|
| `after_instruction`, best layer | 0.000 | 0.000 | 6.7% |
| `after_line_1`, best layer | 0.000 | 0.000 | 6.7% |
| `after_line_2`, layer 0 | 0.573 | 0.755 | 76.7% |
| `after_print`, best layer | 0.001 | 0.000 | 6.7% |
| `answer`, layer 34 | 1.216 | 0.857 | 90.0% |

This supports a localized causal effect: patching the pre-program instruction state and stale first-line state does nothing, while patching the post-overwrite state and late answer state shifts logits toward the clean answer.

## Component Localization

Component patching was run for the copy diagnostic only. Candidate component results on 20 pairs:

| Site | Attention rescue | MLP rescue |
|---|---:|---:|
| `after_line_1`, layer 0 | -0.001 | 0.232 |
| `after_line_1`, layer 5 | -0.094 | -0.220 |
| `answer`, layer 25 | -0.024 | 0.019 |
| `answer`, layer 30 | -0.003 | 0.048 |
| `answer`, layer 34 | 0.339 | -0.216 |

The copy assignment-line causal effect is mostly in the first-layer MLP output. The final answer-position effect has an attention-output contribution at layer 34. Component localization has not yet been repeated for overwrite, so overwrite claims should remain at residual-stream level.

## Scientific Conclusion

Supported, narrowly:

Gemma 4 E2B has a causally used representation of a single variable's current assigned digit in simple assignment programs. The strongest evidence is the overwrite task: when the first assignment is held fixed and only the second assignment changes, the updated value is behaviorally used, linearly decodable after the overwrite, and causally recoverable by residual-stream patching at `after_line_2`.

Not supported:

The broader hypothesis from `research-plan.md` is not established for arithmetic execution, two-variable state, branches, or loops. The tested models did not behaviorally solve those tasks above the required gate, so causal analysis on them would be uninterpretable under the current setup.

The minimal arithmetic-update rung is also unsupported for Gemma 4 E2B under the current prompt and immediate answer-letter scoring. The failure audit points to arithmetic computation itself as the bottleneck.

New behavior-only evidence:

The minimal arithmetic-update rung is supported behaviorally for `mlx-community/Qwen3-Coder-30B-A3B-Instruct-4bit`: it passed the full 560-example frozen gate with 96.96% overall accuracy, at least 94.0% accuracy on every held-out split, no stale-value or operand-only shortcut pattern, and no answer-letter collapse.

This changes the next step but not the mechanistic conclusion. The scientifically justified next step is to make the behaviorally passing model patchable, either by obtaining/running a PyTorch/Transformers backend for the Qwen3 Coder A3B model on adequate compute, or by implementing MLX activation capture and intervention support. After that, the exact same full behavior gate must be rerun in the patchable backend before probes or activation patching are interpreted.

Patchable-backend follow-up status:

A PyTorch/Transformers config, standalone GPU runner, and submission helper have been prepared for `Qwen/Qwen3-Coder-30B-A3B-Instruct`. The local machine cannot run the BF16 model because the weights are about 61 GB while local RAM is 34 GB. Hugging Face Jobs could not start even a CPU connectivity check because the account returned `402 Payment Required` for insufficient prepaid credits. Therefore, no Qwen3 PyTorch behavior result exists yet; the current limitation is external compute availability, not model behavior.

An MLX patchable-backend fallback was also investigated. The MLX screening harness now supports next-token option-logit scoring, and this path was verified on a 25-example smoke run with `mlx-community/Qwen2.5-Coder-1.5B-Instruct-4bit`. But the exact Qwen3 MLX logit full gate was locally too slow: the first example took about 112 seconds, projecting to roughly 17 hours for the full 560-example gate. That run was stopped before completion and does not produce behavioral evidence.

Remaining ambiguity:

The overwrite result distinguishes stale value from updated value, but it is still a very small single-variable digit task. It does not prove a general execution-state circuit for multi-step arithmetic or control flow.

The next scientifically justified extension is no longer to search blindly for arithmetic competence; a behaviorally competent setup has now been identified. The next path is backend compatibility: rerun the passing Qwen3 arithmetic-update gate in an activation-accessible backend, then run probes and patching only if that rerun also passes.

## Key Artifacts

- Copy behavior: `results/tables/gemma4_e2b_copy_behavior_summary.csv`
- Copy probes: `results/tables/gemma4_e2b_copy_probes.csv`
- Copy residual patching: `results/tables/gemma4_e2b_copy_patching_summary.csv`
- Copy specificity control: `results/tables/gemma4_e2b_copy_control_patching_summary.csv`
- Copy component localization: `results/tables/gemma4_e2b_copy_attn_patching_summary.csv`, `results/tables/gemma4_e2b_copy_mlp_patching_summary.csv`
- Overwrite behavior: `results/tables/gemma4_e2b_overwrite_behavior_summary.csv`
- Overwrite probes: `results/tables/gemma4_e2b_overwrite_probes.csv`
- Overwrite residual patching: `results/tables/gemma4_e2b_overwrite_patching_summary.csv`
- Overwrite specificity control: `results/tables/gemma4_e2b_overwrite_control_patching_summary.csv`
- Arithmetic-update behavior: `results/tables/gemma4_e2b_arithmetic_update_behavior_summary.csv`
- Arithmetic-update diagnostics: `results/tables/gemma4_e2b_arithmetic_update_diagnostics.csv`
- E4B behavioral smoke: `results/tables/gemma4_e4b_smoke_behavior_summary.csv`
- Local Transformers arithmetic-update screen: `results/tables/arithmetic_update_screen_local_summary.csv`, `results/arithmetic_update_screen_local_report.md`
- MLX arithmetic-update smoke screen: `results/tables/arithmetic_update_screen_mlx_summary.csv`, `results/arithmetic_update_screen_mlx_report.md`
- MLX Qwen3 arithmetic-update full gate: `results/tables/arithmetic_update_screen_mlx_qwen3_full_summary.csv`, `results/arithmetic_update_screen_mlx_qwen3_full_report.md`
- Qwen3 patchable-backend status: `results/qwen3_patchable_backend_status.md`
- MLX logit smoke screen: `results/tables/arithmetic_update_screen_mlx_logit_smoke_summary.csv`, `results/arithmetic_update_screen_mlx_logit_smoke_report.md`
- Figures: `results/figures/gemma4_e2b_copy_*.png`, `results/figures/gemma4_e2b_overwrite_*.png`
- Run reports: `results/gemma4_e2b_copy_report.md`, `results/gemma4_e2b_overwrite_report.md`, `results/gemma4_e2b_overwrite_control_report.md`

## Reproduction Commands

```bash
.venv/bin/python -m pytest -q

.venv/bin/cesr generate --config configs/gemma4_e2b_copy.yaml
.venv/bin/cesr verify --config configs/gemma4_e2b_copy.yaml
PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/cesr behavior --config configs/gemma4_e2b_copy.yaml
PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/cesr collect-activations --config configs/gemma4_e2b_copy.yaml
.venv/bin/cesr probes --config configs/gemma4_e2b_copy.yaml
PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/cesr patch --config configs/gemma4_e2b_copy.yaml
PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/cesr patch --config configs/gemma4_e2b_copy_control.yaml
PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/cesr patch --config configs/gemma4_e2b_copy_attn.yaml
PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/cesr patch --config configs/gemma4_e2b_copy_mlp.yaml

.venv/bin/cesr generate --config configs/gemma4_e2b_overwrite.yaml
.venv/bin/cesr verify --config configs/gemma4_e2b_overwrite.yaml
PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/cesr behavior --config configs/gemma4_e2b_overwrite.yaml
PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/cesr collect-activations --config configs/gemma4_e2b_overwrite.yaml
.venv/bin/cesr probes --config configs/gemma4_e2b_overwrite.yaml
PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/cesr patch --config configs/gemma4_e2b_overwrite.yaml
PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/cesr patch --config configs/gemma4_e2b_overwrite_control.yaml
.venv/bin/cesr report --config configs/gemma4_e2b_overwrite.yaml
.venv/bin/cesr report --config configs/gemma4_e2b_overwrite_control.yaml

.venv/bin/cesr generate --config configs/gemma4_e2b_arithmetic_update.yaml
.venv/bin/cesr verify --config configs/gemma4_e2b_arithmetic_update.yaml
PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/cesr behavior --config configs/gemma4_e2b_arithmetic_update.yaml
.venv/bin/cesr report --config configs/gemma4_e2b_arithmetic_update.yaml

PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/cesr screen-behavior --config configs/arithmetic_update_screen_local.yaml
.venv/bin/cesr screen-mlx-behavior --config configs/arithmetic_update_screen_mlx.yaml
.venv/bin/cesr screen-mlx-behavior --config configs/arithmetic_update_screen_mlx_qwen3_full.yaml

.venv/bin/cesr screen-behavior --config configs/arithmetic_update_screen_qwen3_patchable.yaml
.venv/bin/python jobs/prepare_qwen3_patchable_job.py
.venv/bin/cesr screen-mlx-behavior --config configs/arithmetic_update_screen_mlx_logit_smoke.yaml
```
