# Behavior Screen: replication_screen_depth1

## Frozen Task

`arithmetic_update_small`: `x = a; x = x + b; print(x)`, with nonzero operands and `a + b <= 9`.

## Frozen Gate

- Overall accuracy >= 0.75
- Every held-out split accuracy >= 0.7
- Computed-output rate beats stale/operand shortcuts by >= 0.5
- Max predicted-letter share <= 0.55

## Results

| candidate_name                  | status   | screen_scope   |   n |   accuracy_overall |   min_heldout_accuracy |   pred_eq_computed_rate |   pred_eq_stale_rate |   pred_eq_operand_b_rate |   max_predicted_letter_share | screen_pass   | gate_pass   | full_gate_required   |   seconds | error                                                                                                                                                                       |
|:--------------------------------|:---------|:---------------|----:|-------------------:|-----------------------:|------------------------:|---------------------:|-------------------------:|-----------------------------:|:--------------|:------------|:---------------------|----------:|:----------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| phi4_14b_bf16                   | ok       | full           | 560 |           0.914286 |                   0.87 |                0.914286 |                    0 |                        0 |                     0.301786 | True          | True        | False                | 203.401   | nan                                                                                                                                                                         |
| deepseek_coder_v2_lite_16b_bf16 | error    | full           |   0 |           0        |                   0    |                0        |                    0 |                        0 |                     1        | False         | False       | False                |   3.36236 | ImportError: cannot import name 'is_torch_fx_available' from 'transformers.utils.import_utils' (/usr/local/lib/python3.12/site-packages/transformers/utils/import_utils.py) |
| mistral_small_24b_bf16          | ok       | full           | 560 |           0.9125   |                   0.87 |                0.9125   |                    0 |                        0 |                     0.316071 | True          | True        | False                | 297.279   | nan                                                                                                                                                                         |

## Interpretation Rule

A smoke-screen pass is not sufficient for mechanistic analysis. It only nominates a candidate for the full frozen behavioral gate. Probes and patching remain invalid until a full gate pass is observed.
