# Behavior Screen: arithmetic_update_screen_local

## Frozen Task

`arithmetic_update_small`: `x = a; x = x + b; print(x)`, with nonzero operands and `a + b <= 9`.

## Frozen Gate

- Overall accuracy >= 0.75
- Every held-out split accuracy >= 0.7
- Computed-output rate beats stale/operand shortcuts by >= 0.5
- Max predicted-letter share <= 0.55

## Results

| candidate_name               | status   | screen_scope   |   n |   accuracy_overall |   min_heldout_accuracy |   pred_eq_computed_rate |   pred_eq_stale_rate |   pred_eq_operand_b_rate |   max_predicted_letter_share | screen_pass   | gate_pass   | full_gate_required   |   seconds | error                                                                                                                          |
|:-----------------------------|:---------|:---------------|----:|-------------------:|-----------------------:|------------------------:|---------------------:|-------------------------:|-----------------------------:|:--------------|:------------|:---------------------|----------:|:-------------------------------------------------------------------------------------------------------------------------------|
| qwen25_coder_1_5b_instruct   | ok       | smoke          | 100 |               0.55 |                   0.35 |                    0.55 |                 0.04 |                     0.04 |                         0.37 | False         | False       | False                | 16.3892   |                                                                                                                                |
| deepseek_coder_1_3b_instruct | error    | smoke          |   0 |               0    |                   0    |                    0    |                 0    |                     0    |                         1    | False         | False       | False                |  0.373991 | OSError: deepseek-ai/deepseek-coder-1.3b-instruct does not appear to have a file named pytorch_model.bin or model.safetensors. |

## Interpretation Rule

A smoke-screen pass is not sufficient for mechanistic analysis. It only nominates a candidate for the full frozen behavioral gate. Probes and patching remain invalid until a full gate pass is observed.
