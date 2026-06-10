# Behavior Screen: arithmetic_update_screen_mlx

## Frozen Task

`arithmetic_update_small`: `x = a; x = x + b; print(x)`, with nonzero operands and `a + b <= 9`.

## Frozen Gate

- Overall accuracy >= 0.75
- Every held-out split accuracy >= 0.7
- Computed-output rate beats stale/operand shortcuts by >= 0.5
- Max predicted-letter share <= 0.55

## Results

| candidate_name                        | status   | screen_scope   |   n |   accuracy_overall |   min_heldout_accuracy |   pred_eq_computed_rate |   pred_eq_stale_rate |   pred_eq_operand_b_rate |   max_predicted_letter_share | screen_pass   | gate_pass   | full_gate_required   |   seconds | error   |
|:--------------------------------------|:---------|:---------------|----:|-------------------:|-----------------------:|------------------------:|---------------------:|-------------------------:|-----------------------------:|:--------------|:------------|:---------------------|----------:|:--------|
| qwen25_coder_7b_instruct_4bit_mlx     | ok       | smoke          | 100 |               0.78 |                   0.7  |                    0.78 |                    0 |                        0 |                         0.37 | True          | False       | True                 |   110.923 |         |
| qwen3_coder_30b_a3b_instruct_4bit_mlx | ok       | smoke          | 100 |               0.93 |                   0.85 |                    0.93 |                    0 |                        0 |                         0.29 | True          | False       | True                 |   166.05  |         |

## Interpretation Rule

A smoke-screen pass is not sufficient for mechanistic analysis. It only nominates a candidate for the full frozen behavioral gate. Probes and patching remain invalid until a full gate pass is observed.
