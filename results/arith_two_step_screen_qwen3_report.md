# Behavior Screen: arith_two_step_screen_qwen3

## Frozen Task

`arithmetic_update_small`: `x = a; x = x + b; print(x)`, with nonzero operands and `a + b <= 9`.

## Frozen Gate

- Overall accuracy >= 0.75
- Every held-out split accuracy >= 0.7
- Computed-output rate beats stale/operand shortcuts by >= 0.5
- Max predicted-letter share <= 0.55

## Results

| candidate_name                                 | status   | screen_scope   |   n |   accuracy_overall |   min_heldout_accuracy |   pred_eq_computed_rate |   pred_eq_stale_rate |   pred_eq_operand_b_rate |   max_predicted_letter_share | screen_pass   | gate_pass   | full_gate_required   |   seconds | error   |
|:-----------------------------------------------|:---------|:---------------|----:|-------------------:|-----------------------:|------------------------:|---------------------:|-------------------------:|-----------------------------:|:--------------|:------------|:---------------------|----------:|:--------|
| qwen3_coder_30b_a3b_instruct_transformers_bf16 | ok       | full           | 560 |           0.846429 |                   0.73 |                0.846429 |           0.00535714 |                        0 |                     0.328571 | True          | True        | False                |   236.714 |         |

## Interpretation Rule

A smoke-screen pass is not sufficient for mechanistic analysis. It only nominates a candidate for the full frozen behavioral gate. Probes and patching remain invalid until a full gate pass is observed.
