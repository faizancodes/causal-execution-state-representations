# Qwen3 Patchable Arithmetic-Update Gate

Frozen task: `x = a; x = x + b; print(x)`, nonzero operands, `a + b <= 9`.

The `logit` row is the patching-compatible gate. The `generation` row is a parity check against the prior MLX behavior run.

| mode       |   n |   total_n | screen_scope   |   seconds |   accuracy_overall |   min_heldout_accuracy |   pred_eq_computed_rate |   pred_eq_stale_rate |   pred_eq_operand_b_rate |   max_predicted_letter_share | screen_pass   | gate_pass   |   accuracy_test_format |   accuracy_test_random |   accuracy_test_template |   accuracy_test_var |   accuracy_train_random |
|:-----------|----:|----------:|:---------------|----------:|-------------------:|-----------------------:|------------------------:|---------------------:|-------------------------:|-----------------------------:|:--------------|:------------|-----------------------:|-----------------------:|-------------------------:|--------------------:|------------------------:|
| logit      | 560 |       560 | full           |   158.561 |           0.973214 |                   0.97 |                0.973214 |           0          |                        0 |                     0.289286 | True          | True        |                   0.99 |                   0.97 |                     0.97 |                0.98 |                  0.9625 |
| generation | 560 |       560 | full           |   294.665 |           0.964286 |                   0.94 |                0.964286 |           0.00178571 |                        0 |                     0.296429 | True          | True        |                   0.99 |                   0.94 |                     0.95 |                0.98 |                  0.9625 |
