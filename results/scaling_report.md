# Scaling analysis: bypass vs model size

Depth-2 addition task, same frozen dataset/pairs/protocol for every model.

| model                 |   params_b | family          |   probe_x_line2 |   probe_final_line2 |   rescue_line1 |   rescue_line2 |   rescue_answer |   span_line2 |   span_line3 |
|:----------------------|-----------:|:----------------|----------------:|--------------------:|---------------:|---------------:|----------------:|-------------:|-------------:|
| Qwen3-4B              |        4   | Qwen3 dense     |           0.696 |               0.524 |          1.01  |          0.046 |           0.985 |        0.12  |        0.054 |
| Qwen3-8B              |        8.2 | Qwen3 dense     |           0.768 |               0.537 |          1.003 |          0.012 |           0.926 |        0.109 |        0.034 |
| Qwen3-14B             |       14.8 | Qwen3 dense     |           0.814 |               0.579 |          1     |          0.037 |           0.922 |        0.11  |        0.022 |
| Qwen3-32B             |       32.8 | Qwen3 dense     |           0.851 |               0.567 |          1     |          0.111 |           0.862 |        0.142 |        0.091 |
| Qwen3-Coder-30B (MoE) |       30.5 | Qwen3 MoE       |           0.845 |               0.567 |          0.998 |          0.12  |           0.937 |        0.243 |        0.024 |
| phi-4 (14B)           |       14.7 | Microsoft dense |           0.803 |               0.547 |          0.995 |          0.045 |           1.171 |        0.051 |        0.016 |

Figure: `results/figures/scaling_rescue_vs_size.png`. Behavior ladder: 1.7B fails the gate (44.5%/41.2%); 4B-32B dense, 30B MoE, and phi-4 pass.
