# Patching uncertainty summary (bootstrap 95% CIs, Wilcoxon paired tests)

## Baseline validity (ld_clean vs ld_corrupt per task)

| task                |   n_pairs |   median_ld_clean |   median_ld_corrupt |   wilcoxon_stat |   wilcoxon_p |
|:--------------------|----------:|------------------:|--------------------:|----------------:|-------------:|
| depth1_arith_update |        60 |           10.3745 |           -10.0778  |               0 |  1.62956e-11 |
| depth1_control      |        30 |           11.3789 |            -9.57898 |               0 |  1.86265e-09 |
| depth2_two_step     |        57 |            5.0625 |            -6.78125 |               5 |  6.70937e-11 |
| depth2_control      |        28 |            4.625  |            -5.0625  |               5 |  7.45058e-08 |

## Headline sites

| task                | position     |   layer |   n_pairs |   median_rescue |   median_ci_lo |   median_ci_hi |   wilcoxon_patched_vs_corrupt_p |
|:--------------------|:-------------|--------:|----------:|----------------:|---------------:|---------------:|--------------------------------:|
| depth1_arith_update | after_line_2 |       0 |        60 |          0.9998 |         0.9961 |         1.0023 |                          0      |
| depth1_arith_update | after_line_2 |      25 |        60 |          0.9399 |         0.8954 |         0.9634 |                          0      |
| depth1_arith_update | after_line_2 |      30 |        60 |          0.0184 |         0.0073 |         0.0327 |                          0      |
| depth1_arith_update | answer       |      47 |        60 |          0.9375 |         0.9252 |         0.943  |                          0      |
| depth2_two_step     | after_line_1 |       0 |        57 |          0.9983 |         0.9827 |         1.0157 |                          0      |
| depth2_two_step     | after_line_2 |      20 |        57 |          0.12   |         0.0351 |         0.1928 |                          0.0004 |
| depth2_two_step     | answer       |      47 |        57 |          0.9368 |         0.91   |         0.949  |                          0      |

Full table: `results/tables/qwen3_patching_stats.csv`.
