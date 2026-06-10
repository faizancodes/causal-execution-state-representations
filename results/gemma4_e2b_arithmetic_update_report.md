# CESR Run Report: gemma4_e2b_arithmetic_update

Model: `google/gemma-4-E2B-it`

## Behavioral Summary

| task_family             | split         |   n |   accuracy |   accuracy_ci_low |   accuracy_ci_high |   mean_margin |   mean_correct_logprob |
|:------------------------|:--------------|----:|-----------:|------------------:|-------------------:|--------------:|-----------------------:|
| arithmetic_update_small | test_format   |  61 |   0.344262 |          0.229508 |           0.459016 |     -0.887679 |               -1.93046 |
| arithmetic_update_small | test_random   |  62 |   0.225806 |          0.129032 |           0.33871  |     -1.5916   |               -2.5696  |
| arithmetic_update_small | test_template |  67 |   0.253731 |          0.149254 |           0.358209 |     -1.9352   |               -2.75622 |
| arithmetic_update_small | test_var      |  65 |   0.230769 |          0.123077 |           0.338462 |     -1.77108  |               -2.77235 |
| arithmetic_update_small | train_random  | 105 |   0.247619 |          0.161905 |           0.333333 |     -1.71693  |               -2.53955 |

## Probe Summary

Probe results were not found.

## Patching Summary

Patching results were not found.

## Figures


## Audit Notes

- Positive causal claims require behavior above chance, state probe generalization, and localized patching rescue that survives answer-letter and state-vs-answer controls.
- Runs on fallback models validate the method but are not evidence about Gemma 4.
- Low or negative patching rescue after successful probes is a decodable-but-not-causal result only after token-position, answer-choice, and final-position patching sanity checks pass.
