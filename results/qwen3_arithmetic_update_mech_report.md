# Qwen3 Arithmetic-Update Mechanistic Results
Model: `Qwen/Qwen3-Coder-30B-A3B-Instruct` (BF16, Transformers, A100-80GB via Modal).
Task: `x = a; x = x + b; print(x)` — the final value `a + b` is never visible in the prompt.

Patching pairs: 60 used, 60 with valid logit-difference denominators, 0 skipped cells (token position mismatch).

## Best probe per target x position (mean over 4 held-out splits)
| target              | position     |   layer |   mean_accuracy |   min_accuracy |   mean_majority |   mean_shuffled |   mean_random_act |   n_eval_splits |
|:--------------------|:-------------|--------:|----------------:|---------------:|----------------:|----------------:|------------------:|----------------:|
| target_final_output | after_line_1 |       5 |        0.42732  |       0.384615 |        0.372891 |       0.304355  |          0.376737 |               4 |
| target_final_output | after_line_2 |      40 |        0.772442 |       0.402985 |        0.372891 |       0.240291  |          0.376737 |               4 |
| target_final_output | after_print  |      35 |        0.695118 |       0.523077 |        0.372891 |       0.238986  |          0.376737 |               4 |
| target_final_output | answer       |      47 |        0.82859  |       0.746269 |        0.372891 |       0.264408  |          0.376737 |               4 |
| target_x            | after_line_1 |       0 |        1        |       1        |        0.11405  |       0.0684389 |          0.121062 |               4 |
| target_x            | after_line_2 |      40 |        0.772442 |       0.402985 |        0.372891 |       0.240291  |          0.376737 |               4 |
| target_x            | after_print  |      35 |        0.695118 |       0.523077 |        0.372891 |       0.238986  |          0.376737 |               4 |
| target_x            | answer       |      47 |        0.82859  |       0.746269 |        0.372891 |       0.264408  |          0.376737 |               4 |

## Probe decodability, key targets, all sites
| target              | position     |   layer |   mean_accuracy |   min_accuracy |   mean_majority |   mean_shuffled |   mean_random_act |   n_eval_splits |
|:--------------------|:-------------|--------:|----------------:|---------------:|----------------:|----------------:|------------------:|----------------:|
| target_final_output | after_line_1 |       0 |        0.392195 |       0.307692 |        0.372891 |       0.303245  |          0.376737 |               4 |
| target_final_output | after_line_1 |       5 |        0.42732  |       0.384615 |        0.372891 |       0.304355  |          0.376737 |               4 |
| target_final_output | after_line_1 |      10 |        0.387947 |       0.323077 |        0.372891 |       0.354695  |          0.376737 |               4 |
| target_final_output | after_line_1 |      15 |        0.384918 |       0.292308 |        0.372891 |       0.271869  |          0.376737 |               4 |
| target_final_output | after_line_1 |      20 |        0.353469 |       0.153846 |        0.372891 |       0.284004  |          0.376737 |               4 |
| target_final_output | after_line_1 |      25 |        0.376102 |       0.307692 |        0.372891 |       0.312727  |          0.376737 |               4 |
| target_final_output | after_line_1 |      30 |        0.337963 |       0.246154 |        0.372891 |       0.308634  |          0.376737 |               4 |
| target_final_output | after_line_1 |      35 |        0.401601 |       0.276923 |        0.372891 |       0.330587  |          0.376737 |               4 |
| target_final_output | after_line_1 |      40 |        0.401065 |       0.276923 |        0.372891 |       0.249804  |          0.376737 |               4 |
| target_final_output | after_line_1 |      45 |        0.38067  |       0.307692 |        0.372891 |       0.281845  |          0.376737 |               4 |
| target_final_output | after_line_1 |      47 |        0.349176 |       0.245902 |        0.372891 |       0.242714  |          0.376737 |               4 |
| target_final_output | after_line_2 |       0 |        0.387997 |       0.19403  |        0.372891 |       0.169072  |          0.376737 |               4 |
| target_final_output | after_line_2 |       5 |        0.679522 |       0.149254 |        0.372891 |       0.254666  |          0.376737 |               4 |
| target_final_output | after_line_2 |      10 |        0.694907 |       0.462687 |        0.372891 |       0.296043  |          0.376737 |               4 |
| target_final_output | after_line_2 |      15 |        0.699555 |       0.208955 |        0.372891 |       0.240508  |          0.376737 |               4 |
| target_final_output | after_line_2 |      20 |        0.698148 |       0.253731 |        0.372891 |       0.263359  |          0.376737 |               4 |
| target_final_output | after_line_2 |      25 |        0.736068 |       0.38806  |        0.372891 |       0.205858  |          0.376737 |               4 |
| target_final_output | after_line_2 |      30 |        0.711323 |       0.179104 |        0.372891 |       0.290791  |          0.376737 |               4 |
| target_final_output | after_line_2 |      35 |        0.754951 |       0.19403  |        0.372891 |       0.245033  |          0.376737 |               4 |
| target_final_output | after_line_2 |      40 |        0.772442 |       0.402985 |        0.372891 |       0.240291  |          0.376737 |               4 |
| target_final_output | after_line_2 |      45 |        0.723401 |       0.38806  |        0.372891 |       0.261555  |          0.376737 |               4 |
| target_final_output | after_line_2 |      47 |        0.717845 |       0.298507 |        0.372891 |       0.12587   |          0.376737 |               4 |
| target_final_output | after_print  |       0 |        0.338484 |       0.179104 |        0.372891 |       0.174171  |          0.376737 |               4 |
| target_final_output | after_print  |       5 |        0.489529 |       0.338462 |        0.372891 |       0.228906  |          0.376737 |               4 |
| target_final_output | after_print  |      10 |        0.539054 |       0.373134 |        0.372891 |       0.164989  |          0.376737 |               4 |
| target_final_output | after_print  |      15 |        0.622745 |       0.41791  |        0.372891 |       0.182352  |          0.376737 |               4 |
| target_final_output | after_print  |      20 |        0.594605 |       0.38806  |        0.372891 |       0.214187  |          0.376737 |               4 |
| target_final_output | after_print  |      25 |        0.534049 |       0.358209 |        0.372891 |       0.241933  |          0.376737 |               4 |
| target_final_output | after_print  |      30 |        0.672916 |       0.492537 |        0.372891 |       0.208297  |          0.376737 |               4 |
| target_final_output | after_print  |      35 |        0.695118 |       0.523077 |        0.372891 |       0.238986  |          0.376737 |               4 |
| target_final_output | after_print  |      40 |        0.620178 |       0.298507 |        0.372891 |       0.158863  |          0.376737 |               4 |
| target_final_output | after_print  |      45 |        0.523435 |       0.253731 |        0.372891 |       0.211952  |          0.376737 |               4 |
| target_final_output | after_print  |      47 |        0.559081 |       0.283582 |        0.372891 |       0.197027  |          0.376737 |               4 |
| target_final_output | answer       |       0 |        0.326501 |       0.180328 |        0.372891 |       0.244165  |          0.376737 |               4 |
| target_final_output | answer       |       5 |        0.440342 |       0.338462 |        0.372891 |       0.240567  |          0.376737 |               4 |
| target_final_output | answer       |      10 |        0.384649 |       0.323077 |        0.372891 |       0.16943   |          0.376737 |               4 |
| target_final_output | answer       |      15 |        0.384228 |       0.338462 |        0.372891 |       0.194086  |          0.376737 |               4 |
| target_final_output | answer       |      20 |        0.407425 |       0.377049 |        0.372891 |       0.234388  |          0.376737 |               4 |
| target_final_output | answer       |      25 |        0.416378 |       0.369231 |        0.372891 |       0.248425  |          0.376737 |               4 |
| target_final_output | answer       |      30 |        0.413297 |       0.358209 |        0.372891 |       0.295019  |          0.376737 |               4 |
| target_final_output | answer       |      35 |        0.439832 |       0.4      |        0.372891 |       0.285667  |          0.376737 |               4 |
| target_final_output | answer       |      40 |        0.727334 |       0.641791 |        0.372891 |       0.267334  |          0.376737 |               4 |
| target_final_output | answer       |      45 |        0.80862  |       0.761194 |        0.372891 |       0.271596  |          0.376737 |               4 |
| target_final_output | answer       |      47 |        0.82859  |       0.746269 |        0.372891 |       0.264408  |          0.376737 |               4 |
| target_x            | after_line_1 |       0 |        1        |       1        |        0.11405  |       0.0684389 |          0.121062 |               4 |
| target_x            | after_line_1 |       5 |        1        |       1        |        0.11405  |       0.0837348 |          0.121062 |               4 |
| target_x            | after_line_1 |      10 |        1        |       1        |        0.11405  |       0.0879866 |          0.121062 |               4 |
| target_x            | after_line_1 |      15 |        1        |       1        |        0.11405  |       0.117206  |          0.121062 |               4 |
| target_x            | after_line_1 |      20 |        1        |       1        |        0.11405  |       0.118161  |          0.121062 |               4 |
| target_x            | after_line_1 |      25 |        1        |       1        |        0.11405  |       0.153769  |          0.121062 |               4 |
| target_x            | after_line_1 |      30 |        1        |       1        |        0.11405  |       0.114445  |          0.121062 |               4 |
| target_x            | after_line_1 |      35 |        0.996154 |       0.984615 |        0.11405  |       0.120048  |          0.121062 |               4 |
| target_x            | after_line_1 |      40 |        1        |       1        |        0.11405  |       0.136482  |          0.121062 |               4 |
| target_x            | after_line_1 |      45 |        1        |       1        |        0.11405  |       0.170276  |          0.121062 |               4 |
| target_x            | after_line_1 |      47 |        1        |       1        |        0.11405  |       0.147314  |          0.121062 |               4 |
| target_x            | after_line_2 |       0 |        0.387997 |       0.19403  |        0.372891 |       0.169072  |          0.376737 |               4 |
| target_x            | after_line_2 |       5 |        0.679522 |       0.149254 |        0.372891 |       0.254666  |          0.376737 |               4 |
| target_x            | after_line_2 |      10 |        0.694907 |       0.462687 |        0.372891 |       0.296043  |          0.376737 |               4 |
| target_x            | after_line_2 |      15 |        0.699555 |       0.208955 |        0.372891 |       0.240508  |          0.376737 |               4 |
| target_x            | after_line_2 |      20 |        0.698148 |       0.253731 |        0.372891 |       0.263359  |          0.376737 |               4 |
| target_x            | after_line_2 |      25 |        0.736068 |       0.38806  |        0.372891 |       0.205858  |          0.376737 |               4 |
| target_x            | after_line_2 |      30 |        0.711323 |       0.179104 |        0.372891 |       0.290791  |          0.376737 |               4 |
| target_x            | after_line_2 |      35 |        0.754951 |       0.19403  |        0.372891 |       0.245033  |          0.376737 |               4 |
| target_x            | after_line_2 |      40 |        0.772442 |       0.402985 |        0.372891 |       0.240291  |          0.376737 |               4 |
| target_x            | after_line_2 |      45 |        0.723401 |       0.38806  |        0.372891 |       0.261555  |          0.376737 |               4 |
| target_x            | after_line_2 |      47 |        0.717845 |       0.298507 |        0.372891 |       0.12587   |          0.376737 |               4 |
| target_x            | after_print  |       0 |        0.338484 |       0.179104 |        0.372891 |       0.174171  |          0.376737 |               4 |
| target_x            | after_print  |       5 |        0.489529 |       0.338462 |        0.372891 |       0.228906  |          0.376737 |               4 |
| target_x            | after_print  |      10 |        0.539054 |       0.373134 |        0.372891 |       0.164989  |          0.376737 |               4 |
| target_x            | after_print  |      15 |        0.622745 |       0.41791  |        0.372891 |       0.182352  |          0.376737 |               4 |
| target_x            | after_print  |      20 |        0.594605 |       0.38806  |        0.372891 |       0.214187  |          0.376737 |               4 |
| target_x            | after_print  |      25 |        0.534049 |       0.358209 |        0.372891 |       0.241933  |          0.376737 |               4 |
| target_x            | after_print  |      30 |        0.672916 |       0.492537 |        0.372891 |       0.208297  |          0.376737 |               4 |
| target_x            | after_print  |      35 |        0.695118 |       0.523077 |        0.372891 |       0.238986  |          0.376737 |               4 |
| target_x            | after_print  |      40 |        0.620178 |       0.298507 |        0.372891 |       0.158863  |          0.376737 |               4 |
| target_x            | after_print  |      45 |        0.523435 |       0.253731 |        0.372891 |       0.211952  |          0.376737 |               4 |
| target_x            | after_print  |      47 |        0.559081 |       0.283582 |        0.372891 |       0.197027  |          0.376737 |               4 |
| target_x            | answer       |       0 |        0.326501 |       0.180328 |        0.372891 |       0.244165  |          0.376737 |               4 |
| target_x            | answer       |       5 |        0.440342 |       0.338462 |        0.372891 |       0.240567  |          0.376737 |               4 |
| target_x            | answer       |      10 |        0.384649 |       0.323077 |        0.372891 |       0.16943   |          0.376737 |               4 |
| target_x            | answer       |      15 |        0.384228 |       0.338462 |        0.372891 |       0.194086  |          0.376737 |               4 |
| target_x            | answer       |      20 |        0.407425 |       0.377049 |        0.372891 |       0.234388  |          0.376737 |               4 |
| target_x            | answer       |      25 |        0.416378 |       0.369231 |        0.372891 |       0.248425  |          0.376737 |               4 |
| target_x            | answer       |      30 |        0.413297 |       0.358209 |        0.372891 |       0.295019  |          0.376737 |               4 |
| target_x            | answer       |      35 |        0.439832 |       0.4      |        0.372891 |       0.285667  |          0.376737 |               4 |
| target_x            | answer       |      40 |        0.727334 |       0.641791 |        0.372891 |       0.267334  |          0.376737 |               4 |
| target_x            | answer       |      45 |        0.80862  |       0.761194 |        0.372891 |       0.271596  |          0.376737 |               4 |
| target_x            | answer       |      47 |        0.82859  |       0.746269 |        0.372891 |       0.264408  |          0.376737 |               4 |

## Residual patching (main, 60 pairs)
| position     |   layer |   n |   mean_rescue |   median_rescue |   patched_eq_clean_rate |
|:-------------|--------:|----:|--------------:|----------------:|------------------------:|
| after_line_1 |       0 |  60 |   0           |     0           |               0.0666667 |
| after_line_1 |       5 |  60 |  -0.000872491 |     0           |               0.05      |
| after_line_1 |      10 |  60 |  -0.00110532  |     0           |               0.05      |
| after_line_1 |      15 |  60 |   0.000578978 |     0.00138904  |               0.05      |
| after_line_1 |      20 |  60 |  -0.00315621  |    -0.00296318  |               0.05      |
| after_line_1 |      25 |  60 |   0.00239226  |    -0.00105027  |               0.05      |
| after_line_1 |      30 |  60 |  -0.000105853 |     0.000276315 |               0.05      |
| after_line_1 |      35 |  60 |   4.20472e-05 |     0.00119019  |               0.05      |
| after_line_1 |      40 |  60 |   0.000190522 |     0.000645432 |               0.0666667 |
| after_line_1 |      45 |  60 |   0.000310873 |     0           |               0.0666667 |
| after_line_1 |      47 |  60 |   0           |     0           |               0.0666667 |
| after_line_2 |       0 |  60 |   1.00182     |     0.999798    |               0.966667  |
| after_line_2 |       5 |  60 |   0.990925    |     0.993156    |               0.966667  |
| after_line_2 |      10 |  60 |   0.981928    |     0.984231    |               0.983333  |
| after_line_2 |      15 |  60 |   0.939584    |     0.964883    |               0.933333  |
| after_line_2 |      20 |  60 |   0.918369    |     0.948435    |               0.933333  |
| after_line_2 |      25 |  60 |   0.87625     |     0.939862    |               0.866667  |
| after_line_2 |      30 |  60 |   0.0376789   |     0.0184205   |               0.05      |
| after_line_2 |      35 |  60 |   0.000612552 |     0.00154114  |               0.05      |
| after_line_2 |      40 |  60 |   0.000259847 |     0           |               0.0666667 |
| after_line_2 |      45 |  60 |  -0.000346719 |     0           |               0.0666667 |
| after_line_2 |      47 |  60 |   0           |     0           |               0.0666667 |
| after_print  |       0 |  60 |   0.00206924  |     0.00216936  |               0.05      |
| after_print  |       5 |  60 |   0.00408238  |     0.000659902 |               0.05      |
| after_print  |      10 |  60 |   0.00116307  |    -0.000437496 |               0.05      |
| after_print  |      15 |  60 |   0.00721842  |     0.00217013  |               0.0666667 |
| after_print  |      20 |  60 |   0.00521041  |     0.000828726 |               0.05      |
| after_print  |      25 |  60 |   0.00355652  |     0.00145122  |               0.05      |
| after_print  |      30 |  60 |   0.00378308  |     0.00128783  |               0.05      |
| after_print  |      35 |  60 |  -0.00136474  |    -0.000601056 |               0.05      |
| after_print  |      40 |  60 |  -6.32498e-05 |    -0.000308518 |               0.0666667 |
| after_print  |      45 |  60 |  -0.000130835 |     0           |               0.0666667 |
| after_print  |      47 |  60 |   0           |     0           |               0.0666667 |
| answer       |       0 |  60 |   0.00193129  |     0.000340803 |               0.05      |
| answer       |       5 |  60 |   0.00271855  |     0.00189672  |               0.05      |
| answer       |      10 |  60 |   0.00184418  |    -0.000312989 |               0.05      |
| answer       |      15 |  60 |   0.00105428  |     0.00100729  |               0.05      |
| answer       |      20 |  60 |   0.000296937 |    -0.00015107  |               0.05      |
| answer       |      25 |  60 |   0.00015324  |    -0.00117051  |               0.05      |
| answer       |      30 |  60 |   0.000374582 |    -0.00199652  |               0.05      |
| answer       |      35 |  60 |   0.0162124   |     0.00564118  |               0.05      |
| answer       |      40 |  60 |   0.369862    |     0.283779    |               0.35      |
| answer       |      45 |  60 |   0.894801    |     0.893823    |               0.966667  |
| answer       |      47 |  60 |   0.93518     |     0.937483    |               0.966667  |

## Residual patching (specificity control, 30 pairs, + after_instruction)
| position          |   layer |   n |   mean_rescue |   median_rescue |   patched_eq_clean_rate |
|:------------------|--------:|----:|--------------:|----------------:|------------------------:|
| after_instruction |       0 |  30 |   0           |     0           |               0.0666667 |
| after_instruction |       5 |  30 |   0.00095285  |     0           |               0.0666667 |
| after_instruction |      10 |  30 |  -0.00364681  |    -0.00295208  |               0.0333333 |
| after_instruction |      15 |  30 |   0.00161366  |     0.00129822  |               0.0333333 |
| after_instruction |      20 |  30 |   0.00267563  |     0.00462571  |               0.0333333 |
| after_instruction |      25 |  30 |   0.00162387  |     0.000815661 |               0.0333333 |
| after_instruction |      30 |  30 |  -0.000548199 |     0.00376722  |               0.0333333 |
| after_instruction |      35 |  30 |   0.00263284  |     0.000652879 |               0.0333333 |
| after_instruction |      40 |  30 |   0.00107069  |     0.000169348 |               0.0666667 |
| after_instruction |      45 |  30 |  -8.55321e-05 |     0           |               0.0666667 |
| after_instruction |      47 |  30 |   0           |     0           |               0.0666667 |
| after_line_1      |       0 |  30 |   0           |     0           |               0.0666667 |
| after_line_1      |       5 |  30 |   0.0023997   |     0           |               0.0333333 |
| after_line_1      |      10 |  30 |  -0.00133347  |    -0.00199577  |               0.0333333 |
| after_line_1      |      15 |  30 |  -0.000507159 |     0.00138904  |               0.0333333 |
| after_line_1      |      20 |  30 |  -0.0052089   |    -0.00384838  |               0.0333333 |
| after_line_1      |      25 |  30 |   0.00426378  |     9.05797e-05 |               0.0333333 |
| after_line_1      |      30 |  30 |  -0.0016845   |     0.000336099 |               0.0333333 |
| after_line_1      |      35 |  30 |  -0.00142637  |     0.000244698 |               0.0333333 |
| after_line_1      |      40 |  30 |  -0.000383978 |     3.24839e-05 |               0.0666667 |
| after_line_1      |      45 |  30 |  -0.000159514 |     0           |               0.0666667 |
| after_line_1      |      47 |  30 |   0           |     0           |               0.0666667 |
| after_line_2      |       0 |  30 |   1.00047     |     1.00077     |               1         |
| after_line_2      |       5 |  30 |   0.999401    |     0.996315    |               1         |
| after_line_2      |      10 |  30 |   0.985047    |     0.985428    |               1         |
| after_line_2      |      15 |  30 |   0.946176    |     0.968491    |               1         |
| after_line_2      |      20 |  30 |   0.93221     |     0.96002     |               1         |
| after_line_2      |      25 |  30 |   0.894396    |     0.953231    |               0.933333  |
| after_line_2      |      30 |  30 |   0.0379403   |     0.030231    |               0.0333333 |
| after_line_2      |      35 |  30 |   0.00163993  |     0.00253775  |               0.0333333 |
| after_line_2      |      40 |  30 |   0.00137867  |     0           |               0.0666667 |
| after_line_2      |      45 |  30 |  -0.000250389 |     0           |               0.0666667 |
| after_line_2      |      47 |  30 |   0           |     0           |               0.0666667 |
| after_print       |       0 |  30 |   0.00299478  |     0.0030055   |               0.0333333 |
| after_print       |       5 |  30 |   0.00161064  |     0.000659902 |               0.0333333 |
| after_print       |      10 |  30 |   0.00232613  |     0.00103064  |               0.0333333 |
| after_print       |      15 |  30 |   0.00229081  |     0.00217013  |               0.0666667 |
| after_print       |      20 |  30 |   0.00237715  |     0.00303716  |               0.0333333 |
| after_print       |      25 |  30 |   0.00374219  |     0.00126405  |               0.0333333 |
| after_print       |      30 |  30 |   0.00191896  |     0.00125451  |               0.0333333 |
| after_print       |      35 |  30 |  -0.000258978 |     0.000521123 |               0.0333333 |
| after_print       |      40 |  30 |   0.000504684 |    -0.000215843 |               0.0666667 |
| after_print       |      45 |  30 |  -6.5896e-06  |     0           |               0.0666667 |
| after_print       |      47 |  30 |   0           |     0           |               0.0666667 |
| answer            |       0 |  30 |   0.00586308  |     0.00243562  |               0.0333333 |
| answer            |       5 |  30 |   0.00135975  |     0.0031082   |               0.0333333 |
| answer            |      10 |  30 |   0.00166494  |    -0.0013737   |               0.0333333 |
| answer            |      15 |  30 |   0.00213595  |     0.00136562  |               0.0333333 |
| answer            |      20 |  30 |  -0.000170029 |    -0.000321016 |               0.0333333 |
| answer            |      25 |  30 |  -0.000859449 |    -0.000682812 |               0.0333333 |
| answer            |      30 |  30 |  -0.00390445  |    -0.00348551  |               0.0333333 |
| answer            |      35 |  30 |   0.0140865   |     0.00445347  |               0.0333333 |
| answer            |      40 |  30 |   0.431988    |     0.512964    |               0.5       |
| answer            |      45 |  30 |   0.888776    |     0.886458    |               1         |
| answer            |      47 |  30 |   0.942861    |     0.943417    |               1         |

## Pre-registered signature checks
- after_line_1 max median rescue ~ 0 (stale state not causal for answer): **0.001** (expected low)
- after_line_2 max median rescue > 0 (computed state causal): **1.000** (expected high)
- after_print max median rescue: **0.002** (expected info)
- answer max median rescue (late readout): **0.937** (expected high)
- control: after_instruction max median rescue ~ 0: **0.005** (expected low)
- control: after_line_1 max median rescue ~ 0: **0.001** (expected low)
- control: after_line_2 max median rescue > 0: **1.001** (expected high)

## Letter-vs-value dissociation (answer-artifact control, observational)

Best probe accuracy across layers/splits:

| position | correct-letter probe | final-value probe |
|---|---:|---:|
| after_line_1 | 0.361 | 0.516 |
| after_line_2 | 0.388 | 0.968 |
| after_print | 0.369 | 0.869 |
| answer | 1.000 | 0.877 |

The answer letter is near baseline at all program positions and only becomes decodable at the answer token, while the computed value is decodable from the update line onward. The update-line state is a value representation, not an answer-option mapping.

## Provenance

- Behavior gates: standalone Modal A100-80GB run and CESR `screen-behavior` parity run, both `gate_pass=True` with identical accuracy (0.973214 overall, 0.97 min held-out).
- GPU steps ran via `jobs/modal_qwen3_mech.py` (frozen CLI, unchanged); probes ran locally.
- Deviation from the Gemma control design: the specificity control used the full `every_5` layer grid rather than a post-hoc layer list.
