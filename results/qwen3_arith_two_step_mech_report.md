# Qwen3 Depth-2 Addition (arithmetic_update_two_step) Mechanistic Results
Model: `Qwen/Qwen3-Coder-30B-A3B-Instruct` (BF16, Transformers, A100-80GB via Modal).
Task: `x = a; x = x + b; x = x + c; print(x)`, nonzero operands, a+b+c <= 9. Intermediate a+b never equals final a+b+c (zero state-vs-answer collisions).

Patching pairs: 60 used, 57 valid, 0 skipped cells.

## Best probe per target x position (mean over 4 held-out splits)
| target              | position     |   layer |   mean_accuracy |   mean_majority |   mean_shuffled |
|:--------------------|:-------------|--------:|----------------:|----------------:|----------------:|
| target_final_output | after_line_1 |       5 |        0.510436 |        0.556349 |        0.478104 |
| target_final_output | after_line_2 |      30 |        0.566999 |        0.556349 |        0.450026 |
| target_final_output | after_line_3 |      47 |        0.72352  |        0.556349 |        0.389058 |
| target_final_output | after_print  |      30 |        0.636111 |        0.556349 |        0.297631 |
| target_final_output | answer       |      47 |        0.79255  |        0.556349 |        0.433309 |
| target_x            | after_line_1 |       0 |        1        |        0.147451 |        0.131605 |
| target_x            | after_line_2 |      30 |        0.845472 |        0.351874 |        0.142523 |
| target_x            | after_line_3 |      47 |        0.72352  |        0.556349 |        0.389058 |
| target_x            | after_print  |      30 |        0.636111 |        0.556349 |        0.297631 |
| target_x            | answer       |      47 |        0.79255  |        0.556349 |        0.433309 |

## Probe decodability, key targets, all sites
| target              | position     |   layer |   mean_accuracy |   mean_majority |   mean_shuffled |
|:--------------------|:-------------|--------:|----------------:|----------------:|----------------:|
| target_final_output | after_line_1 |       0 |        0.464275 |        0.556349 |       0.459011  |
| target_final_output | after_line_1 |       5 |        0.510436 |        0.556349 |       0.478104  |
| target_final_output | after_line_1 |      10 |        0.501204 |        0.556349 |       0.419584  |
| target_final_output | after_line_1 |      15 |        0.474029 |        0.556349 |       0.419814  |
| target_final_output | after_line_1 |      20 |        0.45466  |        0.556349 |       0.443785  |
| target_final_output | after_line_1 |      25 |        0.458945 |        0.556349 |       0.420176  |
| target_final_output | after_line_1 |      30 |        0.466173 |        0.556349 |       0.431803  |
| target_final_output | after_line_1 |      35 |        0.47048  |        0.556349 |       0.42262   |
| target_final_output | after_line_1 |      40 |        0.468961 |        0.556349 |       0.418878  |
| target_final_output | after_line_1 |      45 |        0.481629 |        0.556349 |       0.383964  |
| target_final_output | after_line_1 |      47 |        0.494345 |        0.556349 |       0.439079  |
| target_final_output | after_line_2 |       0 |        0.434341 |        0.556349 |       0.230225  |
| target_final_output | after_line_2 |       5 |        0.416891 |        0.556349 |       0.449261  |
| target_final_output | after_line_2 |      10 |        0.559554 |        0.556349 |       0.396725  |
| target_final_output | after_line_2 |      15 |        0.555981 |        0.556349 |       0.347302  |
| target_final_output | after_line_2 |      20 |        0.473108 |        0.556349 |       0.415178  |
| target_final_output | after_line_2 |      25 |        0.525025 |        0.556349 |       0.507512  |
| target_final_output | after_line_2 |      30 |        0.566999 |        0.556349 |       0.450026  |
| target_final_output | after_line_2 |      35 |        0.535977 |        0.556349 |       0.366785  |
| target_final_output | after_line_2 |      40 |        0.556146 |        0.556349 |       0.314153  |
| target_final_output | after_line_2 |      45 |        0.543424 |        0.556349 |       0.425064  |
| target_final_output | after_line_2 |      47 |        0.421188 |        0.556349 |       0.387639  |
| target_final_output | after_line_3 |       0 |        0.360274 |        0.556349 |       0.340076  |
| target_final_output | after_line_3 |       5 |        0.459641 |        0.556349 |       0.491623  |
| target_final_output | after_line_3 |      10 |        0.583255 |        0.556349 |       0.28655   |
| target_final_output | after_line_3 |      15 |        0.672287 |        0.556349 |       0.339013  |
| target_final_output | after_line_3 |      20 |        0.573958 |        0.556349 |       0.346507  |
| target_final_output | after_line_3 |      25 |        0.558273 |        0.556349 |       0.288749  |
| target_final_output | after_line_3 |      30 |        0.65785  |        0.556349 |       0.352386  |
| target_final_output | after_line_3 |      35 |        0.675435 |        0.556349 |       0.308275  |
| target_final_output | after_line_3 |      40 |        0.686448 |        0.556349 |       0.39219   |
| target_final_output | after_line_3 |      45 |        0.711724 |        0.556349 |       0.34745   |
| target_final_output | after_line_3 |      47 |        0.72352  |        0.556349 |       0.389058  |
| target_final_output | after_print  |       0 |        0.526554 |        0.556349 |       0.272152  |
| target_final_output | after_print  |       5 |        0.561355 |        0.556349 |       0.407042  |
| target_final_output | after_print  |      10 |        0.545807 |        0.556349 |       0.292651  |
| target_final_output | after_print  |      15 |        0.585182 |        0.556349 |       0.328992  |
| target_final_output | after_print  |      20 |        0.593768 |        0.556349 |       0.345674  |
| target_final_output | after_print  |      25 |        0.606634 |        0.556349 |       0.245808  |
| target_final_output | after_print  |      30 |        0.636111 |        0.556349 |       0.297631  |
| target_final_output | after_print  |      35 |        0.601181 |        0.556349 |       0.274833  |
| target_final_output | after_print  |      40 |        0.63418  |        0.556349 |       0.457226  |
| target_final_output | after_print  |      45 |        0.572788 |        0.556349 |       0.479141  |
| target_final_output | after_print  |      47 |        0.60975  |        0.556349 |       0.475175  |
| target_final_output | answer       |       0 |        0.413336 |        0.556349 |       0.369111  |
| target_final_output | answer       |       5 |        0.455878 |        0.556349 |       0.432702  |
| target_final_output | answer       |      10 |        0.477974 |        0.556349 |       0.42021   |
| target_final_output | answer       |      15 |        0.476706 |        0.556349 |       0.447504  |
| target_final_output | answer       |      20 |        0.505613 |        0.556349 |       0.437109  |
| target_final_output | answer       |      25 |        0.525738 |        0.556349 |       0.38782   |
| target_final_output | answer       |      30 |        0.498831 |        0.556349 |       0.470664  |
| target_final_output | answer       |      35 |        0.501367 |        0.556349 |       0.408808  |
| target_final_output | answer       |      40 |        0.646976 |        0.556349 |       0.460194  |
| target_final_output | answer       |      45 |        0.706705 |        0.556349 |       0.416111  |
| target_final_output | answer       |      47 |        0.79255  |        0.556349 |       0.433309  |
| target_x            | after_line_1 |       0 |        1        |        0.147451 |       0.131605  |
| target_x            | after_line_1 |       5 |        1        |        0.147451 |       0.0811657 |
| target_x            | after_line_1 |      10 |        1        |        0.147451 |       0.0843926 |
| target_x            | after_line_1 |      15 |        1        |        0.147451 |       0.0632604 |
| target_x            | after_line_1 |      20 |        1        |        0.147451 |       0.0782135 |
| target_x            | after_line_1 |      25 |        1        |        0.147451 |       0.128339  |
| target_x            | after_line_1 |      30 |        1        |        0.147451 |       0.077523  |
| target_x            | after_line_1 |      35 |        0.992308 |        0.147451 |       0.113436  |
| target_x            | after_line_1 |      40 |        1        |        0.147451 |       0.102211  |
| target_x            | after_line_1 |      45 |        1        |        0.147451 |       0.094567  |
| target_x            | after_line_1 |      47 |        1        |        0.147451 |       0.129391  |
| target_x            | after_line_2 |       0 |        0.436233 |        0.351874 |       0.12249   |
| target_x            | after_line_2 |       5 |        0.716794 |        0.351874 |       0.243603  |
| target_x            | after_line_2 |      10 |        0.722505 |        0.351874 |       0.136946  |
| target_x            | after_line_2 |      15 |        0.786654 |        0.351874 |       0.150885  |
| target_x            | after_line_2 |      20 |        0.798516 |        0.351874 |       0.166845  |
| target_x            | after_line_2 |      25 |        0.743051 |        0.351874 |       0.20579   |
| target_x            | after_line_2 |      30 |        0.845472 |        0.351874 |       0.142523  |
| target_x            | after_line_2 |      35 |        0.830962 |        0.351874 |       0.132649  |
| target_x            | after_line_2 |      40 |        0.748227 |        0.351874 |       0.183058  |
| target_x            | after_line_2 |      45 |        0.744006 |        0.351874 |       0.189463  |
| target_x            | after_line_2 |      47 |        0.776633 |        0.351874 |       0.138282  |
| target_x            | after_line_3 |       0 |        0.360274 |        0.556349 |       0.340076  |
| target_x            | after_line_3 |       5 |        0.459641 |        0.556349 |       0.491623  |
| target_x            | after_line_3 |      10 |        0.583255 |        0.556349 |       0.28655   |
| target_x            | after_line_3 |      15 |        0.672287 |        0.556349 |       0.339013  |
| target_x            | after_line_3 |      20 |        0.573958 |        0.556349 |       0.346507  |
| target_x            | after_line_3 |      25 |        0.558273 |        0.556349 |       0.288749  |
| target_x            | after_line_3 |      30 |        0.65785  |        0.556349 |       0.352386  |
| target_x            | after_line_3 |      35 |        0.675435 |        0.556349 |       0.308275  |
| target_x            | after_line_3 |      40 |        0.686448 |        0.556349 |       0.39219   |
| target_x            | after_line_3 |      45 |        0.711724 |        0.556349 |       0.34745   |
| target_x            | after_line_3 |      47 |        0.72352  |        0.556349 |       0.389058  |
| target_x            | after_print  |       0 |        0.526554 |        0.556349 |       0.272152  |
| target_x            | after_print  |       5 |        0.561355 |        0.556349 |       0.407042  |
| target_x            | after_print  |      10 |        0.545807 |        0.556349 |       0.292651  |
| target_x            | after_print  |      15 |        0.585182 |        0.556349 |       0.328992  |
| target_x            | after_print  |      20 |        0.593768 |        0.556349 |       0.345674  |
| target_x            | after_print  |      25 |        0.606634 |        0.556349 |       0.245808  |
| target_x            | after_print  |      30 |        0.636111 |        0.556349 |       0.297631  |
| target_x            | after_print  |      35 |        0.601181 |        0.556349 |       0.274833  |
| target_x            | after_print  |      40 |        0.63418  |        0.556349 |       0.457226  |
| target_x            | after_print  |      45 |        0.572788 |        0.556349 |       0.479141  |
| target_x            | after_print  |      47 |        0.60975  |        0.556349 |       0.475175  |
| target_x            | answer       |       0 |        0.413336 |        0.556349 |       0.369111  |
| target_x            | answer       |       5 |        0.455878 |        0.556349 |       0.432702  |
| target_x            | answer       |      10 |        0.477974 |        0.556349 |       0.42021   |
| target_x            | answer       |      15 |        0.476706 |        0.556349 |       0.447504  |
| target_x            | answer       |      20 |        0.505613 |        0.556349 |       0.437109  |
| target_x            | answer       |      25 |        0.525738 |        0.556349 |       0.38782   |
| target_x            | answer       |      30 |        0.498831 |        0.556349 |       0.470664  |
| target_x            | answer       |      35 |        0.501367 |        0.556349 |       0.408808  |
| target_x            | answer       |      40 |        0.646976 |        0.556349 |       0.460194  |
| target_x            | answer       |      45 |        0.706705 |        0.556349 |       0.416111  |
| target_x            | answer       |      47 |        0.79255  |        0.556349 |       0.433309  |

## Residual patching (main, 60 pairs)
| position     |   layer |   n |   mean_rescue |   median_rescue |   patched_eq_clean_rate |
|:-------------|--------:|----:|--------------:|----------------:|------------------------:|
| after_line_1 |       0 |  57 |   0.994369    |     0.998287    |                0.684211 |
| after_line_1 |       5 |  57 |   0.895615    |     0.989474    |                0.614035 |
| after_line_1 |      10 |  57 |   0.745799    |     0.836493    |                0.561404 |
| after_line_1 |      15 |  57 |   0.456118    |     0.47541     |                0.403509 |
| after_line_1 |      20 |  57 |   0.395431    |     0.496224    |                0.385965 |
| after_line_1 |      25 |  57 |   0.36166     |     0.356882    |                0.315789 |
| after_line_1 |      30 |  57 |   0.042079    |     0.0103806   |                0.175439 |
| after_line_1 |      35 |  57 |   0.00464854  |     0.00464525  |                0.175439 |
| after_line_1 |      40 |  57 |   0.0233372   |     0.00790514  |                0.175439 |
| after_line_1 |      45 |  57 |   0.00560779  |     0           |                0.175439 |
| after_line_1 |      47 |  57 |   0           |     0           |                0.175439 |
| after_line_2 |       0 |  57 |   0.00553505  |     0           |                0.175439 |
| after_line_2 |       5 |  57 |   0.0203564   |     0.00414129  |                0.175439 |
| after_line_2 |      10 |  57 |   0.134633    |     0.0137012   |                0.157895 |
| after_line_2 |      15 |  57 |   0.230177    |     0.0702028   |                0.22807  |
| after_line_2 |      20 |  57 |   0.252299    |     0.12        |                0.263158 |
| after_line_2 |      25 |  57 |   0.290462    |     0.0942029   |                0.22807  |
| after_line_2 |      30 |  57 |   0.0109251   |     0.00430478  |                0.175439 |
| after_line_2 |      35 |  57 |   0.0142107   |     0           |                0.175439 |
| after_line_2 |      40 |  57 |   0.00295528  |     0.000487211 |                0.175439 |
| after_line_2 |      45 |  57 |   0.0043051   |     0           |                0.175439 |
| after_line_2 |      47 |  57 |   0           |     0           |                0.175439 |
| after_line_3 |       0 |  57 |   0.0151351   |    -0.00242365  |                0.157895 |
| after_line_3 |       5 |  57 |   0.0267778   |    -0.00401606  |                0.157895 |
| after_line_3 |      10 |  57 |   0.0153719   |     0.000899281 |                0.157895 |
| after_line_3 |      15 |  57 |   0.0561107   |     0.00269784  |                0.175439 |
| after_line_3 |      20 |  57 |   0.025796    |     0.00850202  |                0.175439 |
| after_line_3 |      25 |  57 |   0.0506988   |    -0.000969462 |                0.175439 |
| after_line_3 |      30 |  57 |   0.0555042   |     0.0140562   |                0.175439 |
| after_line_3 |      35 |  57 |  -0.0108193   |    -0.00553141  |                0.175439 |
| after_line_3 |      40 |  57 |   0.00605557  |     0           |                0.175439 |
| after_line_3 |      45 |  57 |   0.00316393  |     0           |                0.175439 |
| after_line_3 |      47 |  57 |   0           |     0           |                0.175439 |
| after_print  |       0 |  57 |   0.0123061   |    -0.0046341   |                0.175439 |
| after_print  |       5 |  57 |   0.0216335   |     0.0015447   |                0.175439 |
| after_print  |      10 |  57 |  -0.0127479   |    -0.00190295  |                0.157895 |
| after_print  |      15 |  57 |   0.00512021  |     0.00632161  |                0.157895 |
| after_print  |      20 |  57 |  -0.00160296  |     0.00237969  |                0.157895 |
| after_print  |      25 |  57 |   0.0143463   |     0.00339312  |                0.175439 |
| after_print  |      30 |  57 |   0.00932421  |    -0.0019685   |                0.175439 |
| after_print  |      35 |  57 |  -0.00381774  |     0.00118765  |                0.175439 |
| after_print  |      40 |  57 |   0.00365389  |     0           |                0.175439 |
| after_print  |      45 |  57 |   0.00159864  |     0           |                0.175439 |
| after_print  |      47 |  57 |   0           |     0           |                0.175439 |
| answer       |       0 |  57 |   0.0110853   |    -0.00393701  |                0.175439 |
| answer       |       5 |  57 |   0.0369534   |     0           |                0.175439 |
| answer       |      10 |  57 |   0.000330122 |     0.000809717 |                0.175439 |
| answer       |      15 |  57 |   0.00446097  |     0           |                0.175439 |
| answer       |      20 |  57 |   0.0201004   |     0           |                0.175439 |
| answer       |      25 |  57 |   0.0164679   |     0.00393701  |                0.175439 |
| answer       |      30 |  57 |   0.0180902   |     0           |                0.175439 |
| answer       |      35 |  57 |   0.0247785   |     0.00729927  |                0.175439 |
| answer       |      40 |  57 |   0.388861    |     0.362573    |                0.350877 |
| answer       |      45 |  57 |   0.879884    |     0.884058    |                0.649123 |
| answer       |      47 |  57 |   0.981961    |     0.936768    |                0.666667 |

## Residual patching (control, 30 pairs, + after_instruction)
| position          |   layer |   n |   mean_rescue |   median_rescue |   patched_eq_clean_rate |
|:------------------|--------:|----:|--------------:|----------------:|------------------------:|
| after_instruction |       0 |  28 |   0           |     0           |                0.214286 |
| after_instruction |       5 |  28 |   0.023012    |     0           |                0.214286 |
| after_instruction |      10 |  28 |   0.0869596   |     0.00556125  |                0.214286 |
| after_instruction |      15 |  28 |  -0.0534358   |    -0.00357143  |                0.178571 |
| after_instruction |      20 |  28 |  -0.0370948   |    -0.00797064  |                0.214286 |
| after_instruction |      25 |  28 |  -0.0120041   |    -0.0160079   |                0.214286 |
| after_instruction |      30 |  28 |  -0.0101848   |     0           |                0.214286 |
| after_instruction |      35 |  28 |   0.000227164 |    -0.0022482   |                0.214286 |
| after_instruction |      40 |  28 |   0.0105189   |     0           |                0.214286 |
| after_instruction |      45 |  28 |  -0.00262338  |     0           |                0.214286 |
| after_instruction |      47 |  28 |   0           |     0           |                0.214286 |
| after_line_1      |       0 |  28 |   1.01493     |     1.01358     |                0.678571 |
| after_line_1      |       5 |  28 |   0.83357     |     0.942727    |                0.607143 |
| after_line_1      |      10 |  28 |   0.711626    |     0.792861    |                0.535714 |
| after_line_1      |      15 |  28 |   0.395995    |     0.511775    |                0.464286 |
| after_line_1      |      20 |  28 |   0.317161    |     0.525865    |                0.464286 |
| after_line_1      |      25 |  28 |   0.326876    |     0.348456    |                0.321429 |
| after_line_1      |      30 |  28 |   0.0588096   |     0.0141308   |                0.214286 |
| after_line_1      |      35 |  28 |   0.00169676  |     0.000825991 |                0.214286 |
| after_line_1      |      40 |  28 |   0.0388109   |     0.00870946  |                0.214286 |
| after_line_1      |      45 |  28 |   0.0114763   |     0           |                0.214286 |
| after_line_1      |      47 |  28 |   0           |     0           |                0.214286 |
| after_line_2      |       0 |  28 |   0.0102584   |    -0.00875404  |                0.214286 |
| after_line_2      |       5 |  28 |   0.0375273   |     0.0110652   |                0.25     |
| after_line_2      |      10 |  28 |   0.20736     |     0.0456941   |                0.178571 |
| after_line_2      |      15 |  28 |   0.373438    |     0.107862    |                0.285714 |
| after_line_2      |      20 |  28 |   0.403149    |     0.17869     |                0.357143 |
| after_line_2      |      25 |  28 |   0.44315     |     0.137154    |                0.285714 |
| after_line_2      |      30 |  28 |   0.0313198   |     0.00215239  |                0.214286 |
| after_line_2      |      35 |  28 |   0.0323006   |    -0.00100402  |                0.214286 |
| after_line_2      |      40 |  28 |   0.00581498  |     0.00380484  |                0.214286 |
| after_line_2      |      45 |  28 |   0.0085513   |     0           |                0.214286 |
| after_line_2      |      47 |  28 |   0           |     0           |                0.214286 |
| after_line_3      |       0 |  28 |   0.0476119   |    -0.000628782 |                0.178571 |
| after_line_3      |       5 |  28 |   0.0353683   |    -0.0322037   |                0.178571 |
| after_line_3      |      10 |  28 |   0.00646401  |     0.00163494  |                0.178571 |
| after_line_3      |      15 |  28 |   0.0729466   |     0.00867542  |                0.214286 |
| after_line_3      |      20 |  28 |  -0.0108939   |    -2.03406e-05 |                0.214286 |
| after_line_3      |      25 |  28 |   0.0607985   |     0.0011853   |                0.214286 |
| after_line_3      |      30 |  28 |   0.08319     |     0.0167417   |                0.214286 |
| after_line_3      |      35 |  28 |  -0.0160234   |    -0.00931875  |                0.214286 |
| after_line_3      |      40 |  28 |   0.0101217   |     0           |                0.214286 |
| after_line_3      |      45 |  28 |   0.00770272  |     0           |                0.214286 |
| after_line_3      |      47 |  28 |   0           |     0           |                0.214286 |
| after_print       |       0 |  28 |   0.0186103   |    -0.00044964  |                0.214286 |
| after_print       |       5 |  28 |   0.0416911   |    -0.0153113   |                0.214286 |
| after_print       |      10 |  28 |  -0.0429165   |    -0.00934423  |                0.178571 |
| after_print       |      15 |  28 |   0.0123888   |     0.00637182  |                0.178571 |
| after_print       |      20 |  28 |  -0.00231554  |     0.00574367  |                0.178571 |
| after_print       |      25 |  28 |   0.0111647   |     0.0019755   |                0.214286 |
| after_print       |      30 |  28 |   0.0223169   |     0.0058934   |                0.214286 |
| after_print       |      35 |  28 |  -0.00766455  |     0           |                0.214286 |
| after_print       |      40 |  28 |   0.00602649  |     0           |                0.214286 |
| after_print       |      45 |  28 |   0.0032227   |     0           |                0.214286 |
| after_print       |      47 |  28 |   0           |     0           |                0.214286 |
| answer            |       0 |  28 |   0.0154277   |    -0.00256891  |                0.214286 |
| answer            |       5 |  28 |   0.0695096   |    -0.00322442  |                0.214286 |
| answer            |      10 |  28 |  -0.00250339  |     0.00480627  |                0.214286 |
| answer            |      15 |  28 |   0.0139822   |    -0.000395101 |                0.214286 |
| answer            |      20 |  28 |   0.0295747   |     0.00137615  |                0.214286 |
| answer            |      25 |  28 |   0.0236775   |     0.00644382  |                0.214286 |
| answer            |      30 |  28 |   0.0310903   |     0.0025841   |                0.214286 |
| answer            |      35 |  28 |   0.0401752   |     0.0102899   |                0.214286 |
| answer            |      40 |  28 |   0.44406     |     0.443198    |                0.464286 |
| answer            |      45 |  28 |   0.866776    |     0.871809    |                0.642857 |
| answer            |      47 |  28 |   1.05949     |     0.940039    |                0.678571 |

## Signature checks
- after_line_1 max median rescue (a recomputed through +b, +c): **0.998**
- after_line_2 max median rescue (DECISIVE: a+b pushed through shared +c): **0.120**
- after_line_3 max median rescue (post-computation state): **0.014**
- after_print max median rescue: **0.006**
- answer max median rescue (late readout): **0.937**
- control after_instruction max median rescue (prefix-identical: vacuously ~0): **0.006**

Note: pairs diverge at line 1, so all program positions are post-divergence and informative; only `after_instruction` is a by-construction zero.

## Interpretation

Behavior ladder context: depth-1 update 97.3% -> depth-2 pure addition 84.6% (gate pass)
-> depth-2 with mod+multiplication 28.9% (gate fail, letter collapse). Depth costs accuracy;
modular/multiplicative arithmetic in a single forward pass is the cliff.

The probe and patch results dissociate for the first time on this rung:

- Probes: the running value a+b is strongly decodable at the line-2 boundary token
  (0.845 vs 0.352 majority) while the final answer is at baseline there (0.567 vs 0.556) —
  a textbook execution-trace pattern, state present, answer not yet computed.
- Patching: transplanting the line-1 (divergence-token) state at layer 0 flips the answer
  (median rescue 0.998, 68% answer-flip) — the model correctly recomputes BOTH subsequent
  additions from the transplanted starting value. But transplanting the line-2 boundary
  state, where the running value is decodable, only weakly moves the answer
  (max median rescue 0.120 at layer 20).

Reading: the causally load-bearing path runs from the raw operand tokens (line-1 carrier)
to the late answer-position computation (rescue 0.937 at layer 47). The aggregated running
value at the line-2 boundary token is decodable but largely bypassed — the
"decodable but not causally used" outcome (research-plan §19 Case B) localized to the
intermediate-state site, coexisting with strong recompute-from-source causality (Case A).

This also retro-sharpens the depth-1 result: there the rescuing site was likewise the
divergence-line token (pairs varied the line-2 operand), so "update-line state patch" and
"operand-source patch" were confounded. The depth-2 design separates them and the rescue
follows the divergence token, not the downstream aggregate.

## Limitations

- Single-token, single-layer patching: a running-value carrier distributed across several
  tokens (e.g. the whole line-2 span) would be underestimated. The licensed claim is
  "no single-token causal carrier of the running value at the line-2 boundary token,"
  not "no causally used intermediate state anywhere."
- The line-2 rescue, while small, is nonzero and layer-structured (peaks 0.07-0.12 at
  layers 15-25, zero elsewhere) — consistent with a weak or partial carrier.
- 57/60 pairs had valid logit-difference denominators (3 dropped by min_ld_delta at 85%
  task accuracy); control after_instruction is a by-construction zero (identical prefix).
- Natural follow-up: multi-token span patching over the full line-2 span, and/or
  attention-vs-MLP decomposition at layers 15-25, to test the distributed-carrier hypothesis.

## Provenance

- Gate: `results/tables/arith_two_step_screen_qwen3_summary.csv` (84.6% overall, 73.0% min
  held-out, max letter share 0.329, gate_pass True), full 560 frozen examples, ModelRunner path.
- GPU steps via `jobs/modal_qwen3_two_step.py` (gate-enforced, frozen CLI unchanged);
  probes local. Pairs verified to differ only on line 1 with lines 2-3 shared.

## Span patching (distributed-carrier test) and component decomposition

Follow-up to the Limitations section: full-line span transplants (all ~7 tokens of a
program line at once, clean -> corrupt, same 60 pairs/seed/layer grid) and
attention-vs-MLP component patching. Stats: bootstrap 95% CIs of the median over pairs
(`results/tables/qwen3_span_patching_stats.csv`).

| Condition | Best median rescue [95% CI] | Layers |
|---|---|---|
| Line-1 span (operand source) | 0.998 [0.983, 1.016] | 0, decaying to 0.35 by L25, dead at L30 |
| Line-2 span (running value a+b) | 0.243 [0.042, 0.348] | 15-25 only; ~0 at L0 (text identical) and L30+ |
| Line-3 span (value == final answer) | 0.024 [0.002, 0.063] | nowhere material |
| Line-2 span, random donor | 0.067 [-0.002, 0.221] | scrambles computation at L0-5; ~0 at 15-25 |

Findings:

1. **The bypass claim survives the distributed-carrier objection.** Whole-line
   transplants of the running value move at most ~24% of the answer logit (CI excludes
   both 0 and anything near 1), versus ~100% for the operand line. The running value's
   causal trace is somewhat distributed (span 0.24 vs single-token 0.12) but remains
   marginal relative to the operand route.
2. **Sharpest fact: line-3 span transplants do nothing (0.024)** even though the line-3
   state equals the final answer and is probe-decodable there (0.72). The model does not
   read the answer off its own latest program-line state; the answer is computed at the
   answer position (rescue appears only at layers 40-47) from operand information routed
   before layer ~30.
3. **Content-specificity is suggestive, not decisive**: real-donor 0.243 vs random-donor
   0.067 at L20 (3.6x point estimate; random CI includes 0; CIs overlap).
4. **Component decomposition is flat**: single-layer attention-output and MLP-output
   transplants at layers 0/15/20/25/47 are all |median| <= 0.06 (attn max 0.029, mlp max
   0.061). No single layer-component increment carries the signal at the tested sites —
   the causal state rides the accumulated residual stream, distributed across layers.
5. **Handoff window replicated across designs**: program-token causal influence
   (single-token, span, both tasks) dies at layers ~25-30; answer-position influence
   begins at ~layer 40.

Uncertainty quantification for all residual-patching cells: `results/qwen3_patching_stats.md`
(bootstrap CIs + paired Wilcoxon; headline cells all p ~ 0, depth-1 cliff
0.940 [0.895, 0.963] -> 0.018 [0.007, 0.033]).

Figures: `results/figures/qwen3_probe_heatmap.png`, `results/figures/qwen3_patching_heatmap.png`.
Deferred next steps with rationale: `results/deferred_roadmap.md`.
