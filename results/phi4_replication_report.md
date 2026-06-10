# phi-4 Replication vs Qwen3 (same harness, same frozen datasets)
phi-4: `microsoft/phi-4`, 14B dense, 40 layers, BF16. Behavior gates: depth-1 91.4%/87%, depth-2 84.8%/71% (both PASS).
Qwen3: `Qwen/Qwen3-Coder-30B-A3B-Instruct`, 30B MoE, 48 layers. Gates: 97.3%/97% and 84.6%/73%.

## Depth-1 residual patching, best layer per position
| position     |   qwen3_layer |   qwen3_median_rescue |   qwen3_eq_clean |   phi4_layer |   phi4_median_rescue |   phi4_eq_clean |
|:-------------|--------------:|----------------------:|-----------------:|-------------:|---------------------:|----------------:|
| after_line_1 |            15 |                 0.001 |            0.05  |            0 |                0     |           0.034 |
| after_line_2 |             0 |                 1     |            0.967 |            0 |                1.001 |           0.847 |
| after_print  |            15 |                 0.002 |            0.067 |           30 |                0.001 |           0.034 |
| answer       |            47 |                 0.937 |            0.967 |           39 |                1.178 |           0.847 |

## Depth-2 residual patching, best layer per position
| position     |   qwen3_layer |   qwen3_median_rescue |   qwen3_eq_clean |   phi4_layer |   phi4_median_rescue |   phi4_eq_clean |
|:-------------|--------------:|----------------------:|-----------------:|-------------:|---------------------:|----------------:|
| after_line_1 |             0 |                 0.998 |            0.684 |            0 |                0.995 |           0.714 |
| after_line_2 |            20 |                 0.12  |            0.263 |            5 |                0.045 |           0.25  |
| after_line_3 |            30 |                 0.014 |            0.175 |           10 |                0.011 |           0.25  |
| after_print  |            15 |                 0.006 |            0.158 |            0 |                0     |           0.25  |
| answer       |            47 |                 0.937 |            0.667 |           39 |                1.171 |           0.714 |

## Depth-2 span patching, best layer per condition
| condition         |   qwen3_layer |   qwen3_median_rescue |   qwen3_eq_clean |   phi4_layer |   phi4_median_rescue |   phi4_eq_clean |
|:------------------|--------------:|----------------------:|-----------------:|-------------:|---------------------:|----------------:|
| span_line1        |             0 |                 0.998 |            0.684 |            0 |                0.995 |           0.714 |
| span_line2        |            20 |                 0.243 |            0.298 |            5 |                0.051 |           0.268 |
| span_line2_random |             0 |                 0.53  |            0.228 |            5 |                0.416 |           0.304 |
| span_line3        |            15 |                 0.024 |            0.193 |           15 |                0.016 |           0.268 |

## Depth-2 probe dissociation at after_line_2 (best layer, mean over held-out splits)
| target              |   qwen3_layer |   qwen3_acc |   qwen3_maj |   phi4_layer |   phi4_acc |   phi4_maj |
|:--------------------|--------------:|------------:|------------:|-------------:|-----------:|-----------:|
| target_final_output |            30 |       0.567 |       0.556 |           35 |      0.547 |      0.556 |
| target_x            |            30 |       0.845 |       0.352 |           15 |      0.803 |      0.352 |

## Replication checks
- R1 depth-1 divergence-line rescue (qwen3 / phi4): **1.000 / 1.001**
- R1 depth-1 after_print ~0 (qwen3 / phi4): **0.002 / 0.001**
- R3 depth-2 line-1 rescue (qwen3 / phi4): **0.998 / 0.995**
- R3 depth-2 line-2 rescue — expect weak (qwen3 / phi4): **0.120 / 0.045**
- R4 span line-2 — expect weak (qwen3 / phi4): **0.243 / 0.051**
- R4 span line-3 — expect ~0 (qwen3 / phi4): **0.024 / 0.016**
- R2 probe acc at line-2: running value (qwen3 / phi4): **0.845 / 0.803**
- R2 probe acc at line-2: final answer — expect ~majority (qwen3 / phi4): **0.567 / 0.547**

## Replication verdict

All four pre-registered checks replicate in phi-4, most with near-identical magnitudes:

- R1: divergence-line rescue 1.001 (Qwen3 1.000); after_print 0.001 (0.002); same
  cliff/readout structure at proportionally earlier layers (program-token influence dead
  by L15 of 40 vs L30 of 48; answer readout L20-39 vs L40-47).
- R2: running value decodable at after_line_2 (0.803 vs majority 0.352) while the final
  answer sits at majority there (0.547 vs 0.556) — the execution-trace-without-
  precomputed-answer pattern. Letter-vs-value dissociation also replicates on depth-1
  (letter <= 0.34 at program positions, 0.93 at answer).
- R3: line-1 rescue 0.995 vs line-2 rescue 0.045 — the bypass is MORE complete in phi-4
  than in Qwen3 (0.120).
- R4: full line-2 span 0.051 (Qwen3 0.243); line-3 span 0.016 (0.024); random-donor
  control scrambles early layers and is dead at mid layers in both models.

Conclusion: "decodable but bypassed — answers recomputed from operand tokens at the
answer position" is not a Qwen3 idiosyncrasy. It holds across two model families
(Alibaba MoE coder, 30B/48L vs Microsoft dense generalist, 14B/40L) with the same
relative-depth handoff geometry. Behavior gates for both models passed through the same
frozen protocol (phi-4: depth-1 91.4%/87%, depth-2 84.8%/71%); Mistral-Small-24B failed
the depth-2 gate (71.2%/55%) and was correctly excluded from mechanistic analysis;
DeepSeek-Coder-V2-Lite was excluded for a transformers remote-code incompatibility
(infrastructure, not capability).

Artifacts: results/tables/phi4_* (patching, control, span, probes for both tasks),
results/tables/replication_screen_depth{1,2}_*.csv, activations/phi4_*.

## Update: DeepSeek-Coder-V2-Lite re-screen (trust_remote_code=False)

The original exclusion was infrastructural (stale bundled remote code vs. modern
transformers). Re-screened with the native transformers deepseek_v2 implementation
(trust_remote_code=False): the model loads and scores cleanly, and now has a genuine
capability result — depth-1 75.9% overall / 0.68 min held-out (FAIL, two points under
the 0.70 held-out bar), depth-2 57.1% / 0.56 (FAIL). No shortcut behavior or letter
collapse in either. DeepSeek-V2-Lite therefore joins Mistral-Small-24B as a
competence-boundary data point rather than a mechanistic subject: of four screened
models, only Qwen3-Coder-30B and phi-4 clear the depth-2 gate.

Cross-model behavior ladder (overall / min held-out):

| Model | Depth-1 | Depth-2 |
|---|---|---|
| Qwen3-Coder-30B-A3B (MoE) | 97.3% / 97% PASS | 84.6% / 73% PASS |
| phi-4 14B (dense) | 91.4% / 87% PASS | 84.8% / 71% PASS |
| Mistral-Small-24B (dense) | 91.2% / 87% PASS | 71.2% / 55% FAIL |
| DeepSeek-V2-Lite 16B (MoE) | 75.9% / 68% FAIL | 57.1% / 56% FAIL |

Artifacts: results/tables/deepseek_screen_depth{1,2}_*.csv.
