# Qwen3 Straight-Line (3-Step) Gate Failure Analysis

Date: 2026-06-09. Screen: `configs/straight_line_screen_qwen3.yaml`, full 560 frozen examples,
`Qwen/Qwen3-Coder-30B-A3B-Instruct` BF16 Transformers on A100-80GB (Modal), immediate
answer-letter logit scoring (the patching-compatible protocol).

## Verdict

GATE FAIL. Mechanistic steps were skipped automatically per the frozen decision rule.

| Metric | Value | Threshold |
|---|---:|---|
| Overall accuracy | 0.289 | >= 0.75 |
| Min held-out accuracy | 0.260 | >= 0.70 |
| Max predicted-letter share | **0.812 (A)** | <= 0.55 |

## Failure mode

The dominant signature is **answer-letter collapse, not systematic mis-execution**:

- Predicted letter "A" on 81.2% of examples (chance share would be ~0.29 given option shuffling).
- pred == final (correct): 28.9%
- pred == x1 (one-step-deep execution): 11.4%
- pred == x0 (stale literal): 3.9%
- Accuracy by template: add_mul 31.4%, mul_add 27.8%, affine_sub 26.0% — uniformly near chance.

Prompt formatting was manually verified as well-formed (correct answer present in choices,
single-token options, randomized letters). The same protocol, model, backend, and GPU scored
97.3% on the 2-line arithmetic-update task hours earlier.

## Interpretation

Under the frozen single-forward-pass protocol, Qwen3-Coder-30B-A3B executes one arithmetic
update reliably (97.3%) but collapses to near-chance with an uncertain-default to "A" when the
task requires two chained mod-10 operations including multiplication. The capability cliff sits
between depth 1 (no mod, addition) and depth 2 (mod 10, add+mul mixed). Confounded factors at
this rung: update depth (1 -> 2), modulo syntax, and multiplication. These need to be separated
before any conclusion about "execution depth" per se.

This is a behavior-only negative result. Per the project's standing rule it licenses no
mechanistic claims, and none were run.

## Recommended next rung (plan §7: "if accuracy is low, simplify the world")

A depth-2 pure-addition family isolating depth from operation complexity:

```python
x = a
x = x + b
x = x + c
print(x)
```

with nonzero a, b, c and a + b + c <= 9 (no modulo, no multiplication — same syntax shape as the
passed arithmetic-update task). The state-vs-answer property is preserved: after line 2,
x = a + b differs from the final a + b + c. If this gates, the decisive line-2 patch experiment
proceeds unchanged; if it also fails, the cliff is depth itself, not mod/multiplication.

## Artifacts

- `results/tables/straight_line_screen_qwen3_summary.csv`, `_rows.csv`
- `results/straight_line_screen_qwen3_report.md`
- Dataset (frozen): `data/processed/qwen3_straight_line_examples.jsonl`, `_pairs.jsonl`
  (pairs verified: differ only on line 1, lines 2-3 shared)
