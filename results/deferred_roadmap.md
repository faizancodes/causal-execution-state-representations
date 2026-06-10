# Deferred experiments (deliberate, with rationale)

Status as of 2026-06-09. These are explicitly NOT being run yet; each is gated on the
span-patching verdict settling the paper's headline claim first.

## 1. Second-model replication — DONE 2026-06-09 ✅

Completed with `microsoft/phi-4` (selected by screening phi-4 / DeepSeek-V2-Lite /
Mistral-Small-24B on both frozen gates). All four replication checks passed; see
`results/phi4_replication_report.md`. Original rationale kept below for the record.

## 1 (original). Second-model replication — strongest external-validity upgrade

Run the full ladder (behavior gate -> probes -> patching) on a second patchable model to
show the recompute-from-operands result is not a Qwen3-Coder quirk.

- Candidate: a non-Qwen code model fitting an A100-80GB in BF16 with a Transformers
  backend (e.g. a mid-size Llama- or DeepSeek-family coder). Note Qwen2.5-Coder-1.5B
  already failed the behavior gate locally; candidate must first pass the frozen screen.
- Cost: ~$15 (full pipeline, two tasks). Infra is ready: clone the gate-enforced Modal
  job pattern (`jobs/modal_qwen3_two_step.py`) with a new model block.
- Run after: span verdict + paper draft, since the replication should test the final
  claim set, not an intermediate one.

## 2. Direct-integer answer format (plan §4 Format B) — MC-artifact control

Rerun the depth-2 behavior gate and the key patching sites scoring the digit tokens
("6") instead of option letters. All answers are single digits, so single-token logit
scoring carries over; needs a small scoring-mode addition to the harness plus prompt
variant without choices.

- Counters the objection that the dissociation is an artifact of the multiple-choice
  format (e.g. late answer-position computation being option-matching rather than
  arithmetic).
- Cost: ~$2-3 GPU + modest harness work. Secondary because the letter-vs-value probe
  dissociation already shows program-position state is value-coded, not letter-coded.

## 3. Quantization robustness chapter (plan §15) — optional, big lift

Compare behavior, probe locations, and patch sites between BF16 Transformers and the
4-bit MLX backend that passed the original behavior screen.

- Distinctive angle (does quantization preserve the causal mechanism, not just
  behavior?) but requires MLX activation capture + intervention support that does not
  exist yet — the largest engineering lift on this list.
- Run last, only if the paper needs a distinguishing chapter after items 1-2.
