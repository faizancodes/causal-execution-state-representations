"""Multi-token span patching for the depth-2 addition task.

Tests the distributed-carrier hypothesis left open by single-token patching:
transplant the residual stream across an ENTIRE program line's token span
(clean -> corrupt) and measure rescue.

Conditions per pair x layer:
  span_line1         clean line-1 span (divergence line) — positive control
  span_line2         clean line-2 span (running value a+b) — DECISIVE
  span_line3         clean line-3 span (post-divergence aggregate)
  span_line2_random  line-2 span from an UNRELATED pair's clean run —
                     content-specificity control (donor span length-matched)

Pairs, seed, layer grid, and scoring replicate the frozen residual patching
run exactly (seed 83, 60 pairs, every_5 layers + last, min_ld_delta 0.25).

Runs inside the Modal container (PYTHONPATH=/root/src) or any host with the
model; writes results/tables/qwen3_arith_two_step_span_patching.csv.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import pandas as pd
import torch

from cesr.io import read_jsonl
from cesr.modeling import ModelRunner, resolve_layers
from cesr.stats import rescue_fraction

PAIRS_PATH = "data/processed/qwen3_arith_two_step_pairs.jsonl"
OUT_CSV = "results/tables/qwen3_arith_two_step_span_patching.csv"
SEED = 83
MAX_PAIRS = 60
MIN_LD_DELTA = 0.25

MODEL_CONFIG = {
    "model_id": "Qwen/Qwen3-Coder-30B-A3B-Instruct",
    "device": "cuda",
    "device_map": "auto",
    "dtype": "bfloat16",
    "local_files_only": False,
    "trust_remote_code": True,
    "score_leading_space_letters": False,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Multi-token span patching.")
    parser.add_argument("--model-id", default=MODEL_CONFIG["model_id"])
    parser.add_argument("--pairs", default=PAIRS_PATH)
    parser.add_argument("--out-csv", default=OUT_CSV)
    return parser.parse_args()

SPAN_DEFS = [
    ("span_line1", "after_instruction", "after_line_1"),
    ("span_line2", "after_line_1", "after_line_2"),
    ("span_line3", "after_line_2", "after_line_3"),
]


def select_pairs(pair_rows):
    by_pair = {}
    for row in pair_rows:
        by_pair.setdefault(row["pair_id"], {})[row["pair_role"]] = row
    pairs = [
        (roles["clean"], roles["corrupt"])
        for roles in by_pair.values()
        if "clean" in roles and "corrupt" in roles
    ]
    rng = random.Random(SEED)
    rng.shuffle(pairs)
    return pairs[:MAX_PAIRS]


def spans_for(runner, example):
    tp = runner.token_positions(example["prompt"], example["position_char_ends"])
    spans = {}
    for name, start_pos, end_pos in SPAN_DEFS:
        spans[name] = list(range(tp[start_pos] + 1, tp[end_pos] + 1))
    return spans


def capture_span_vectors(runner, prompt, layers, indices):
    """One forward pass; returns {layer: tensor [len(indices), d]} (float32 cpu)."""
    positions = {f"t{i}": i for i in indices}
    hidden = runner.hidden_states(prompt, layers, positions)
    out = {}
    for layer in layers:
        out[layer] = torch.stack(
            [torch.tensor(hidden[(layer, f"t{i}")], dtype=torch.float32) for i in indices]
        )
    return out


@torch.inference_mode()
def score_with_span_patch(runner, example, layer, indices, vectors):
    module = runner.layers[layer]

    def hook(_module, _inputs, output):
        tensor = runner._first_tensor(output)
        patched = tensor.clone()
        patched[0, indices, :] = vectors.to(device=patched.device, dtype=patched.dtype)
        return runner._replace_first_tensor(output, patched)

    handle = module.register_forward_hook(hook)
    try:
        return runner.score(example)
    finally:
        handle.remove()


def main() -> None:
    args = parse_args()
    global OUT_CSV
    OUT_CSV = args.out_csv
    model_config = dict(MODEL_CONFIG, model_id=args.model_id)
    pair_rows = read_jsonl(args.pairs)
    pairs = select_pairs(pair_rows)
    runner = ModelRunner(model_config)
    layers = resolve_layers("every_5", runner.num_layers)
    print(f"{len(pairs)} pairs, layers {layers}", flush=True)

    rows = []
    for pair_idx, (clean, corrupt) in enumerate(pairs):
        clean_score = runner.score(clean)
        corrupt_score = runner.score(corrupt)
        clean_letter = clean["correct_letter"]
        corrupt_letter = corrupt["correct_letter"]
        ld_clean = float(clean_score.logits[clean_letter] - clean_score.logits[corrupt_letter])
        ld_corrupt = float(corrupt_score.logits[clean_letter] - corrupt_score.logits[corrupt_letter])
        ld_delta = ld_clean - ld_corrupt

        clean_spans = spans_for(runner, clean)
        corrupt_spans = spans_for(runner, corrupt)
        if clean_spans != corrupt_spans:
            rows.append({"pair_id": clean["pair_id"], "skipped": True, "skip_reason": "span_mismatch"})
            continue

        # Random donor: another selected pair's clean example with a
        # length-matched line-2 span (cyclic search from pair_idx+1).
        donor = None
        donor_spans = None
        for offset in range(1, len(pairs)):
            cand = pairs[(pair_idx + offset) % len(pairs)][0]
            if cand["pair_id"] == clean["pair_id"]:
                continue
            cand_spans = spans_for(runner, cand)
            if len(cand_spans["span_line2"]) == len(clean_spans["span_line2"]):
                donor = cand
                donor_spans = cand_spans
                break

        all_indices = sorted({i for span in clean_spans.values() for i in span})
        clean_vectors = capture_span_vectors(runner, clean["prompt"], layers, all_indices)
        index_of = {idx: n for n, idx in enumerate(all_indices)}

        donor_vectors = None
        if donor is not None:
            donor_vectors = capture_span_vectors(
                runner, donor["prompt"], layers, donor_spans["span_line2"]
            )

        conditions = []
        for name, *_ in SPAN_DEFS:
            indices = clean_spans[name]
            conditions.append(
                (name, indices, {layer: clean_vectors[layer][[index_of[i] for i in indices]] for layer in layers})
            )
        if donor_vectors is not None:
            conditions.append(("span_line2_random", clean_spans["span_line2"], donor_vectors))

        for cond_name, indices, vec_by_layer in conditions:
            for layer in layers:
                patched = score_with_span_patch(runner, corrupt, layer, indices, vec_by_layer[layer])
                ld_patched = float(patched.logits[clean_letter] - patched.logits[corrupt_letter])
                rows.append(
                    {
                        "pair_id": clean["pair_id"],
                        "condition": cond_name,
                        "layer": layer,
                        "span_len": len(indices),
                        "ld_clean": ld_clean,
                        "ld_corrupt": ld_corrupt,
                        "ld_patched": ld_patched,
                        "ld_delta": ld_delta,
                        "valid_ld_delta": abs(ld_delta) >= MIN_LD_DELTA,
                        "rescue_fraction": rescue_fraction(ld_clean, ld_corrupt, ld_patched),
                        "patched_predicted_letter": patched.predicted_letter,
                        "patched_eq_clean": patched.predicted_letter == clean_letter,
                        "patched_eq_corrupt": patched.predicted_letter == corrupt_letter,
                        "skipped": False,
                        "skip_reason": "",
                    }
                )
        if (pair_idx + 1) % 10 == 0:
            print(f"pair {pair_idx + 1}/{len(pairs)} done", flush=True)

    df = pd.DataFrame(rows)
    Path(OUT_CSV).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)

    valid = df[(df["skipped"] == False) & (df["valid_ld_delta"] == True)]  # noqa: E712
    summary = (
        valid.groupby(["condition", "layer"])
        .agg(
            n=("pair_id", "count"),
            median_rescue=("rescue_fraction", "median"),
            mean_rescue=("rescue_fraction", "mean"),
            eq_clean=("patched_eq_clean", "mean"),
            eq_corrupt=("patched_eq_corrupt", "mean"),
        )
        .reset_index()
    )
    summary.to_csv(OUT_CSV.replace(".csv", "_summary.csv"), index=False)
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
