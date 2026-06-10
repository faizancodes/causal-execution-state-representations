from __future__ import annotations

import random
from typing import Any

import pandas as pd
import torch
from tqdm import tqdm

from cesr.io import ensure_parent, read_jsonl
from cesr.modeling import ModelRunner, resolve_layers
from cesr.stats import rescue_fraction


def logit_difference(score, clean_letter: str, corrupt_letter: str) -> float:
    return float(score.logits[clean_letter] - score.logits[corrupt_letter])


def run_patching(config: dict[str, Any]) -> pd.DataFrame:
    pair_rows = read_jsonl(config["dataset"]["pairs_path"])
    by_pair: dict[str, dict[str, dict[str, Any]]] = {}
    for row in pair_rows:
        by_pair.setdefault(row["pair_id"], {})[row["pair_role"]] = row
    pairs = [
        (roles["clean"], roles["corrupt"])
        for roles in by_pair.values()
        if "clean" in roles and "corrupt" in roles
    ]
    max_pairs = config["experiment"].get("max_pairs")
    if max_pairs:
        rng = random.Random(int(config.get("seed", 0)))
        rng.shuffle(pairs)
        pairs = pairs[: int(max_pairs)]

    runner = ModelRunner(config["model"])
    layers = resolve_layers(config["experiment"]["layers"], runner.num_layers)
    positions = config["experiment"]["positions"]
    component = config["experiment"].get("patch_component", "resid_post")
    min_ld_delta = float(config["experiment"].get("min_ld_delta", 0.25))
    rows: list[dict[str, Any]] = []

    for clean, corrupt in tqdm(pairs, desc="patching pairs"):
        clean_score = runner.score(clean)
        corrupt_score = runner.score(corrupt)
        clean_positions = runner.token_positions(clean["prompt"], clean["position_char_ends"])
        corrupt_positions = runner.token_positions(corrupt["prompt"], corrupt["position_char_ends"])
        clean_letter = clean["correct_letter"]
        corrupt_letter = corrupt["correct_letter"]
        ld_clean = logit_difference(clean_score, clean_letter, corrupt_letter)
        ld_corrupt = logit_difference(corrupt_score, clean_letter, corrupt_letter)
        ld_delta = ld_clean - ld_corrupt
        clean_hidden = None
        if component == "resid_post":
            selected_positions = {pos: clean_positions[pos] for pos in positions if pos in clean_positions}
            clean_hidden = runner.hidden_states(clean["prompt"], layers, selected_positions)
        for layer in layers:
            for pos_name in positions:
                if pos_name not in clean_positions or pos_name not in corrupt_positions:
                    continue
                if clean_positions[pos_name] != corrupt_positions[pos_name]:
                    rows.append(
                        {
                            "pair_id": clean["pair_id"],
                            "task_family": clean["task_family"],
                            "layer": layer,
                            "position": pos_name,
                            "component": component,
                            "skipped": True,
                            "skip_reason": "token_position_mismatch",
                        }
                    )
                    continue
                token_pos = clean_positions[pos_name]
                if clean_hidden is not None:
                    clean_vec = torch.tensor(clean_hidden[(layer, pos_name)])
                else:
                    clean_vec = runner.capture_component_vector(
                        clean["prompt"],
                        layer=layer,
                        position=token_pos,
                        component=component,
                    )
                patched_score = runner.score_with_patch(
                    corrupt,
                    layer=layer,
                    position=token_pos,
                    clean_vector=clean_vec,
                    component=component,
                )
                ld_patched = logit_difference(patched_score, clean_letter, corrupt_letter)
                rows.append(
                    {
                        "pair_id": clean["pair_id"],
                        "task_family": clean["task_family"],
                        "template_id": clean["template_id"],
                        "layer": layer,
                        "position": pos_name,
                        "token_position": token_pos,
                        "component": component,
                        "clean_output": clean["final_output"],
                        "corrupt_output": corrupt["final_output"],
                        "clean_letter": clean_letter,
                        "corrupt_letter": corrupt_letter,
                        "ld_clean": ld_clean,
                        "ld_corrupt": ld_corrupt,
                        "ld_patched": ld_patched,
                        "ld_delta": ld_delta,
                        "valid_ld_delta": abs(ld_delta) >= min_ld_delta,
                        "rescue_fraction": rescue_fraction(ld_clean, ld_corrupt, ld_patched),
                        "clean_correct": clean_score.correct,
                        "corrupt_correct": corrupt_score.correct,
                        "patched_predicted_letter": patched_score.predicted_letter,
                        "patched_predicted_output": patched_score.predicted_output,
                        "skipped": False,
                        "skip_reason": "",
                    }
                )
    df = pd.DataFrame(rows)
    out_path = config["outputs"]["patching_csv"]
    ensure_parent(out_path)
    df.to_csv(out_path, index=False)
    summary_path = out_path.replace(".csv", "_summary.csv")
    if not df.empty and "skipped" in df:
        summary = (
            df[(df["skipped"] == False) & (df["valid_ld_delta"] == True)]  # noqa: E712
            .groupby(["task_family", "component", "position", "layer"])
            .agg(
                n=("pair_id", "count"),
                mean_rescue=("rescue_fraction", "mean"),
                median_rescue=("rescue_fraction", "median"),
                mean_ld_clean=("ld_clean", "mean"),
                mean_ld_corrupt=("ld_corrupt", "mean"),
                mean_ld_patched=("ld_patched", "mean"),
            )
            .reset_index()
        )
        summary.to_csv(summary_path, index=False)
    return df
