from __future__ import annotations

from pathlib import Path
import random
from typing import Any

import numpy as np
import pandas as pd
from tqdm import tqdm

from cesr.io import write_json
from cesr.modeling import ModelRunner, resolve_layers


def label_value(example: dict[str, Any], position: str, target: str):
    labels = example.get("labels_by_position", {}).get(position, {})
    value = labels.get(target)
    if isinstance(value, bool):
        return int(value)
    return value


def collect_activations(config: dict[str, Any]) -> tuple[np.ndarray, pd.DataFrame]:
    from cesr.io import read_jsonl

    examples = read_jsonl(config["dataset"]["path"])
    max_examples = config["experiment"].get("max_examples")
    if max_examples:
        rng = random.Random(int(config.get("seed", 0)))
        rng.shuffle(examples)
        examples = examples[: int(max_examples)]

    runner = ModelRunner(config["model"])
    layers = resolve_layers(config["experiment"]["layers"], runner.num_layers)
    positions = config["experiment"]["positions"]
    out_dir = Path(config["outputs"]["activations_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    vectors: list[np.ndarray] = []
    rows: list[dict[str, Any]] = []
    for ex in tqdm(examples, desc="activations"):
        token_pos = runner.token_positions(ex["prompt"], ex["position_char_ends"])
        selected_positions = {pos: token_pos[pos] for pos in positions if pos in token_pos}
        hidden = runner.hidden_states(ex["prompt"], layers, selected_positions)
        for (layer, position), vector in hidden.items():
            vectors.append(vector)
            rows.append(
                {
                    "row_id": len(rows),
                    "example_id": ex["example_id"],
                    "task_family": ex["task_family"],
                    "split": ex["split"],
                    "template_id": ex["template_id"],
                    "position": position,
                    "token_position": selected_positions[position],
                    "layer": layer,
                    "target_x": label_value(ex, position, "x"),
                    "target_y": label_value(ex, position, "y"),
                    "target_i": label_value(ex, position, "i"),
                    "target_branch_taken": label_value(ex, position, "branch_taken"),
                    "target_final_output": ex["final_output"],
                    "target_correct_letter": ex["correct_letter"],
                }
            )

    if not vectors:
        raise ValueError("No activation vectors were collected.")
    arr = np.stack(vectors).astype(np.float16)
    meta = pd.DataFrame(rows)
    np.save(out_dir / "activations.npy", arr)
    meta.to_csv(out_dir / "metadata.csv", index=False)
    write_json(
        out_dir / "manifest.json",
        {
            "run_id": config["run_id"],
            "model_id": config["model"]["model_id"],
            "layers": layers,
            "positions": positions,
            "shape": list(arr.shape),
        },
    )
    return arr, meta


def load_activations(config: dict[str, Any]) -> tuple[np.ndarray, pd.DataFrame]:
    out_dir = Path(config["outputs"]["activations_dir"])
    return np.load(out_dir / "activations.npy"), pd.read_csv(out_dir / "metadata.csv")
