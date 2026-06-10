from __future__ import annotations

import random
from typing import Any

import pandas as pd
from tqdm import tqdm

from cesr.io import ensure_parent, read_jsonl
from cesr.modeling import ModelRunner
from cesr.stats import bootstrap_ci


def run_behavior(config: dict[str, Any]) -> pd.DataFrame:
    examples = read_jsonl(config["dataset"]["path"])
    max_examples = config["experiment"].get("max_examples")
    if max_examples:
        rng = random.Random(int(config.get("seed", 0)))
        rng.shuffle(examples)
        examples = examples[: int(max_examples)]
    runner = ModelRunner(config["model"])
    rows = []
    for ex in tqdm(examples, desc="behavior"):
        score = runner.score(ex)
        rows.append(
            {
                "example_id": ex["example_id"],
                "task_family": ex["task_family"],
                "split": ex["split"],
                "template_id": ex["template_id"],
                "format_style": ex["format_style"],
                "correct_letter": ex["correct_letter"],
                "predicted_letter": score.predicted_letter,
                "predicted_output": score.predicted_output,
                "final_output": ex["final_output"],
                "correct": score.correct,
                "correct_logprob": score.correct_logprob,
                "margin": score.margin,
                **{f"logit_{k}": v for k, v in score.logits.items()},
                **{f"logprob_{k}": v for k, v in score.logprobs.items()},
            }
        )
    df = pd.DataFrame(rows)
    out_path = config["outputs"]["behavior_csv"]
    ensure_parent(out_path)
    df.to_csv(out_path, index=False)

    summary_rows = []
    for (family, split), group in df.groupby(["task_family", "split"]):
        acc = float(group["correct"].mean())
        lo, hi = bootstrap_ci(group["correct"].astype(float).to_numpy(), seed=config.get("seed", 0))
        summary_rows.append(
            {
                "task_family": family,
                "split": split,
                "n": len(group),
                "accuracy": acc,
                "accuracy_ci_low": lo,
                "accuracy_ci_high": hi,
                "mean_margin": float(group["margin"].mean()),
                "mean_correct_logprob": float(group["correct_logprob"].mean()),
            }
        )
    summary = pd.DataFrame(summary_rows)
    summary_path = out_path.replace(".csv", "_summary.csv")
    summary.to_csv(summary_path, index=False)
    return df
