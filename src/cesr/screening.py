from __future__ import annotations

import gc
import time
from pathlib import Path
from typing import Any

import pandas as pd
from tqdm import tqdm

from cesr.io import ensure_parent, read_jsonl
from cesr.modeling import ModelRunner


def candidate_name(candidate: dict[str, Any]) -> str:
    if candidate.get("name"):
        return str(candidate["name"])
    return str(candidate["model_id"]).replace("/", "_").replace("-", "_")


def model_config_for_candidate(base_model: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    out = dict(base_model)
    for key, value in candidate.items():
        if key != "name":
            out[key] = value
    return out


def select_examples(examples: list[dict[str, Any]], max_examples: int | None, seed: int) -> list[dict[str, Any]]:
    if not max_examples or max_examples >= len(examples):
        return list(examples)

    import random

    rng = random.Random(seed)
    by_split: dict[str, list[dict[str, Any]]] = {}
    for ex in examples:
        by_split.setdefault(ex["split"], []).append(ex)
    for rows in by_split.values():
        rng.shuffle(rows)

    splits = sorted(by_split)
    quota = max(1, max_examples // len(splits))
    selected: list[dict[str, Any]] = []
    for split in splits:
        selected.extend(by_split[split][:quota])

    if len(selected) < max_examples:
        selected_ids = {ex["example_id"] for ex in selected}
        leftovers = [ex for ex in examples if ex["example_id"] not in selected_ids]
        rng.shuffle(leftovers)
        selected.extend(leftovers[: max_examples - len(selected)])

    rng.shuffle(selected)
    return selected[:max_examples]


def shortcut_fields(example: dict[str, Any]) -> dict[str, Any]:
    operands = example.get("operands") or {}
    labels = example.get("labels_by_position") or {}
    after_line_1 = labels.get("after_line_1") or {}
    return {
        "operand_a": operands.get("a"),
        "operand_b": operands.get("b"),
        "stale_x": after_line_1.get("x"),
        "computed_output": example.get("final_output"),
    }


def summarize_candidate(
    rows: list[dict[str, Any]],
    *,
    status: str,
    error: str | None,
    candidate: dict[str, Any],
    seconds: float,
    screened_n: int,
    total_n: int,
    gate: dict[str, Any],
) -> dict[str, Any]:
    name = candidate_name(candidate)
    base = {
        "candidate_name": name,
        "model_id": candidate.get("model_id"),
        "status": status,
        "error": error,
        "n": len(rows),
        "screened_n": screened_n,
        "total_n": total_n,
        "screen_scope": "full" if screened_n == total_n else "smoke",
        "seconds": seconds,
        "examples_per_second": (len(rows) / seconds) if seconds > 0 and rows else 0.0,
    }
    if status != "ok" or not rows:
        base.update(
            {
                "accuracy_overall": 0.0,
                "min_heldout_accuracy": 0.0,
                "pred_eq_computed_rate": 0.0,
                "pred_eq_stale_rate": 0.0,
                "pred_eq_operand_b_rate": 0.0,
                "wrong_pred_eq_stale_rate": 0.0,
                "wrong_pred_eq_operand_b_rate": 0.0,
                "max_predicted_letter_share": 1.0,
                "screen_pass": False,
                "gate_pass": False,
                "full_gate_required": False,
            }
        )
        return base

    df = pd.DataFrame(rows)
    split_acc = df.groupby("split")["correct"].mean().to_dict()
    heldout_splits = [split for split in split_acc if split.startswith("test_")]
    min_heldout = min((split_acc[split] for split in heldout_splits), default=0.0)
    predicted_letter_share = df["predicted_letter"].value_counts(normalize=True)
    max_letter_share = float(predicted_letter_share.max()) if not predicted_letter_share.empty else 1.0
    wrong = df[~df["correct"]]

    pred_eq_computed = float(df["pred_eq_computed"].mean())
    pred_eq_stale = float(df["pred_eq_stale"].mean())
    pred_eq_operand_b = float(df["pred_eq_operand_b"].mean())
    wrong_eq_stale = float(wrong["pred_eq_stale"].mean()) if len(wrong) else 0.0
    wrong_eq_operand_b = float(wrong["pred_eq_operand_b"].mean()) if len(wrong) else 0.0

    overall_min = float(gate.get("overall_min_accuracy", 0.75))
    split_min = float(gate.get("heldout_min_accuracy", 0.70))
    shortcut_margin = float(gate.get("shortcut_margin", 0.50))
    max_letter_allowed = float(gate.get("max_predicted_letter_share", 0.55))

    shortcut_pass = pred_eq_computed - max(pred_eq_stale, pred_eq_operand_b) >= shortcut_margin
    screen_pass = (
        float(df["correct"].mean()) >= overall_min
        and min_heldout >= split_min
        and shortcut_pass
        and max_letter_share <= max_letter_allowed
    )
    full_scope = screened_n == total_n

    base.update(
        {
            "accuracy_overall": float(df["correct"].mean()),
            "min_heldout_accuracy": float(min_heldout),
            "pred_eq_computed_rate": pred_eq_computed,
            "pred_eq_stale_rate": pred_eq_stale,
            "pred_eq_operand_b_rate": pred_eq_operand_b,
            "wrong_pred_eq_stale_rate": wrong_eq_stale,
            "wrong_pred_eq_operand_b_rate": wrong_eq_operand_b,
            "max_predicted_letter_share": max_letter_share,
            "screen_pass": bool(screen_pass),
            "gate_pass": bool(screen_pass and full_scope),
            "full_gate_required": bool(screen_pass and not full_scope),
        }
    )
    for split, acc in split_acc.items():
        base[f"accuracy_{split}"] = float(acc)
    return base


def score_candidate(
    base_config: dict[str, Any],
    candidate: dict[str, Any],
    examples: list[dict[str, Any]],
    total_n: int,
    gate: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    started = time.perf_counter()
    rows: list[dict[str, Any]] = []
    name = candidate_name(candidate)
    status = "ok"
    error = None
    runner = None
    try:
        model_config = model_config_for_candidate(base_config["model"], candidate)
        runner = ModelRunner(model_config)
        for ex in tqdm(examples, desc=f"screen {name}"):
            score = runner.score(ex)
            shortcuts = shortcut_fields(ex)
            rows.append(
                {
                    "candidate_name": name,
                    "model_id": model_config["model_id"],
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
                    "margin": score.margin,
                    "correct_logprob": score.correct_logprob,
                    **shortcuts,
                    "pred_eq_computed": score.predicted_output == shortcuts["computed_output"],
                    "pred_eq_stale": score.predicted_output == shortcuts["stale_x"],
                    "pred_eq_operand_b": score.predicted_output == shortcuts["operand_b"],
                }
            )
    except Exception as exc:  # pragma: no cover - depends on local model availability.
        status = "error"
        error = f"{type(exc).__name__}: {exc}"
    finally:
        del runner
        gc.collect()
        try:
            import torch

            if hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
                torch.mps.empty_cache()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    seconds = time.perf_counter() - started
    summary = summarize_candidate(
        rows,
        status=status,
        error=error,
        candidate=candidate,
        seconds=seconds,
        screened_n=len(examples),
        total_n=total_n,
        gate=gate,
    )
    return rows, summary


def write_screen_report(config: dict[str, Any], summary: pd.DataFrame) -> str:
    out_path = config["outputs"]["screen_report_md"]
    ensure_parent(out_path)
    screening = config.get("mlx_screening", config.get("screening", {}))
    gate = screening.get("gate", {})
    lines = [
        f"# Behavior Screen: {config['run_id']}",
        "",
        "## Frozen Task",
        "",
        "`arithmetic_update_small`: `x = a; x = x + b; print(x)`, with nonzero operands and `a + b <= 9`.",
        "",
        "## Frozen Gate",
        "",
        f"- Overall accuracy >= {gate.get('overall_min_accuracy', 0.75)}",
        f"- Every held-out split accuracy >= {gate.get('heldout_min_accuracy', 0.70)}",
        f"- Computed-output rate beats stale/operand shortcuts by >= {gate.get('shortcut_margin', 0.50)}",
        f"- Max predicted-letter share <= {gate.get('max_predicted_letter_share', 0.55)}",
        "",
        "## Results",
        "",
    ]
    if summary.empty:
        lines.append("No candidates were screened.")
    else:
        display_cols = [
            "candidate_name",
            "status",
            "screen_scope",
            "n",
            "accuracy_overall",
            "min_heldout_accuracy",
            "pred_eq_computed_rate",
            "pred_eq_stale_rate",
            "pred_eq_operand_b_rate",
            "max_predicted_letter_share",
            "screen_pass",
            "gate_pass",
            "full_gate_required",
            "seconds",
            "error",
        ]
        cols = [col for col in display_cols if col in summary.columns]
        lines.append(summary[cols].to_markdown(index=False))
    lines.extend(
        [
            "",
            "## Interpretation Rule",
            "",
            "A smoke-screen pass is not sufficient for mechanistic analysis. It only nominates a candidate for the full frozen behavioral gate. Probes and patching remain invalid until a full gate pass is observed.",
            "",
        ]
    )
    Path(out_path).write_text("\n".join(lines), encoding="utf-8")
    return out_path


def run_behavior_screen(config: dict[str, Any]) -> pd.DataFrame:
    examples = read_jsonl(config["dataset"]["path"])
    screening = config.get("screening", {})
    selected = select_examples(
        examples,
        screening.get("max_examples"),
        int(config.get("seed", 0)),
    )
    gate = screening.get("gate", {})
    all_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    for candidate in screening.get("candidates", []):
        rows, summary = score_candidate(config, candidate, selected, len(examples), gate)
        all_rows.extend(rows)
        summary_rows.append(summary)

    rows_df = pd.DataFrame(all_rows)
    summary_df = pd.DataFrame(summary_rows)
    rows_path = config["outputs"]["screen_rows_csv"]
    summary_path = config["outputs"]["screen_summary_csv"]
    ensure_parent(rows_path)
    ensure_parent(summary_path)
    rows_df.to_csv(rows_path, index=False)
    summary_df.to_csv(summary_path, index=False)
    write_screen_report(config, summary_df)
    return summary_df
