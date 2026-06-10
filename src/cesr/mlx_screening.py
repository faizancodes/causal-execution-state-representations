from __future__ import annotations

import gc
import re
import time
from typing import Any

import pandas as pd
from tqdm import tqdm

from cesr.io import ensure_parent, read_jsonl
from cesr.prompts import LETTERS
from cesr.screening import select_examples, shortcut_fields, summarize_candidate, write_screen_report


def parse_generated_letter(text: str) -> str | None:
    match = re.search(r"\b([ABCD])\b", text.strip(), flags=re.IGNORECASE)
    if match:
        return match.group(1).upper()
    return None


def choice_token_ids(tokenizer, *, leading_space_letters: bool = False) -> dict[str, int]:
    out: dict[str, int] = {}
    for letter in LETTERS:
        candidates = []
        if leading_space_letters:
            candidates.append(" " + letter)
        candidates.append(letter)
        for text in candidates:
            ids = tokenizer.encode(text, add_special_tokens=False)
            if len(ids) == 1:
                out[letter] = int(ids[0])
                break
        if letter not in out:
            raise ValueError(f"Could not find a single token for answer letter {letter}.")
    return out


def score_logits(model, tokenizer, prompt: str, token_ids: dict[str, int]) -> tuple[str, int, float, float]:
    import mlx.core as mx
    from mlx_lm.generate import generate_step

    add_special_tokens = tokenizer.bos_token is None or not prompt.startswith(tokenizer.bos_token)
    ids = tokenizer.encode(prompt, add_special_tokens=add_special_tokens)
    _token, logprobs = next(generate_step(mx.array(ids), model, max_tokens=1))
    choice_logprobs = mx.array([logprobs[token_ids[letter]] for letter in LETTERS])
    mx.eval(choice_logprobs)
    pred_idx = int(mx.argmax(choice_logprobs).item())
    predicted_letter = LETTERS[pred_idx]
    sorted_logprobs = sorted(float(x) for x in choice_logprobs.tolist())
    margin = sorted_logprobs[-1] - sorted_logprobs[-2]
    return predicted_letter, token_ids[predicted_letter], float(choice_logprobs[pred_idx].item()), margin


def run_mlx_behavior_screen(config: dict[str, Any]) -> pd.DataFrame:
    try:
        from mlx_lm import generate, load
    except ImportError as exc:  # pragma: no cover - depends on optional local backend.
        raise RuntimeError("MLX screening requires the optional `mlx-lm` package.") from exc

    examples = read_jsonl(config["dataset"]["path"])
    screening = config.get("mlx_screening", config.get("screening", {}))
    selected = select_examples(
        examples,
        screening.get("max_examples"),
        int(config.get("seed", 0)),
    )
    gate = screening.get("gate", {})
    max_tokens = int(screening.get("max_tokens", 4))
    scoring_mode = str(screening.get("scoring_mode", "generation"))
    if scoring_mode not in {"generation", "logit"}:
        raise ValueError(f"Unsupported MLX scoring_mode: {scoring_mode}")
    all_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    for candidate in screening.get("candidates", []):
        started = time.perf_counter()
        rows: list[dict[str, Any]] = []
        status = "ok"
        error = None
        model = None
        tokenizer = None
        try:
            model, tokenizer = load(str(candidate["model_id"]))
            token_ids = choice_token_ids(
                tokenizer,
                leading_space_letters=bool(candidate.get("score_leading_space_letters", False)),
            )
            for ex in tqdm(selected, desc=f"mlx screen {candidate['name']}"):
                if scoring_mode == "logit":
                    predicted_letter, _predicted_token_id, correct_logprob, margin = score_logits(
                        model,
                        tokenizer,
                        ex["prompt"],
                        token_ids,
                    )
                    generated = ""
                    predicted_output = int(ex["choices"][predicted_letter])
                    correct = predicted_letter == ex["correct_letter"]
                else:
                    generated = generate(
                        model,
                        tokenizer,
                        prompt=ex["prompt"],
                        max_tokens=max_tokens,
                        verbose=False,
                    )
                    predicted_letter = parse_generated_letter(generated)
                    correct_logprob = 0.0
                    margin = 0.0
                    if predicted_letter is None:
                        predicted_output = None
                        correct = False
                    else:
                        predicted_output = int(ex["choices"][predicted_letter])
                        correct = predicted_letter == ex["correct_letter"]
                shortcuts = shortcut_fields(ex)
                rows.append(
                    {
                        "candidate_name": candidate["name"],
                        "model_id": candidate["model_id"],
                        "backend": f"mlx-{scoring_mode}",
                        "example_id": ex["example_id"],
                        "task_family": ex["task_family"],
                        "split": ex["split"],
                        "template_id": ex["template_id"],
                        "format_style": ex["format_style"],
                        "correct_letter": ex["correct_letter"],
                        "predicted_letter": predicted_letter,
                        "predicted_output": predicted_output,
                        "raw_generation": generated,
                        "final_output": ex["final_output"],
                        "correct": correct,
                        "margin": margin,
                        "correct_logprob": correct_logprob,
                        **shortcuts,
                        "pred_eq_computed": predicted_output == shortcuts["computed_output"],
                        "pred_eq_stale": predicted_output == shortcuts["stale_x"],
                        "pred_eq_operand_b": predicted_output == shortcuts["operand_b"],
                    }
                )
        except Exception as exc:  # pragma: no cover - depends on local model/backend availability.
            status = "error"
            error = f"{type(exc).__name__}: {exc}"
        finally:
            del model
            del tokenizer
            gc.collect()

        seconds = time.perf_counter() - started
        summary = summarize_candidate(
            rows,
            status=status,
            error=error,
            candidate=candidate,
            seconds=seconds,
            screened_n=len(selected),
            total_n=len(examples),
            gate=gate,
        )
        summary["backend"] = f"mlx-{scoring_mode}"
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
