# /// script
# dependencies = [
#   "accelerate",
#   "huggingface-hub",
#   "pandas",
#   "torch",
#   "tqdm",
#   "transformers",
# ]
# ///
from __future__ import annotations

import argparse
import base64
import gzip
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


LETTERS = ["A", "B", "C", "D"]
DEFAULT_MODEL_ID = "Qwen/Qwen3-Coder-30B-A3B-Instruct"
DEFAULT_EXAMPLES_PATH = "data/processed/gemma4_e2b_arithmetic_update_examples.jsonl"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Patchable Transformers behavior gate for arithmetic_update_small."
    )
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--examples", default=DEFAULT_EXAMPLES_PATH)
    parser.add_argument("--run-id", default="qwen3_coder_30b_a3b_patchable_gate")
    parser.add_argument("--out-dir", default="results/qwen3_patchable_gate")
    parser.add_argument("--max-examples", type=int, default=560)
    parser.add_argument("--max-new-tokens", type=int, default=4)
    parser.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--skip-generation", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--upload-repo", default=os.environ.get("HF_RESULTS_REPO"))
    return parser.parse_args()


def dtype_from_name(name: str) -> torch.dtype:
    return {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[name]


def load_examples(path: str, max_examples: int | None) -> list[dict[str, Any]]:
    encoded = os.environ.get("CESR_EXAMPLES_B64_GZ")
    if encoded:
        raw = gzip.decompress(base64.b64decode(encoded)).decode("utf-8")
        rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    else:
        with open(path, "r", encoding="utf-8") as handle:
            rows = [json.loads(line) for line in handle if line.strip()]
    if max_examples and max_examples < len(rows):
        rows = rows[:max_examples]
    return rows


def model_input_device(model) -> torch.device:
    with torch.no_grad():
        for param in model.parameters():
            if param.device.type != "meta":
                return param.device
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def choice_token_ids(tokenizer) -> dict[str, int]:
    out: dict[str, int] = {}
    for letter in LETTERS:
        ids = tokenizer.encode(letter, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"Answer letter {letter!r} is not one token: {ids}")
        out[letter] = int(ids[0])
    return out


def parse_generated_letter(text: str) -> str | None:
    match = re.search(r"\b([ABCD])\b", text.strip(), flags=re.IGNORECASE)
    if match:
        return match.group(1).upper()
    return None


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


@torch.inference_mode()
def score_logits(model, tokenizer, input_device: torch.device, token_ids: dict[str, int], ex):
    batch = tokenizer(ex["prompt"], return_tensors="pt", add_special_tokens=True).to(input_device)
    try:
        outputs = model(**batch, use_cache=False, logits_to_keep=1)
    except TypeError:
        outputs = model(**batch, use_cache=False)
    logits_tensor = outputs.logits[0, -1, :]
    choice_logits = {
        letter: float(logits_tensor[token_id].detach().float().cpu())
        for letter, token_id in token_ids.items()
    }
    predicted_letter = max(choice_logits, key=choice_logits.get)
    return predicted_letter, int(ex["choices"][predicted_letter]), ""


@torch.inference_mode()
def score_generation(model, tokenizer, input_device: torch.device, ex, max_new_tokens: int):
    batch = tokenizer(ex["prompt"], return_tensors="pt", add_special_tokens=True).to(input_device)
    generated = model.generate(
        **batch,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
    )
    new_tokens = generated[0, batch["input_ids"].shape[1] :]
    raw = tokenizer.decode(new_tokens, skip_special_tokens=True)
    predicted_letter = parse_generated_letter(raw)
    if predicted_letter is None:
        return None, None, raw
    return predicted_letter, int(ex["choices"][predicted_letter]), raw


def row_for(mode: str, ex: dict[str, Any], predicted_letter, predicted_output, raw_generation=""):
    shortcuts = shortcut_fields(ex)
    correct = predicted_letter == ex["correct_letter"]
    return {
        "mode": mode,
        "example_id": ex["example_id"],
        "task_family": ex["task_family"],
        "split": ex["split"],
        "template_id": ex["template_id"],
        "format_style": ex["format_style"],
        "correct_letter": ex["correct_letter"],
        "predicted_letter": predicted_letter,
        "predicted_output": predicted_output,
        "raw_generation": raw_generation,
        "final_output": ex["final_output"],
        "correct": bool(correct),
        **shortcuts,
        "pred_eq_computed": predicted_output == shortcuts["computed_output"],
        "pred_eq_stale": predicted_output == shortcuts["stale_x"],
        "pred_eq_operand_b": predicted_output == shortcuts["operand_b"],
    }


def summarize(rows: list[dict[str, Any]], mode: str, total_n: int, seconds: float) -> dict[str, Any]:
    gate = {
        "overall_min_accuracy": 0.75,
        "heldout_min_accuracy": 0.70,
        "shortcut_margin": 0.50,
        "max_predicted_letter_share": 0.55,
    }
    df = pd.DataFrame([row for row in rows if row["mode"] == mode])
    split_acc = df.groupby("split")["correct"].mean().to_dict()
    heldout = [split for split in split_acc if split.startswith("test_")]
    min_heldout = min((split_acc[split] for split in heldout), default=0.0)
    letter_share = df["predicted_letter"].fillna("NONE").value_counts(normalize=True)
    max_letter_share = float(letter_share.max()) if not letter_share.empty else 1.0
    pred_eq_computed = float(df["pred_eq_computed"].mean())
    pred_eq_stale = float(df["pred_eq_stale"].mean())
    pred_eq_operand_b = float(df["pred_eq_operand_b"].mean())
    shortcut_pass = pred_eq_computed - max(pred_eq_stale, pred_eq_operand_b) >= gate["shortcut_margin"]
    screen_pass = (
        float(df["correct"].mean()) >= gate["overall_min_accuracy"]
        and min_heldout >= gate["heldout_min_accuracy"]
        and shortcut_pass
        and max_letter_share <= gate["max_predicted_letter_share"]
    )
    out = {
        "mode": mode,
        "n": len(df),
        "total_n": total_n,
        "screen_scope": "full" if len(df) == total_n else "smoke",
        "seconds": seconds,
        "accuracy_overall": float(df["correct"].mean()),
        "min_heldout_accuracy": float(min_heldout),
        "pred_eq_computed_rate": pred_eq_computed,
        "pred_eq_stale_rate": pred_eq_stale,
        "pred_eq_operand_b_rate": pred_eq_operand_b,
        "max_predicted_letter_share": max_letter_share,
        "screen_pass": bool(screen_pass),
        "gate_pass": bool(screen_pass and len(df) == total_n),
    }
    for split, acc in split_acc.items():
        out[f"accuracy_{split}"] = float(acc)
    return out


def upload_results(out_dir: Path, repo_id: str, run_id: str) -> None:
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN is required to upload results.")
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="dataset", exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    api.upload_folder(
        repo_id=repo_id,
        repo_type="dataset",
        folder_path=str(out_dir),
        path_in_repo=f"{run_id}/{stamp}",
    )
    print(f"uploaded results to dataset {repo_id}/{run_id}/{stamp}")


def main() -> None:
    args = parse_args()
    examples = load_examples(args.examples, args.max_examples)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"loaded {len(examples)} examples")
    if args.dry_run:
        split_counts = pd.Series([ex["split"] for ex in examples]).value_counts().sort_index()
        family_counts = pd.Series([ex["task_family"] for ex in examples]).value_counts().sort_index()
        print("task_family counts")
        print(family_counts.to_string())
        print("split counts")
        print(split_counts.to_string())
        return

    print(f"loading {args.model_id} with dtype={args.dtype}, device_map={args.device_map}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        dtype=dtype_from_name(args.dtype),
        device_map=args.device_map,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
    )
    model.eval()
    input_device = model_input_device(model)
    token_ids = choice_token_ids(tokenizer)
    print(f"model input device: {input_device}")

    rows: list[dict[str, Any]] = []

    started = time.perf_counter()
    for ex in tqdm(examples, desc="logit gate"):
        predicted_letter, predicted_output, raw = score_logits(model, tokenizer, input_device, token_ids, ex)
        rows.append(row_for("logit", ex, predicted_letter, predicted_output, raw))
    logit_seconds = time.perf_counter() - started

    generation_seconds = 0.0
    if not args.skip_generation:
        started = time.perf_counter()
        for ex in tqdm(examples, desc="generation gate"):
            predicted_letter, predicted_output, raw = score_generation(
                model,
                tokenizer,
                input_device,
                ex,
                args.max_new_tokens,
            )
            rows.append(row_for("generation", ex, predicted_letter, predicted_output, raw))
        generation_seconds = time.perf_counter() - started

    rows_df = pd.DataFrame(rows)
    summaries = [summarize(rows, "logit", len(examples), logit_seconds)]
    if not args.skip_generation:
        summaries.append(summarize(rows, "generation", len(examples), generation_seconds))
    summary_df = pd.DataFrame(summaries)

    rows_path = out_dir / "rows.csv"
    summary_path = out_dir / "summary.csv"
    report_path = out_dir / "report.md"
    rows_df.to_csv(rows_path, index=False)
    summary_df.to_csv(summary_path, index=False)
    report_path.write_text(
        "# Qwen3 Patchable Arithmetic-Update Gate\n\n"
        "Frozen task: `x = a; x = x + b; print(x)`, nonzero operands, `a + b <= 9`.\n\n"
        "The `logit` row is the patching-compatible gate. The `generation` row is a parity check against the prior MLX behavior run.\n\n"
        + summary_df.to_markdown(index=False)
        + "\n",
        encoding="utf-8",
    )
    print(summary_df.to_string(index=False))

    if args.upload_repo:
        upload_results(out_dir, args.upload_repo, args.run_id)


if __name__ == "__main__":
    main()
