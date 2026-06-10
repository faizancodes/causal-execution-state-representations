from __future__ import annotations

import argparse
import base64
import gzip
from pathlib import Path


DEFAULT_EXAMPLES = Path("data/processed/gemma4_e2b_arithmetic_update_examples.jsonl")
DEFAULT_ENV_FILE = Path("jobs/qwen3_patchable_gate.env")
DEFAULT_RESULTS_REPO = "faizancodes/cesr-qwen3-patchable-gate"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare the env file and commands for the Qwen3 patchable gate HF Job."
    )
    parser.add_argument("--examples", type=Path, default=DEFAULT_EXAMPLES)
    parser.add_argument("--env-file", type=Path, default=DEFAULT_ENV_FILE)
    parser.add_argument("--results-repo", default=DEFAULT_RESULTS_REPO)
    parser.add_argument("--timeout", default="6h")
    return parser.parse_args()


def shell_quote(value: str) -> str:
    return "'" + value.replace("'", "'\"'\"'") + "'"


def main() -> None:
    args = parse_args()
    raw = args.examples.read_bytes()
    encoded = base64.b64encode(gzip.compress(raw, compresslevel=9)).decode("ascii")
    args.env_file.parent.mkdir(parents=True, exist_ok=True)
    args.env_file.write_text(
        "\n".join(
            [
                f"CESR_EXAMPLES_B64_GZ={encoded}",
                f"HF_RESULTS_REPO={args.results_repo}",
                "",
            ]
        ),
        encoding="utf-8",
    )

    print(f"wrote {args.env_file} with {len(raw)} raw bytes of frozen examples")
    print()
    print("Primary BF16 gate command:")
    print(
        "hf jobs uv run "
        "--flavor a100-large "
        f"--timeout {shell_quote(args.timeout)} "
        f"--env-file {shell_quote(str(args.env_file))} "
        "--secrets HF_TOKEN "
        "--detach "
        "jobs/qwen3_patchable_gate.py"
    )
    print()
    print("Alternative high-VRAM command:")
    print(
        "hf jobs uv run "
        "--flavor rtx-pro-6000 "
        f"--timeout {shell_quote(args.timeout)} "
        f"--env-file {shell_quote(str(args.env_file))} "
        "--secrets HF_TOKEN "
        "--detach "
        "jobs/qwen3_patchable_gate.py"
    )
    print()
    print("Inspect/log commands after submission:")
    print("hf jobs ps --all")
    print("hf jobs logs <JOB_ID> --follow")
    print("hf jobs inspect <JOB_ID>")


if __name__ == "__main__":
    main()
