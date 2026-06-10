"""Run the prepared Qwen3 patchable gate on Modal instead of HF Jobs.

This is a thin launcher: it executes jobs/qwen3_patchable_gate.py unchanged
inside an A100-80GB container, with the frozen examples mounted at the same
relative path the script expects. Results are persisted to the
`cesr-results` Modal Volume and also returned to the local entrypoint, which
writes them under results/qwen3_patchable_gate_modal/.

Launch (detached so the job survives local disconnects):
    .venv/bin/python -m modal run --detach jobs/modal_qwen3_patchable_gate.py

Monitor:
    .venv/bin/python -m modal app list
    .venv/bin/python -m modal app logs <APP_ID>
"""

from __future__ import annotations

import modal

APP_NAME = "cesr-qwen3-patchable-gate"
RUN_ID = "qwen3_coder_30b_a3b_patchable_gate"
EXAMPLES_REL = "data/processed/gemma4_e2b_arithmetic_update_examples.jsonl"
GATE_SCRIPT_REL = "jobs/qwen3_patchable_gate.py"
LOCAL_OUT_DIR = "results/qwen3_patchable_gate_modal"

hf_cache_vol = modal.Volume.from_name("cesr-hf-cache", create_if_missing=True)
results_vol = modal.Volume.from_name("cesr-results", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        "accelerate",
        "huggingface-hub",
        "hf_transfer",
        "pandas",
        "tabulate",  # required by summary_df.to_markdown() in the gate script
        "torch",
        "tqdm",
        "transformers",
    )
    .env(
        {
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "HF_HOME": "/cache/huggingface",
        }
    )
    .add_local_file(GATE_SCRIPT_REL, f"/root/{GATE_SCRIPT_REL}")
    .add_local_file(EXAMPLES_REL, f"/root/{EXAMPLES_REL}")
)

app = modal.App(APP_NAME)


@app.function(
    image=image,
    gpu="A100-80GB",
    timeout=6 * 60 * 60,
    volumes={"/cache": hf_cache_vol, "/results": results_vol},
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
def run_gate(run_id: str = RUN_ID) -> dict[str, str]:
    import subprocess
    import sys
    from pathlib import Path

    out_dir = Path("/results") / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable,
        GATE_SCRIPT_REL,
        "--run-id",
        run_id,
        "--out-dir",
        str(out_dir),
    ]
    print(f"running: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd="/root", check=True)

    results_vol.commit()

    artifacts: dict[str, str] = {}
    for name in ("summary.csv", "rows.csv", "report.md"):
        path = out_dir / name
        if path.exists():
            artifacts[name] = path.read_text(encoding="utf-8")
    return artifacts


@app.local_entrypoint()
def main(run_id: str = RUN_ID):
    from pathlib import Path

    artifacts = run_gate.remote(run_id)

    local_dir = Path(LOCAL_OUT_DIR)
    local_dir.mkdir(parents=True, exist_ok=True)
    for name, text in artifacts.items():
        (local_dir / name).write_text(text, encoding="utf-8")
        print(f"wrote {local_dir / name}")
    if "report.md" in artifacts:
        print(artifacts["report.md"])
