"""Qwen3 depth-2 pure-addition experiment on Modal, gate-enforced.

Task: x = a; x = x + b; x = x + c; print(x), nonzero operands, a+b+c <= 9.
Isolates execution depth from mod/multiplication after the 3-step
straight-line rung failed its gate.

Order of operations on an A100-80GB:

  1. screen-behavior (configs/arith_two_step_screen_qwen3.yaml) — frozen gate.
  2. IF AND ONLY IF gate_pass is True:
       collect-activations (configs/qwen3_arith_two_step.yaml)
       patch              (configs/qwen3_arith_two_step.yaml)
       patch              (configs/qwen3_arith_two_step_control.yaml)

Probes run locally on the downloaded activations.

Launch:
    .venv/bin/python -m modal run --detach jobs/modal_qwen3_two_step.py
"""

from __future__ import annotations

import modal

APP_NAME = "cesr-qwen3-two-step"
RUN_PREFIX = "qwen3_arith_two_step"

SCREEN_CONFIG = "configs/arith_two_step_screen_qwen3.yaml"
SCREEN_SUMMARY = "results/tables/arith_two_step_screen_qwen3_summary.csv"
MECH_STEPS = [
    ("collect-activations", "configs/qwen3_arith_two_step.yaml"),
    ("patch", "configs/qwen3_arith_two_step.yaml"),
    ("patch", "configs/qwen3_arith_two_step_control.yaml"),
]

hf_cache_vol = modal.Volume.from_name("cesr-hf-cache", create_if_missing=True)
results_vol = modal.Volume.from_name("cesr-results", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        "accelerate",
        "huggingface-hub",
        "hf_transfer",
        "numpy",
        "pandas",
        "pyyaml",
        "scikit-learn",
        "scipy",
        "tabulate",
        "torch",
        "tqdm",
        "transformers",
    )
    .env(
        {
            "HF_HOME": "/cache/huggingface",
            "PYTHONPATH": "/root/src",
        }
    )
    .add_local_dir("src/cesr", "/root/src/cesr")
    .add_local_dir("configs", "/root/configs")
    .add_local_file(
        "data/processed/qwen3_arith_two_step_examples.jsonl",
        "/root/data/processed/qwen3_arith_two_step_examples.jsonl",
    )
    .add_local_file(
        "data/processed/qwen3_arith_two_step_pairs.jsonl",
        "/root/data/processed/qwen3_arith_two_step_pairs.jsonl",
    )
)

app = modal.App(APP_NAME)


@app.function(
    image=image,
    gpu="A100-80GB",
    timeout=4 * 60 * 60,
    volumes={"/cache": hf_cache_vol, "/results": results_vol},
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
def run_experiment() -> dict[str, str]:
    import shutil
    import subprocess
    import sys
    from pathlib import Path

    import pandas as pd

    def sync_outputs() -> None:
        for rel in ("results", "activations"):
            src = Path("/root") / rel
            if src.exists():
                shutil.copytree(src, Path("/results") / RUN_PREFIX / rel, dirs_exist_ok=True)
        results_vol.commit()

    def run_step(step: str, config: str) -> None:
        cmd = [sys.executable, "-m", "cesr.cli", step, "--config", config]
        print(f"\n=== STEP: {' '.join(cmd)} ===", flush=True)
        subprocess.run(cmd, cwd="/root", check=True)
        sync_outputs()
        print(f"=== STEP DONE: {step} {config} (outputs synced) ===", flush=True)

    run_step("screen-behavior", SCREEN_CONFIG)

    summary = pd.read_csv(Path("/root") / SCREEN_SUMMARY)
    gate_pass = bool(summary.iloc[0]["gate_pass"])
    accuracy = float(summary.iloc[0]["accuracy_overall"])
    min_heldout = float(summary.iloc[0]["min_heldout_accuracy"])
    if gate_pass:
        print(f"=== GATE PASS: accuracy={accuracy:.4f} min_heldout={min_heldout:.4f} — proceeding to mechanistic steps ===", flush=True)
        for step, config in MECH_STEPS:
            run_step(step, config)
    else:
        print(f"=== GATE FAIL: accuracy={accuracy:.4f} min_heldout={min_heldout:.4f} — mechanistic steps skipped per frozen decision rule ===", flush=True)

    artifacts: dict[str, str] = {}
    for rel in ("results", "activations"):
        base = Path("/root") / rel
        if not base.exists():
            continue
        for path in base.rglob("*"):
            if path.is_file() and path.suffix != ".npy" and path.stat().st_size < 5_000_000:
                artifacts[str(path.relative_to("/root"))] = path.read_text(encoding="utf-8")
    return artifacts


@app.local_entrypoint()
def main():
    from pathlib import Path

    artifacts = run_experiment.remote()
    for rel, text in artifacts.items():
        path = Path(rel)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        print(f"wrote {rel}")
    print(f"\n{len(artifacts)} artifacts written locally.")
