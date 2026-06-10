"""phi-4 mechanistic replication: full claim-set recipe on both frozen tasks.

Both behavior gates already PASSED through the ModelRunner path
(depth-1 91.4%/87%, depth-2 84.8%/71% — replication_screen_* summaries), so the
mechanistic phase is licensed.

Steps on an A100-80GB (weights cached in cesr-hf-cache):
  depth-1: collect-activations, patch, patch-control
  depth-2: collect-activations, patch, patch-control, span patching

Probes run locally on the downloaded activations.

Launch:
    .venv/bin/python -m modal run --detach jobs/modal_phi4_replication.py
"""

from __future__ import annotations

import modal

APP_NAME = "cesr-phi4-replication"
RUN_PREFIX = "phi4_replication"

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
    .add_local_file("jobs/qwen3_span_patch.py", "/root/jobs/qwen3_span_patch.py")
    .add_local_file(
        "data/processed/gemma4_e2b_arithmetic_update_examples.jsonl",
        "/root/data/processed/gemma4_e2b_arithmetic_update_examples.jsonl",
    )
    .add_local_file(
        "data/processed/gemma4_e2b_arithmetic_update_pairs.jsonl",
        "/root/data/processed/gemma4_e2b_arithmetic_update_pairs.jsonl",
    )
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
def run_replication() -> dict[str, str]:
    import shutil
    import subprocess
    import sys
    from pathlib import Path

    def sync_outputs() -> None:
        for rel in ("results", "activations"):
            src = Path("/root") / rel
            if src.exists():
                shutil.copytree(src, Path("/results") / RUN_PREFIX / rel, dirs_exist_ok=True)
        results_vol.commit()

    steps = [
        [sys.executable, "-m", "cesr.cli", "collect-activations", "--config", "configs/phi4_arithmetic_update.yaml"],
        [sys.executable, "-m", "cesr.cli", "patch", "--config", "configs/phi4_arithmetic_update.yaml"],
        [sys.executable, "-m", "cesr.cli", "patch", "--config", "configs/phi4_arithmetic_update_control.yaml"],
        [sys.executable, "-m", "cesr.cli", "collect-activations", "--config", "configs/phi4_arith_two_step.yaml"],
        [sys.executable, "-m", "cesr.cli", "patch", "--config", "configs/phi4_arith_two_step.yaml"],
        [sys.executable, "-m", "cesr.cli", "patch", "--config", "configs/phi4_arith_two_step_control.yaml"],
        [
            sys.executable,
            "jobs/qwen3_span_patch.py",
            "--model-id",
            "microsoft/phi-4",
            "--out-csv",
            "results/tables/phi4_arith_two_step_span_patching.csv",
        ],
    ]
    for cmd in steps:
        print(f"\n=== STEP: {' '.join(cmd)} ===", flush=True)
        subprocess.run(cmd, cwd="/root", check=True)
        sync_outputs()
        print(f"=== STEP DONE: {' '.join(cmd[2:4])} (outputs synced) ===", flush=True)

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

    artifacts = run_replication.remote()
    for rel, text in artifacts.items():
        path = Path(rel)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        print(f"wrote {rel}")
    print(f"\n{len(artifacts)} artifacts written locally.")
