"""Re-run the Qwen3-32B span patching step (lost to a client disconnect).

Uses .spawn() so the function is fully decoupled from the local client: the
entrypoint fires the call, prints the call id, and exits. Results sync to the
cesr-results volume under scale_autopilot/ like the rest of the ladder.

Launch:
    .venv/bin/python -m modal run jobs/modal_32b_span.py
Completion signal: scale_autopilot/results/tables/
    qwen3_32b_arith_two_step_span_patching_summary.csv appears on the volume.
"""

from __future__ import annotations

import modal

APP_NAME = "cesr-32b-span"
RUN_PREFIX = "scale_autopilot"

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
    .env({"HF_HOME": "/cache/huggingface", "PYTHONPATH": "/root/src"})
    .add_local_dir("src/cesr", "/root/src/cesr")
    .add_local_file("jobs/qwen3_span_patch.py", "/root/jobs/qwen3_span_patch.py")
    .add_local_file(
        "data/processed/qwen3_arith_two_step_pairs.jsonl",
        "/root/data/processed/qwen3_arith_two_step_pairs.jsonl",
    )
)

app = modal.App(APP_NAME)


@app.function(
    image=image,
    gpu="A100-80GB",
    timeout=2 * 60 * 60,
    volumes={"/cache": hf_cache_vol, "/results": results_vol},
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
def run_span() -> None:
    import shutil
    import subprocess
    import sys
    from pathlib import Path

    cmd = [
        sys.executable,
        "jobs/qwen3_span_patch.py",
        "--model-id",
        "Qwen/Qwen3-32B",
        "--out-csv",
        "results/tables/qwen3_32b_arith_two_step_span_patching.csv",
    ]
    print(f"=== STEP: {' '.join(cmd)} ===", flush=True)
    subprocess.run(cmd, cwd="/root", check=True)
    src = Path("/root/results")
    shutil.copytree(src, Path("/results") / RUN_PREFIX / "results", dirs_exist_ok=True)
    results_vol.commit()
    print("=== STEP DONE: 32b span (outputs synced) ===", flush=True)


@app.local_entrypoint()
def main():
    call = run_span.spawn()
    print(f"spawned: {call.object_id} (fully decoupled; safe to disconnect)")
