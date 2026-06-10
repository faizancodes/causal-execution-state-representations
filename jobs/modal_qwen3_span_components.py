"""Span patching + component decomposition for the depth-2 addition task.

Steps on an A100-80GB (behavior gate already passed for this task — this job
extends the existing licensed mechanistic phase):

  1. jobs/qwen3_span_patch.py — multi-token span transplants (line 1/2/3 +
     random-donor line-2 control). Tests the distributed-carrier hypothesis.
  2. cesr patch with patch_component: attn  (layers 0/15/20/25/47)
  3. cesr patch with patch_component: mlp   (same grid)

Launch:
    .venv/bin/python -m modal run --detach jobs/modal_qwen3_span_components.py
"""

from __future__ import annotations

import modal

APP_NAME = "cesr-qwen3-span-components"
RUN_PREFIX = "qwen3_arith_two_step"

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
def run_experiments() -> dict[str, str]:
    import shutil
    import subprocess
    import sys
    from pathlib import Path

    def sync_outputs() -> None:
        src = Path("/root/results")
        if src.exists():
            shutil.copytree(src, Path("/results") / RUN_PREFIX / "results", dirs_exist_ok=True)
        results_vol.commit()

    steps = [
        [sys.executable, "jobs/qwen3_span_patch.py"],
        [sys.executable, "-m", "cesr.cli", "patch", "--config", "configs/qwen3_arith_two_step_attn.yaml"],
        [sys.executable, "-m", "cesr.cli", "patch", "--config", "configs/qwen3_arith_two_step_mlp.yaml"],
    ]
    for cmd in steps:
        print(f"\n=== STEP: {' '.join(cmd)} ===", flush=True)
        subprocess.run(cmd, cwd="/root", check=True)
        sync_outputs()
        print(f"=== STEP DONE: {' '.join(cmd[-1:])} (outputs synced) ===", flush=True)

    artifacts: dict[str, str] = {}
    base = Path("/root/results")
    for path in base.rglob("*"):
        if path.is_file() and path.suffix != ".npy" and path.stat().st_size < 5_000_000:
            artifacts[str(path.relative_to("/root"))] = path.read_text(encoding="utf-8")
    return artifacts


@app.local_entrypoint()
def main():
    from pathlib import Path

    artifacts = run_experiments.remote()
    for rel, text in artifacts.items():
        path = Path(rel)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        print(f"wrote {rel}")
    print(f"\n{len(artifacts)} artifacts written locally.")
