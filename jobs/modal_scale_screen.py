"""Scale-dependence experiment, phase 1: Qwen3 dense ladder behavior screens.

Screens Qwen3-1.7B/4B/8B/14B/32B (dense, ungated, native transformers) against
both frozen gates. Models passing BOTH gates proceed to the depth-2 mechanistic
phase in a follow-up job; the decisive scaling readout there is line-2 rescue
(state use) vs model size.

Launch:
    .venv/bin/python -m modal run --detach jobs/modal_scale_screen.py
"""

from __future__ import annotations

import modal

APP_NAME = "cesr-scale-screen"
RUN_PREFIX = "scale_screen"

SCREENS = [
    "configs/scale_screen_depth1.yaml",
    "configs/scale_screen_depth2.yaml",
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
    timeout=3 * 60 * 60,
    volumes={"/cache": hf_cache_vol, "/results": results_vol},
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
def run_screens() -> dict[str, str]:
    import shutil
    import subprocess
    import sys
    from pathlib import Path

    def sync_outputs() -> None:
        src = Path("/root/results")
        if src.exists():
            shutil.copytree(src, Path("/results") / RUN_PREFIX / "results", dirs_exist_ok=True)
        results_vol.commit()

    for config in SCREENS:
        cmd = [sys.executable, "-m", "cesr.cli", "screen-behavior", "--config", config]
        print(f"\n=== STEP: {' '.join(cmd)} ===", flush=True)
        subprocess.run(cmd, cwd="/root", check=True)
        sync_outputs()
        print(f"=== STEP DONE: {config} (outputs synced) ===", flush=True)

    artifacts: dict[str, str] = {}
    base = Path("/root/results")
    for path in base.rglob("*"):
        if path.is_file() and path.suffix != ".npy" and path.stat().st_size < 5_000_000:
            artifacts[str(path.relative_to("/root"))] = path.read_text(encoding="utf-8")
    return artifacts


@app.local_entrypoint()
def main():
    from pathlib import Path

    artifacts = run_screens.remote()
    for rel, text in artifacts.items():
        path = Path(rel)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        print(f"wrote {rel}")
    print(f"\n{len(artifacts)} artifacts written locally.")
