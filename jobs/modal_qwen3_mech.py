"""Qwen3 arithmetic-update mechanistic phase on Modal.

Runs the frozen CESR CLI steps unchanged on an A100-80GB, in order:

  1. screen-behavior  (configs/arithmetic_update_screen_qwen3_patchable.yaml)
     -> parity artifact: the gate scored through the exact ModelRunner path
        that patching uses.
  2. collect-activations (configs/qwen3_arithmetic_update.yaml)
  3. patch               (configs/qwen3_arithmetic_update.yaml)
  4. patch               (configs/qwen3_arithmetic_update_control.yaml)

Probes are intentionally NOT run here: they are CPU-only and run locally on
the downloaded activations.

Outputs are synced to the `cesr-results` volume under qwen3_mech/ after each
step, and small text artifacts are also returned to the local entrypoint,
which writes them at their original relative paths.

Launch:
    .venv/bin/python -m modal run --detach jobs/modal_qwen3_mech.py

Fetch activations afterwards:
    .venv/bin/python -m modal volume get cesr-results \
        qwen3_mech/activations/qwen3_arithmetic_update/activations.npy \
        activations/qwen3_arithmetic_update/activations.npy
"""

from __future__ import annotations

import modal

APP_NAME = "cesr-qwen3-mech"
RUN_PREFIX = "qwen3_mech"

STEPS = [
    ("screen-behavior", "configs/arithmetic_update_screen_qwen3_patchable.yaml"),
    ("collect-activations", "configs/qwen3_arithmetic_update.yaml"),
    ("patch", "configs/qwen3_arithmetic_update.yaml"),
    ("patch", "configs/qwen3_arithmetic_update_control.yaml"),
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
)

app = modal.App(APP_NAME)


@app.function(
    image=image,
    gpu="A100-80GB",
    timeout=4 * 60 * 60,
    volumes={"/cache": hf_cache_vol, "/results": results_vol},
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
def run_mech_phase() -> dict[str, str]:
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

    for step, config in STEPS:
        cmd = [sys.executable, "-m", "cesr.cli", step, "--config", config]
        print(f"\n=== STEP: {' '.join(cmd)} ===", flush=True)
        subprocess.run(cmd, cwd="/root", check=True)
        sync_outputs()
        print(f"=== STEP DONE: {step} {config} (outputs synced) ===", flush=True)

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

    artifacts = run_mech_phase.remote()
    for rel, text in artifacts.items():
        path = Path(rel)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        print(f"wrote {rel}")
    print(f"\n{len(artifacts)} artifacts written locally.")
    print("activations.npy stays on the cesr-results volume; fetch with:")
    print(
        "  .venv/bin/python -m modal volume get cesr-results "
        f"{RUN_PREFIX}/activations/qwen3_arithmetic_update/activations.npy "
        "activations/qwen3_arithmetic_update/activations.npy"
    )
