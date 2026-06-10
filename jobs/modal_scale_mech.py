"""Scale-dependence experiment, phase 2: depth-2 mechanistic phase per passer.

Runs the depth-2 recipe (collect-activations, patch, control patch, span
patching) for each Qwen3 dense size that passed BOTH frozen gates in phase 1.
Configs are expected at configs/qwen3_{size}_arith_two_step{,_control}.yaml
(generated after the screen verdict).

Launch (sizes = comma-separated, e.g. "8b,14b,32b"):
    .venv/bin/python -m modal run --detach jobs/modal_scale_mech.py --sizes 8b,14b,32b
"""

from __future__ import annotations

import modal

APP_NAME = "cesr-scale-mech"
RUN_PREFIX = "scale_mech"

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
    timeout=6 * 60 * 60,
    volumes={"/cache": hf_cache_vol, "/results": results_vol},
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
def run_mech(sizes: list[str]) -> dict[str, str]:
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

    for size in sizes:
        model_id = f"Qwen/Qwen3-{size.upper().replace('B', 'B')}"
        steps = [
            [sys.executable, "-m", "cesr.cli", "collect-activations", "--config", f"configs/qwen3_{size}_arith_two_step.yaml"],
            [sys.executable, "-m", "cesr.cli", "patch", "--config", f"configs/qwen3_{size}_arith_two_step.yaml"],
            [sys.executable, "-m", "cesr.cli", "patch", "--config", f"configs/qwen3_{size}_arith_two_step_control.yaml"],
            [
                sys.executable,
                "jobs/qwen3_span_patch.py",
                "--model-id",
                model_id,
                "--out-csv",
                f"results/tables/qwen3_{size}_arith_two_step_span_patching.csv",
            ],
        ]
        print(f"\n===== MODEL: {model_id} =====", flush=True)
        for cmd in steps:
            print(f"\n=== STEP: {' '.join(cmd)} ===", flush=True)
            subprocess.run(cmd, cwd="/root", check=True)
            sync_outputs()
            print(f"=== STEP DONE: {size} {cmd[3] if len(cmd) > 3 else 'span'} (outputs synced) ===", flush=True)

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
def main(sizes: str):
    from pathlib import Path

    size_list = [s.strip().lower() for s in sizes.split(",") if s.strip()]
    artifacts = run_mech.remote(size_list)
    for rel, text in artifacts.items():
        path = Path(rel)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        print(f"wrote {rel}")
    print(f"\n{len(artifacts)} artifacts written locally.")
