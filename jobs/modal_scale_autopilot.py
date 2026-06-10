"""Scale-dependence experiment, fully server-side (laptop-independent).

One detached Modal function runs the ENTIRE pipeline:

  1. Behavior screens: Qwen3 dense ladder (1.7B/4B/8B/14B/32B) on both frozen
     gates (configs/scale_screen_depth{1,2}.yaml).
  2. Gate decision in-container: passers = gate_pass True on BOTH tasks.
  3. For each passer (ascending size): generate depth-2 mech configs
     in-container, then collect-activations -> probes -> patch -> control
     patch -> span patching.

Every step syncs results/activations to the cesr-results volume under
scale_autopilot/ and commits, so all artifacts are durable server-side; the
local client is only a convenience and may disconnect at any time
(launched with `modal run --detach`).

Launch:
    .venv/bin/python -m modal run --detach jobs/modal_scale_autopilot.py

Recover after a disconnect:
    .venv/bin/python -m modal app list
    .venv/bin/python -m modal volume ls cesr-results scale_autopilot/results/tables
"""

from __future__ import annotations

import modal

APP_NAME = "cesr-scale-autopilot"
RUN_PREFIX = "scale_autopilot"

# candidate_name in the screen summaries -> (file tag, HF model id)
LADDER = {
    "qwen3_1_7b_dense": ("1_7b", "Qwen/Qwen3-1.7B"),
    "qwen3_4b_dense": ("4b", "Qwen/Qwen3-4B"),
    "qwen3_8b_dense": ("8b", "Qwen/Qwen3-8B"),
    "qwen3_14b_dense": ("14b", "Qwen/Qwen3-14B"),
    "qwen3_32b_dense": ("32b", "Qwen/Qwen3-32B"),
}

MECH_CONFIG_TEMPLATE = """run_id: qwen3_{tag}_arith_two_step{suffix}
seed: 83

dataset:
  path: data/processed/qwen3_arith_two_step_examples.jsonl
  pairs_path: data/processed/qwen3_arith_two_step_pairs.jsonl
  families: ["arithmetic_update_two_step"]
  n_train_per_family: 160
  n_test_per_family: 100
  n_pairs_per_family: 80
  prompt_style: strict_mc

model:
  model_id: {model_id}
  device: cuda
  device_map: auto
  dtype: bfloat16
  local_files_only: false
  trust_remote_code: false
  score_leading_space_letters: false

experiment:
  max_examples: 360
  max_pairs: {max_pairs}
  layers: every_5
  positions:
{positions}
  train_split: train_random
  eval_splits: ["test_random", "test_var", "test_template", "test_format"]
  patch_component: resid_post
  min_ld_delta: 0.25

outputs:
  behavior_csv: results/tables/qwen3_{tag}_arith_two_step_behavior.csv
  activations_dir: activations/qwen3_{tag}_arith_two_step
  probes_csv: results/tables/qwen3_{tag}_arith_two_step_probes.csv
  patching_csv: results/tables/qwen3_{tag}_arith_two_step{suffix}_patching.csv
  report_md: results/qwen3_{tag}_arith_two_step{suffix}_report.md
"""

MAIN_POSITIONS = "    - after_line_1\n    - after_line_2\n    - after_line_3\n    - after_print\n    - answer"
CONTROL_POSITIONS = "    - after_instruction\n" + MAIN_POSITIONS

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
    timeout=10 * 60 * 60,
    volumes={"/cache": hf_cache_vol, "/results": results_vol},
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
def run_autopilot() -> dict[str, str]:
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

    def run_step(cmd: list[str]) -> None:
        print(f"\n=== STEP: {' '.join(cmd)} ===", flush=True)
        subprocess.run(cmd, cwd="/root", check=True)
        sync_outputs()
        print(f"=== STEP DONE: {' '.join(cmd[-2:])} (outputs synced) ===", flush=True)

    # Phase 1: screens
    for config in ("configs/scale_screen_depth1.yaml", "configs/scale_screen_depth2.yaml"):
        run_step([sys.executable, "-m", "cesr.cli", "screen-behavior", "--config", config])

    # Phase 2: gate decision in-container
    d1 = pd.read_csv("/root/results/tables/scale_screen_depth1_summary.csv").set_index("candidate_name")
    d2 = pd.read_csv("/root/results/tables/scale_screen_depth2_summary.csv").set_index("candidate_name")
    passers = []
    for name, (tag, model_id) in LADDER.items():
        p1 = bool(d1.loc[name, "gate_pass"]) if name in d1.index else False
        p2 = bool(d2.loc[name, "gate_pass"]) if name in d2.index else False
        acc1 = float(d1.loc[name, "accuracy_overall"]) if name in d1.index else float("nan")
        acc2 = float(d2.loc[name, "accuracy_overall"]) if name in d2.index else float("nan")
        verdict = "PASS-BOTH" if (p1 and p2) else ("PASS-D1-ONLY" if p1 else "FAIL")
        print(f"=== GATE {name}: d1={acc1:.3f}({p1}) d2={acc2:.3f}({p2}) -> {verdict} ===", flush=True)
        if p1 and p2:
            passers.append((tag, model_id))

    if not passers:
        print("=== GATE: no model passed both gates; mechanistic phase skipped ===", flush=True)

    # Phase 3: depth-2 mech recipe per passer (ascending size = LADDER order)
    gen_dir = Path("/root/configs_gen")
    gen_dir.mkdir(exist_ok=True)
    for tag, model_id in passers:
        print(f"\n===== MECH MODEL: {model_id} ({tag}) =====", flush=True)
        main_cfg = gen_dir / f"qwen3_{tag}_arith_two_step.yaml"
        ctrl_cfg = gen_dir / f"qwen3_{tag}_arith_two_step_control.yaml"
        main_cfg.write_text(
            MECH_CONFIG_TEMPLATE.format(tag=tag, suffix="", model_id=model_id, max_pairs=60, positions=MAIN_POSITIONS),
            encoding="utf-8",
        )
        ctrl_cfg.write_text(
            MECH_CONFIG_TEMPLATE.format(tag=tag, suffix="_control", model_id=model_id, max_pairs=30, positions=CONTROL_POSITIONS),
            encoding="utf-8",
        )
        run_step([sys.executable, "-m", "cesr.cli", "collect-activations", "--config", str(main_cfg)])
        run_step([sys.executable, "-m", "cesr.cli", "probes", "--config", str(main_cfg)])
        run_step([sys.executable, "-m", "cesr.cli", "patch", "--config", str(main_cfg)])
        run_step([sys.executable, "-m", "cesr.cli", "patch", "--config", str(ctrl_cfg)])
        run_step(
            [
                sys.executable,
                "jobs/qwen3_span_patch.py",
                "--model-id",
                model_id,
                "--out-csv",
                f"results/tables/qwen3_{tag}_arith_two_step_span_patching.csv",
            ]
        )
        print(f"===== MECH DONE: {tag} =====", flush=True)

    artifacts: dict[str, str] = {}
    base = Path("/root/results")
    for path in base.rglob("*"):
        if path.is_file() and path.suffix != ".npy" and path.stat().st_size < 5_000_000:
            artifacts[str(path.relative_to("/root"))] = path.read_text(encoding="utf-8")
    return artifacts


@app.local_entrypoint()
def main():
    from pathlib import Path

    artifacts = run_autopilot.remote()
    for rel, text in artifacts.items():
        path = Path(rel)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        print(f"wrote {rel}")
    print(f"\n{len(artifacts)} artifacts written locally.")
