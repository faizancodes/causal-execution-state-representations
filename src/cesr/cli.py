from __future__ import annotations

import argparse
import sys

from cesr.behavior import run_behavior
from cesr.datasets import audit_examples, generate_examples
from cesr.io import load_config, read_jsonl, write_jsonl


def cmd_generate(args) -> int:
    config = load_config(args.config)
    examples, pairs = generate_examples(config)
    write_jsonl(config["dataset"]["path"], examples)
    write_jsonl(config["dataset"]["pairs_path"], pairs)
    print(f"wrote {len(examples)} examples to {config['dataset']['path']}")
    print(f"wrote {len(pairs)} pair rows to {config['dataset']['pairs_path']}")
    return 0


def cmd_verify(args) -> int:
    config = load_config(args.config)
    examples = read_jsonl(config["dataset"]["path"])
    pairs = read_jsonl(config["dataset"]["pairs_path"])
    errors = audit_examples(examples) + audit_examples(pairs)
    pair_errors = []
    by_pair = {}
    for row in pairs:
        by_pair.setdefault(row["pair_id"], {})[row["pair_role"]] = row
    for pair_id, roles in by_pair.items():
        if set(roles) != {"clean", "corrupt"}:
            pair_errors.append(f"{pair_id}: missing clean/corrupt role")
            continue
        clean, corrupt = roles["clean"], roles["corrupt"]
        if clean["choices"] != corrupt["choices"]:
            pair_errors.append(f"{pair_id}: clean/corrupt choices differ")
        if clean["final_output"] == corrupt["final_output"]:
            pair_errors.append(f"{pair_id}: clean/corrupt final outputs match")
        if clean["correct_letter"] == corrupt["correct_letter"]:
            pair_errors.append(f"{pair_id}: clean/corrupt correct letters match")
    errors += pair_errors
    if errors:
        for err in errors[:100]:
            print("ERROR", err)
        print(f"verification failed with {len(errors)} errors")
        return 1
    print(f"verified {len(examples)} examples and {len(pairs) // 2} clean/corrupt pairs")
    return 0


def cmd_behavior(args) -> int:
    config = load_config(args.config)
    run_behavior(config)
    print(f"wrote behavior results to {config['outputs']['behavior_csv']}")
    return 0


def cmd_collect_activations(args) -> int:
    from cesr.activations import collect_activations

    config = load_config(args.config)
    arr, meta = collect_activations(config)
    print(f"wrote activations {arr.shape} and {len(meta)} metadata rows to {config['outputs']['activations_dir']}")
    return 0


def cmd_probes(args) -> int:
    from cesr.probes import train_probes

    config = load_config(args.config)
    df = train_probes(config)
    print(f"wrote {len(df)} probe rows to {config['outputs']['probes_csv']}")
    return 0


def cmd_patch(args) -> int:
    from cesr.patching import run_patching

    config = load_config(args.config)
    df = run_patching(config)
    print(f"wrote {len(df)} patching rows to {config['outputs']['patching_csv']}")
    return 0


def cmd_report(args) -> int:
    from cesr.report import write_report

    config = load_config(args.config)
    path = write_report(config)
    print(f"wrote report to {path}")
    return 0


def cmd_screen_behavior(args) -> int:
    from cesr.screening import run_behavior_screen

    config = load_config(args.config)
    df = run_behavior_screen(config)
    print(f"wrote behavior screen summary with {len(df)} candidates to {config['outputs']['screen_summary_csv']}")
    return 0


def cmd_screen_mlx_behavior(args) -> int:
    from cesr.mlx_screening import run_mlx_behavior_screen

    config = load_config(args.config)
    df = run_mlx_behavior_screen(config)
    print(f"wrote MLX behavior screen summary with {len(df)} candidates to {config['outputs']['screen_summary_csv']}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="CESR experiment harness")
    sub = parser.add_subparsers(dest="command", required=True)
    for name, fn in [
        ("generate", cmd_generate),
        ("verify", cmd_verify),
        ("behavior", cmd_behavior),
        ("collect-activations", cmd_collect_activations),
        ("probes", cmd_probes),
        ("patch", cmd_patch),
        ("report", cmd_report),
        ("screen-behavior", cmd_screen_behavior),
        ("screen-mlx-behavior", cmd_screen_mlx_behavior),
    ]:
        p = sub.add_parser(name)
        p.add_argument("--config", required=True)
        p.set_defaults(func=fn)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
