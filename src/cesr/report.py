from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from cesr.io import ensure_parent


def primary_family(config: dict[str, Any]) -> str:
    families = config.get("dataset", {}).get("families") or []
    if families:
        return str(families[0])
    return "straight_line"


def maybe_read(path: str) -> pd.DataFrame | None:
    p = Path(path)
    if not p.exists():
        return None
    return pd.read_csv(p)


def plot_probe_heatmap(config: dict[str, Any], probes: pd.DataFrame) -> str | None:
    if probes is None or probes.empty:
        return None
    family = primary_family(config)
    subset = probes[
        (probes["target"] == "target_x")
        & (probes["task_family"] == family)
        & (probes["eval_split"] == "test_random")
    ]
    if subset.empty:
        return None
    pivot = subset.pivot_table(index="position", columns="layer", values="accuracy", aggfunc="mean")
    fig_path = Path("results/figures") / f"{config['run_id']}_probe_x_heatmap.png"
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(10, 4))
    sns.heatmap(pivot, vmin=0, vmax=1, annot=True, fmt=".2f", cmap="viridis")
    plt.title(f"Probe accuracy for current x: {family} / test_random")
    plt.tight_layout()
    plt.savefig(fig_path, dpi=180)
    plt.close()
    return str(fig_path)


def plot_patching_heatmap(config: dict[str, Any], patching: pd.DataFrame) -> str | None:
    if patching is None or patching.empty or "rescue_fraction" not in patching:
        return None
    family = primary_family(config)
    subset = patching[
        (patching["task_family"] == family)
        & (patching["skipped"] == False)  # noqa: E712
        & (patching.get("valid_ld_delta", True) == True)  # noqa: E712
    ]
    if subset.empty:
        return None
    pivot = subset.pivot_table(index="position", columns="layer", values="rescue_fraction", aggfunc="mean")
    fig_path = Path("results/figures") / f"{config['run_id']}_patching_heatmap.png"
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(10, 4))
    sns.heatmap(pivot, center=0, annot=True, fmt=".2f", cmap="coolwarm")
    plt.title(f"Mean rescue fraction: {family} clean to corrupt patching")
    plt.tight_layout()
    plt.savefig(fig_path, dpi=180)
    plt.close()
    return str(fig_path)


def write_report(config: dict[str, Any]) -> str:
    behavior = maybe_read(config["outputs"]["behavior_csv"].replace(".csv", "_summary.csv"))
    probes = maybe_read(config["outputs"]["probes_csv"])
    patching = maybe_read(config["outputs"]["patching_csv"])
    probe_fig = plot_probe_heatmap(config, probes) if probes is not None else None
    patch_fig = plot_patching_heatmap(config, patching) if patching is not None else None

    lines = [
        f"# CESR Run Report: {config['run_id']}",
        "",
        f"Model: `{config['model']['model_id']}`",
        "",
        "## Behavioral Summary",
        "",
    ]
    if behavior is None or behavior.empty:
        lines.append("Behavioral results were not found.")
    else:
        lines.append(behavior.to_markdown(index=False))
    lines += ["", "## Probe Summary", ""]
    if probes is None or probes.empty:
        lines.append("Probe results were not found.")
    else:
        top = probes.sort_values("accuracy", ascending=False).head(20)
        lines.append(top.to_markdown(index=False))
    lines += ["", "## Patching Summary", ""]
    if patching is None or patching.empty:
        lines.append("Patching results were not found.")
    else:
        valid = patching[
            (patching["skipped"] == False)  # noqa: E712
            & (patching.get("valid_ld_delta", True) == True)  # noqa: E712
        ]
        top = valid.sort_values("rescue_fraction", ascending=False).head(20)
        lines.append(top.to_markdown(index=False))
    lines += ["", "## Figures", ""]
    if probe_fig:
        lines.append(f"- Probe heatmap: `{probe_fig}`")
    if patch_fig:
        lines.append(f"- Patching heatmap: `{patch_fig}`")
    lines += [
        "",
        "## Audit Notes",
        "",
        "- Positive causal claims require behavior above chance, state probe generalization, and localized patching rescue that survives answer-letter and state-vs-answer controls.",
        "- Runs on fallback models validate the method but are not evidence about Gemma 4.",
        "- Low or negative patching rescue after successful probes is a decodable-but-not-causal result only after token-position, answer-choice, and final-position patching sanity checks pass.",
        "",
    ]
    out_path = config["outputs"]["report_md"]
    ensure_parent(out_path)
    Path(out_path).write_text("\n".join(lines), encoding="utf-8")
    return out_path
