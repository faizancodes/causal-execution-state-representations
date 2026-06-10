"""Headline figures for the Qwen3 execution-state results (plan §17).

Figure 1 (probe heatmap): layer x position probe accuracy.
  Panel A: depth-1 task, final value.
  Panel B: depth-2 task, running value (target_x) — the execution trace.
  Panel C: depth-2 task, final answer — appears only after line 3.

Figure 2 (patching heatmap): layer x position median rescue fraction.
  Panel A: depth-1 (shows the layer-25->30 causal cliff at after_line_2).
  Panel B: depth-2 (shows line-1 rescue vs line-2 bypass).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

FIG_DIR = Path("results/figures")

D1_PROBES = "results/tables/qwen3_arithmetic_update_probes.csv"
D2_PROBES = "results/tables/qwen3_arith_two_step_probes.csv"
D1_PATCH = "results/tables/qwen3_arithmetic_update_patching.csv"
D2_PATCH = "results/tables/qwen3_arith_two_step_patching.csv"

D1_POS = ["after_line_1", "after_line_2", "after_print", "answer"]
D2_POS = ["after_line_1", "after_line_2", "after_line_3", "after_print", "answer"]


def probe_grid(path: str, target: str, positions: list[str]) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df[df["target"] == target]
    grid = df.groupby(["position", "layer"])["accuracy"].mean().reset_index()
    pivot = grid.pivot(index="position", columns="layer", values="accuracy")
    return pivot.reindex(positions)


def patch_grid(path: str, positions: list[str]) -> pd.DataFrame:
    df = pd.read_csv(path)
    valid = df[(df["skipped"] == False) & (df["valid_ld_delta"] == True)]  # noqa: E712
    grid = valid.groupby(["position", "layer"])["rescue_fraction"].median().reset_index()
    pivot = grid.pivot(index="position", columns="layer", values="rescue_fraction")
    return pivot.reindex(positions)


def draw(ax, pivot: pd.DataFrame, title: str, vmin: float, vmax: float, cmap: str) -> None:
    sns.heatmap(
        pivot,
        ax=ax,
        vmin=vmin,
        vmax=vmax,
        cmap=cmap,
        annot=True,
        fmt=".2f",
        annot_kws={"size": 6.5},
        cbar=True,
        linewidths=0.4,
    )
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("layer")
    ax.set_ylabel("")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(17, 3.6))
    draw(axes[0], probe_grid(D1_PROBES, "target_final_output", D1_POS),
         "Depth-1: final value decodability", 0, 1, "viridis")
    draw(axes[1], probe_grid(D2_PROBES, "target_x", D2_POS),
         "Depth-2: running value (execution trace)", 0, 1, "viridis")
    draw(axes[2], probe_grid(D2_PROBES, "target_final_output", D2_POS),
         "Depth-2: final answer (appears after line 3)", 0, 1, "viridis")
    fig.suptitle("Linear probe accuracy by layer and position (mean over 4 held-out splits)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(FIG_DIR / "qwen3_probe_heatmap.png", dpi=300)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 3.6))
    draw(axes[0], patch_grid(D1_PATCH, D1_POS),
         "Depth-1: causal cliff at layers 25→30 (after_line_2)", 0, 1, "rocket_r")
    draw(axes[1], patch_grid(D2_PATCH, D2_POS),
         "Depth-2: line-1 rescue vs line-2 bypass", 0, 1, "rocket_r")
    fig.suptitle("Residual patching: median rescue fraction by layer and position", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(FIG_DIR / "qwen3_patching_heatmap.png", dpi=300)
    plt.close(fig)

    print(f"wrote {FIG_DIR / 'qwen3_probe_heatmap.png'}")
    print(f"wrote {FIG_DIR / 'qwen3_patching_heatmap.png'}")


if __name__ == "__main__":
    main()
