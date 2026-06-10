"""Scaling analysis: is the execution-state bypass scale-dependent?

Aggregates, per model: probe decodability of the running value at after_line_2,
single-token and full-span line-2 rescue (state use), line-1 rescue
(recompute-from-source), and answer-position rescue. Produces a table and the
scaling figure (rescue vs parameters).

Run after the scale autopilot finishes and per-size CSVs are downloaded.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

T = "results/tables"

MODELS = [
    # key, label, params(B), family, patch csv prefix
    ("4b", "Qwen3-4B", 4.0, "Qwen3 dense", f"{T}/qwen3_4b_arith_two_step"),
    ("8b", "Qwen3-8B", 8.2, "Qwen3 dense", f"{T}/qwen3_8b_arith_two_step"),
    ("14b", "Qwen3-14B", 14.8, "Qwen3 dense", f"{T}/qwen3_14b_arith_two_step"),
    ("32b", "Qwen3-32B", 32.8, "Qwen3 dense", f"{T}/qwen3_32b_arith_two_step"),
    ("30b_moe", "Qwen3-Coder-30B (MoE)", 30.5, "Qwen3 MoE", f"{T}/qwen3_arith_two_step"),
    ("phi4", "phi-4 (14B)", 14.7, "Microsoft dense", f"{T}/phi4_arith_two_step"),
]

OUT_CSV = f"{T}/scaling_summary.csv"
OUT_MD = "results/scaling_report.md"
OUT_FIG = "results/figures/scaling_rescue_vs_size.png"


def best_med(path: str, group_col: str, key) -> float:
    p = Path(path)
    if not p.exists():
        return float("nan")
    df = pd.read_csv(p)
    valid = df[(df["skipped"] == False) & (df["valid_ld_delta"] == True)]  # noqa: E712
    sub = valid[valid[group_col] == key]
    if sub.empty:
        return float("nan")
    return float(sub.groupby("layer")["rescue_fraction"].median().max())


def probe_line2(path: str, target: str) -> float:
    p = Path(path)
    if not p.exists():
        return float("nan")
    df = pd.read_csv(p)
    sub = df[(df["position"] == "after_line_2") & (df["target"] == target)]
    if sub.empty:
        return float("nan")
    return float(sub.groupby("layer")["accuracy"].mean().max())


def main() -> None:
    rows = []
    for key, label, params, family, prefix in MODELS:
        rows.append(
            {
                "model": label,
                "params_b": params,
                "family": family,
                "probe_x_line2": probe_line2(f"{prefix}_probes.csv", "target_x"),
                "probe_final_line2": probe_line2(f"{prefix}_probes.csv", "target_final_output"),
                "rescue_line1": best_med(f"{prefix}_patching.csv", "position", "after_line_1"),
                "rescue_line2": best_med(f"{prefix}_patching.csv", "position", "after_line_2"),
                "rescue_answer": best_med(f"{prefix}_patching.csv", "position", "answer"),
                "span_line2": best_med(f"{prefix}_span_patching.csv", "condition", "span_line2"),
                "span_line3": best_med(f"{prefix}_span_patching.csv", "condition", "span_line3"),
            }
        )
    df = pd.DataFrame(rows)
    Path(OUT_CSV).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)

    dense = df[df["family"] == "Qwen3 dense"].sort_values("params_b")
    others = df[df["family"] != "Qwen3 dense"]
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.plot(dense["params_b"], dense["rescue_line1"], "o-", color="#2563eb", label="line-1 rescue (recompute from source)")
    ax.plot(dense["params_b"], dense["span_line2"], "s-", color="#d97706", label="line-2 SPAN rescue (state use, full line)")
    ax.plot(dense["params_b"], dense["rescue_line2"], "^-", color="#dc2626", label="line-2 token rescue (state use)")
    ax.plot(dense["params_b"], dense["probe_x_line2"], "d--", color="#059669", alpha=0.7, label="line-2 probe accuracy (state readable)")
    for _, r in others.iterrows():
        ax.scatter([r["params_b"]], [r["rescue_line2"]], marker="^", color="#dc2626", edgecolors="k", zorder=5)
        ax.scatter([r["params_b"]], [r["rescue_line1"]], marker="o", color="#2563eb", edgecolors="k", zorder=5)
        ax.annotate(r["model"].split(" ")[0], (r["params_b"], max(r["rescue_line1"] - 0.07, 0.02)), fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel("parameters (billions, log scale)")
    ax.set_ylabel("best median rescue / probe accuracy")
    ax.set_title("Execution-state bypass vs model scale (depth-2 addition task)")
    ax.set_ylim(-0.05, 1.1)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9, loc="center right")
    fig.tight_layout()
    fig.savefig(OUT_FIG, dpi=300)

    md = (
        "# Scaling analysis: bypass vs model size\n\n"
        "Depth-2 addition task, same frozen dataset/pairs/protocol for every model.\n\n"
        + df.round(3).to_markdown(index=False)
        + f"\n\nFigure: `{OUT_FIG}`. Behavior ladder: 1.7B fails the gate (44.5%/41.2%); "
        "4B-32B dense, 30B MoE, and phi-4 pass.\n"
    )
    Path(OUT_MD).write_text(md, encoding="utf-8")
    print(df.round(3).to_string(index=False))
    print(f"\nwrote {OUT_CSV}, {OUT_MD}, {OUT_FIG}")


if __name__ == "__main__":
    main()
