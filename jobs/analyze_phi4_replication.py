"""Side-by-side replication analysis: phi-4 vs Qwen3 on both frozen tasks.

Replication checks (same harness, same frozen datasets, same seeds):
  R1  depth-1: divergence-line (after_line_2) rescue high; late answer readout;
      after_print ~0; a layer cliff where program-token influence ends.
  R2  depth-2 probes: running value decodable at after_line_2, final answer at
      ~majority there (execution trace without precomputed answer).
  R3  depth-2 patching: line-1 (divergence) rescue >> line-2 (running value).
  R4  depth-2 span: full line-2 span << line-1 span; line-3 span ~0.

Models have different depths (Qwen3 48 layers, phi-4 40), so comparisons use
best-layer-per-position, not layer-by-layer.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

OUT_MD = "results/phi4_replication_report.md"

FILES = {
    ("qwen3", "d1_patch"): "results/tables/qwen3_arithmetic_update_patching.csv",
    ("qwen3", "d2_patch"): "results/tables/qwen3_arith_two_step_patching.csv",
    ("qwen3", "d2_span"): "results/tables/qwen3_arith_two_step_span_patching.csv",
    ("qwen3", "d2_probes"): "results/tables/qwen3_arith_two_step_probes.csv",
    ("phi4", "d1_patch"): "results/tables/phi4_arithmetic_update_patching.csv",
    ("phi4", "d2_patch"): "results/tables/phi4_arith_two_step_patching.csv",
    ("phi4", "d2_span"): "results/tables/phi4_arith_two_step_span_patching.csv",
    ("phi4", "d2_probes"): "results/tables/phi4_arith_two_step_probes.csv",
}


def best_rescue_by_position(path: str, group_col: str = "position") -> pd.DataFrame:
    df = pd.read_csv(path)
    valid = df[(df["skipped"] == False) & (df["valid_ld_delta"] == True)].copy()  # noqa: E712
    if "patched_predicted_letter" in valid.columns and "clean_letter" in valid.columns:
        valid["eq_clean"] = valid["patched_predicted_letter"] == valid["clean_letter"]
    elif "patched_eq_clean" in valid.columns:
        valid["eq_clean"] = valid["patched_eq_clean"]
    grid = (
        valid.groupby([group_col, "layer"])
        .agg(median_rescue=("rescue_fraction", "median"), eq_clean=("eq_clean", "mean"))
        .reset_index()
    )
    best = grid.loc[grid.groupby(group_col)["median_rescue"].idxmax()]
    return best.set_index(group_col)[["layer", "median_rescue", "eq_clean"]]


def probe_dissociation(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    key = df[df["target"].isin(["target_x", "target_final_output"])]
    agg = (
        key.groupby(["target", "position", "layer"])
        .agg(acc=("accuracy", "mean"), maj=("majority_accuracy", "mean"))
        .reset_index()
    )
    best = agg.loc[agg.groupby(["target", "position"])["acc"].idxmax()]
    line2 = best[best["position"] == "after_line_2"].set_index("target")
    return line2[["layer", "acc", "maj"]]


def side_by_side(metric_fn, key: str, join_on: str) -> pd.DataFrame:
    q = metric_fn(FILES[("qwen3", key)])
    p = metric_fn(FILES[("phi4", key)])
    return q.add_prefix("qwen3_").join(p.add_prefix("phi4_"), how="outer")


def main() -> None:
    d1 = side_by_side(best_rescue_by_position, "d1_patch", "position")
    d2 = side_by_side(best_rescue_by_position, "d2_patch", "position")
    span = side_by_side(lambda p: best_rescue_by_position(p, group_col="condition"), "d2_span", "condition")
    probes = side_by_side(probe_dissociation, "d2_probes", "target")

    def grab(df, idx, col):
        try:
            return float(df.loc[idx, col])
        except KeyError:
            return float("nan")

    checks = [
        ("R1 depth-1 divergence-line rescue (qwen3 / phi4)",
         grab(d1, "after_line_2", "qwen3_median_rescue"), grab(d1, "after_line_2", "phi4_median_rescue")),
        ("R1 depth-1 after_print ~0 (qwen3 / phi4)",
         grab(d1, "after_print", "qwen3_median_rescue"), grab(d1, "after_print", "phi4_median_rescue")),
        ("R3 depth-2 line-1 rescue (qwen3 / phi4)",
         grab(d2, "after_line_1", "qwen3_median_rescue"), grab(d2, "after_line_1", "phi4_median_rescue")),
        ("R3 depth-2 line-2 rescue — expect weak (qwen3 / phi4)",
         grab(d2, "after_line_2", "qwen3_median_rescue"), grab(d2, "after_line_2", "phi4_median_rescue")),
        ("R4 span line-2 — expect weak (qwen3 / phi4)",
         grab(span, "span_line2", "qwen3_median_rescue"), grab(span, "span_line2", "phi4_median_rescue")),
        ("R4 span line-3 — expect ~0 (qwen3 / phi4)",
         grab(span, "span_line3", "qwen3_median_rescue"), grab(span, "span_line3", "phi4_median_rescue")),
        ("R2 probe acc at line-2: running value (qwen3 / phi4)",
         grab(probes, "target_x", "qwen3_acc"), grab(probes, "target_x", "phi4_acc")),
        ("R2 probe acc at line-2: final answer — expect ~majority (qwen3 / phi4)",
         grab(probes, "target_final_output", "qwen3_acc"), grab(probes, "target_final_output", "phi4_acc")),
    ]
    lines = [f"- {label}: **{q:.3f} / {p:.3f}**" for label, q, p in checks]

    parts = [
        "# phi-4 Replication vs Qwen3 (same harness, same frozen datasets)\n",
        "phi-4: `microsoft/phi-4`, 14B dense, 40 layers, BF16. Behavior gates: depth-1 91.4%/87%, depth-2 84.8%/71% (both PASS).\n",
        "Qwen3: `Qwen/Qwen3-Coder-30B-A3B-Instruct`, 30B MoE, 48 layers. Gates: 97.3%/97% and 84.6%/73%.\n",
        "\n## Depth-1 residual patching, best layer per position\n",
        d1.round(3).to_markdown(),
        "\n\n## Depth-2 residual patching, best layer per position\n",
        d2.round(3).to_markdown(),
        "\n\n## Depth-2 span patching, best layer per condition\n",
        span.round(3).to_markdown(),
        "\n\n## Depth-2 probe dissociation at after_line_2 (best layer, mean over held-out splits)\n",
        probes.round(3).to_markdown(),
        "\n\n## Replication checks\n",
        "\n".join(lines),
        "\n",
    ]
    Path(OUT_MD).write_text("".join(parts), encoding="utf-8")
    print(f"wrote {OUT_MD}")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
