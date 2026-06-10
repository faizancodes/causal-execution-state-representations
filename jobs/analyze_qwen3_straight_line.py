"""Join Qwen3 straight-line probe and patching results into one report.

Decisive readouts for the 3-step task (x = x0; x = f(x); x = g(x); print(x)):

1. State-vs-answer probes at after_line_2: target_x decodes the intermediate
   value x1, target_final_output decodes x2 — different numbers for most
   examples, so the two probes dissociate state from answer.
2. Patch-through-line-3: pairs differ only in line 1, lines 2-3 are shared.
   A rescue at after_line_1 or after_line_2 means the transplanted state was
   pushed through the remaining shared computation. patched_pred == clean
   letter at after_line_2 is exactly "the model applied line 3 to the
   transplanted x1".

Run after the Modal GPU phase and local probes.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

PROBES_CSV = "results/tables/qwen3_straight_line_probes.csv"
PATCH_CSV = "results/tables/qwen3_straight_line_patching.csv"
CONTROL_CSV = "results/tables/qwen3_straight_line_control_patching.csv"
META_CSV = "activations/qwen3_straight_line/metadata.csv"
OUT_MD = "results/qwen3_straight_line_mech_report.md"

KEY_TARGETS = ["target_x", "target_final_output"]


def probe_table(probes: pd.DataFrame) -> pd.DataFrame:
    df = probes[probes["target"].isin(KEY_TARGETS)]
    return (
        df.groupby(["target", "position", "layer"])
        .agg(
            mean_accuracy=("accuracy", "mean"),
            mean_majority=("majority_accuracy", "mean"),
            mean_shuffled=("shuffled_accuracy", "mean"),
        )
        .reset_index()
    )


def best_probe_rows(agg: pd.DataFrame) -> pd.DataFrame:
    idx = agg.groupby(["target", "position"])["mean_accuracy"].idxmax()
    return agg.loc[idx].sort_values(["target", "position"]).reset_index(drop=True)


def patch_summary(rows: pd.DataFrame) -> pd.DataFrame:
    valid = rows[(rows["skipped"] == False) & (rows["valid_ld_delta"] == True)].copy()  # noqa: E712
    valid["patched_pred_eq_clean"] = valid["patched_predicted_letter"] == valid["clean_letter"]
    return (
        valid.groupby(["position", "layer"])
        .agg(
            n=("pair_id", "count"),
            mean_rescue=("rescue_fraction", "mean"),
            median_rescue=("rescue_fraction", "median"),
            patched_eq_clean_rate=("patched_pred_eq_clean", "mean"),
        )
        .reset_index()
        .sort_values(["position", "layer"])
    )


def best_by_position(df: pd.DataFrame, col: str = "median_rescue") -> pd.DataFrame:
    return df.loc[df.groupby("position")[col].idxmax()].sort_values("position")


def main() -> None:
    probes = pd.read_csv(PROBES_CSV)
    patch_rows = pd.read_csv(PATCH_CSV)
    control_rows = pd.read_csv(CONTROL_CSV)
    meta = pd.read_csv(META_CSV)

    agg = probe_table(probes)
    best_probes = best_probe_rows(agg)
    main_summary = patch_summary(patch_rows)
    control_summary = patch_summary(control_rows)

    # Collision rate: examples where intermediate x1 happens to equal the final
    # output (dilutes the state-vs-answer dissociation; reported, not excluded).
    line2 = meta[(meta["position"] == "after_line_2") & meta["target_x"].notna()].drop_duplicates("example_id")
    collision_rate = float((line2["target_x"] == line2["target_final_output"]).mean())

    n_pairs = patch_rows["pair_id"].nunique()
    n_valid = patch_rows[(patch_rows["skipped"] == False) & (patch_rows["valid_ld_delta"] == True)]["pair_id"].nunique()  # noqa: E712
    n_skipped = int(patch_rows["skipped"].sum())

    def best(df: pd.DataFrame, position: str) -> float:
        sub = df[df["position"] == position]
        return float(sub["median_rescue"].max()) if not sub.empty else float("nan")

    checks = [
        ("after_line_1 max median rescue (state from line 1, recomputed through lines 2-3)", best(main_summary, "after_line_1")),
        ("after_line_2 max median rescue (DECISIVE: x1 pushed through shared line 3)", best(main_summary, "after_line_2")),
        ("after_line_3 max median rescue (post-computation state)", best(main_summary, "after_line_3")),
        ("after_print max median rescue", best(main_summary, "after_print")),
        ("answer max median rescue (late readout)", best(main_summary, "answer")),
        ("control after_instruction max median rescue (prefix-identical: vacuously ~0 by construction)", best(control_summary, "after_instruction")),
    ]
    check_lines = [f"- {label}: **{value:.3f}**" for label, value in checks]

    parts = [
        "# Qwen3 Straight-Line (3-Step) Mechanistic Results\n",
        "Model: `Qwen/Qwen3-Coder-30B-A3B-Instruct` (BF16, Transformers, A100-80GB via Modal).\n",
        "Task: `x = x0; x = f(x); x = g(x); print(x)` mod 10. Pairs differ ONLY in line 1; lines 2-3 shared.\n",
        f"\nIntermediate-equals-final collision rate (x1 == x2): {collision_rate:.3f} of examples.\n",
        f"\nPatching pairs: {n_pairs} used, {n_valid} valid, {n_skipped} skipped cells.\n",
        "\n## Best probe per target x position (mean over 4 held-out splits)\n",
        best_probes.to_markdown(index=False),
        "\n\n## Residual patching (main, 60 pairs) — best layer per position\n",
        best_by_position(main_summary).to_markdown(index=False),
        "\n\n## Residual patching, all sites (main)\n",
        main_summary.to_markdown(index=False),
        "\n\n## Residual patching (control, 30 pairs, + after_instruction)\n",
        control_summary.to_markdown(index=False),
        "\n\n## Signature checks\n",
        "\n".join(check_lines),
        "\n\nNote: with divergence at line 1, every program position is post-divergence and "
        "informative; only `after_instruction` precedes the divergence and is a "
        "by-construction zero (identical prefix activations).\n",
    ]
    Path(OUT_MD).write_text("".join(parts), encoding="utf-8")
    print(f"wrote {OUT_MD}")
    print("\n".join(check_lines))


if __name__ == "__main__":
    main()
