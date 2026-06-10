"""Join Qwen3 depth-2 addition probe and patching results into one report.

Task: x = a; x = x + b; x = x + c; print(x), a+b+c <= 9, all nonzero.
Pairs differ only in line 1 (a); lines 2-3 (b, c) shared.

Decisive readouts:
1. State-vs-answer probes at after_line_2: target_x = a+b (intermediate),
   target_final_output = a+b+c — ALWAYS different values (c >= 1), zero
   collisions by construction.
2. Patch-through-line-3: rescue at after_line_1/after_line_2 requires the
   transplanted state to be pushed through the remaining shared additions.
   patched_pred == clean letter at after_line_2 means line 3 (+c) was applied
   to the transplanted intermediate.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

PROBES_CSV = "results/tables/qwen3_arith_two_step_probes.csv"
PATCH_CSV = "results/tables/qwen3_arith_two_step_patching.csv"
CONTROL_CSV = "results/tables/qwen3_arith_two_step_control_patching.csv"
OUT_MD = "results/qwen3_arith_two_step_mech_report.md"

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


def main() -> None:
    probes = pd.read_csv(PROBES_CSV)
    patch_rows = pd.read_csv(PATCH_CSV)
    control_rows = pd.read_csv(CONTROL_CSV)

    agg = probe_table(probes)
    best_probes = best_probe_rows(agg)
    main_summary = patch_summary(patch_rows)
    control_summary = patch_summary(control_rows)

    n_pairs = patch_rows["pair_id"].nunique()
    n_valid = patch_rows[(patch_rows["skipped"] == False) & (patch_rows["valid_ld_delta"] == True)]["pair_id"].nunique()  # noqa: E712
    n_skipped = int(patch_rows["skipped"].sum())

    def best(df: pd.DataFrame, position: str) -> float:
        sub = df[df["position"] == position]
        return float(sub["median_rescue"].max()) if not sub.empty else float("nan")

    checks = [
        ("after_line_1 max median rescue (a recomputed through +b, +c)", best(main_summary, "after_line_1")),
        ("after_line_2 max median rescue (DECISIVE: a+b pushed through shared +c)", best(main_summary, "after_line_2")),
        ("after_line_3 max median rescue (post-computation state)", best(main_summary, "after_line_3")),
        ("after_print max median rescue", best(main_summary, "after_print")),
        ("answer max median rescue (late readout)", best(main_summary, "answer")),
        ("control after_instruction max median rescue (prefix-identical: vacuously ~0)", best(control_summary, "after_instruction")),
    ]
    check_lines = [f"- {label}: **{value:.3f}**" for label, value in checks]

    parts = [
        "# Qwen3 Depth-2 Addition (arithmetic_update_two_step) Mechanistic Results\n",
        "Model: `Qwen/Qwen3-Coder-30B-A3B-Instruct` (BF16, Transformers, A100-80GB via Modal).\n",
        "Task: `x = a; x = x + b; x = x + c; print(x)`, nonzero operands, a+b+c <= 9. "
        "Intermediate a+b never equals final a+b+c (zero state-vs-answer collisions).\n",
        f"\nPatching pairs: {n_pairs} used, {n_valid} valid, {n_skipped} skipped cells.\n",
        "\n## Best probe per target x position (mean over 4 held-out splits)\n",
        best_probes.to_markdown(index=False),
        "\n\n## Probe decodability, key targets, all sites\n",
        agg.to_markdown(index=False),
        "\n\n## Residual patching (main, 60 pairs)\n",
        main_summary.to_markdown(index=False),
        "\n\n## Residual patching (control, 30 pairs, + after_instruction)\n",
        control_summary.to_markdown(index=False),
        "\n\n## Signature checks\n",
        "\n".join(check_lines),
        "\n\nNote: pairs diverge at line 1, so all program positions are post-divergence "
        "and informative; only `after_instruction` is a by-construction zero.\n",
    ]
    Path(OUT_MD).write_text("".join(parts), encoding="utf-8")
    print(f"wrote {OUT_MD}")
    print("\n".join(check_lines))


if __name__ == "__main__":
    main()
