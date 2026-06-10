"""Join Qwen3 arithmetic-update probe and patching results into one report.

Run after:
  - GPU phase (screen-behavior, collect-activations, patch, patch-control)
  - local probes (cesr probes --config configs/qwen3_arithmetic_update.yaml)

Produces results/qwen3_arithmetic_update_mech_report.md with:
  - probe decodability by position/layer for the key targets
  - residual patching summary with patched-prediction-equals-clean rates
  - the specificity control
  - the pre-registered overwrite-signature checks
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

PROBES_CSV = "results/tables/qwen3_arithmetic_update_probes.csv"
PATCH_CSV = "results/tables/qwen3_arithmetic_update_patching.csv"
CONTROL_CSV = "results/tables/qwen3_arithmetic_update_control_patching.csv"
OUT_MD = "results/qwen3_arithmetic_update_mech_report.md"

KEY_TARGETS = ["target_x", "target_final_output"]


def probe_table(probes: pd.DataFrame) -> pd.DataFrame:
    df = probes[probes["target"].isin(KEY_TARGETS)]
    agg = (
        df.groupby(["target", "position", "layer"])
        .agg(
            mean_accuracy=("accuracy", "mean"),
            min_accuracy=("accuracy", "min"),
            mean_majority=("majority_accuracy", "mean"),
            mean_shuffled=("shuffled_accuracy", "mean"),
            mean_random_act=("random_activation_accuracy", "mean"),
            n_eval_splits=("eval_split", "nunique"),
        )
        .reset_index()
    )
    return agg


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


def signature_checks(main: pd.DataFrame, control: pd.DataFrame) -> list[str]:
    def best(df: pd.DataFrame, position: str, col: str = "median_rescue") -> float:
        sub = df[df["position"] == position]
        return float(sub[col].max()) if not sub.empty else float("nan")

    lines = []
    checks = [
        ("after_line_1 max median rescue ~ 0 (stale state not causal for answer)", best(main, "after_line_1"), "low"),
        ("after_line_2 max median rescue > 0 (computed state causal)", best(main, "after_line_2"), "high"),
        ("after_print max median rescue", best(main, "after_print"), "info"),
        ("answer max median rescue (late readout)", best(main, "answer"), "high"),
        ("control: after_instruction max median rescue ~ 0", best(control, "after_instruction"), "low"),
        ("control: after_line_1 max median rescue ~ 0", best(control, "after_line_1"), "low"),
        ("control: after_line_2 max median rescue > 0", best(control, "after_line_2"), "high"),
    ]
    for label, value, expectation in checks:
        lines.append(f"- {label}: **{value:.3f}** (expected {expectation})")
    return lines


def main() -> None:
    probes = pd.read_csv(PROBES_CSV)
    patch_rows = pd.read_csv(PATCH_CSV)
    control_rows = pd.read_csv(CONTROL_CSV)

    agg = probe_table(probes)
    best = best_probe_rows(agg)
    main_summary = patch_summary(patch_rows)
    control_summary = patch_summary(control_rows)

    n_pairs = patch_rows["pair_id"].nunique()
    n_valid = patch_rows[(patch_rows["skipped"] == False) & (patch_rows["valid_ld_delta"] == True)]["pair_id"].nunique()  # noqa: E712
    n_skipped = int(patch_rows[patch_rows["skipped"] == True].shape[0])  # noqa: E712

    parts = [
        "# Qwen3 Arithmetic-Update Mechanistic Results\n",
        "Model: `Qwen/Qwen3-Coder-30B-A3B-Instruct` (BF16, Transformers, A100-80GB via Modal).\n",
        "Task: `x = a; x = x + b; print(x)` — the final value `a + b` is never visible in the prompt.\n",
        f"\nPatching pairs: {n_pairs} used, {n_valid} with valid logit-difference denominators, "
        f"{n_skipped} skipped cells (token position mismatch).\n",
        "\n## Best probe per target x position (mean over 4 held-out splits)\n",
        best.to_markdown(index=False),
        "\n\n## Probe decodability, key targets, all sites\n",
        agg.to_markdown(index=False),
        "\n\n## Residual patching (main, 60 pairs)\n",
        main_summary.to_markdown(index=False),
        "\n\n## Residual patching (specificity control, 30 pairs, + after_instruction)\n",
        control_summary.to_markdown(index=False),
        "\n\n## Pre-registered signature checks\n",
        "\n".join(signature_checks(main_summary, control_summary)),
        "\n",
    ]
    Path(OUT_MD).write_text("".join(parts), encoding="utf-8")
    print(f"wrote {OUT_MD}")
    print("\n".join(signature_checks(main_summary, control_summary)))


if __name__ == "__main__":
    main()
