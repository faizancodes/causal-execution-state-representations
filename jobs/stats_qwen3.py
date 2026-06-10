"""Uncertainty quantification for the Qwen3 patching results (plan §16).

For every (task, position, layer) cell over valid pairs:
  - median rescue with bootstrap 95% CI of the median (resampling pairs)
  - mean rescue with bootstrap 95% CI of the mean
  - paired Wilcoxon signed-rank test of ld_patched vs ld_corrupt across pairs
    (does the patch move the logit difference toward clean?)

Plus one per-task baseline check: Wilcoxon of ld_clean vs ld_corrupt
(corruption genuinely moves the metric — denominator validity).

Outputs results/tables/qwen3_patching_stats.csv and a markdown summary of the
headline sites.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

TASKS = {
    "depth1_arith_update": "results/tables/qwen3_arithmetic_update_patching.csv",
    "depth1_control": "results/tables/qwen3_arithmetic_update_control_patching.csv",
    "depth2_two_step": "results/tables/qwen3_arith_two_step_patching.csv",
    "depth2_control": "results/tables/qwen3_arith_two_step_control_patching.csv",
}

OUT_CSV = "results/tables/qwen3_patching_stats.csv"
OUT_MD = "results/qwen3_patching_stats.md"

N_BOOT = 10_000
SEED = 0


def boot_ci(values: np.ndarray, statistic, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(N_BOOT, len(values)))
    samples = statistic(values[idx], axis=1)
    return float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975))


def main() -> None:
    rows = []
    baseline_rows = []
    for task, path in TASKS.items():
        df = pd.read_csv(path)
        valid = df[(df["skipped"] == False) & (df["valid_ld_delta"] == True)].copy()  # noqa: E712

        per_pair = valid.drop_duplicates("pair_id")
        w_base = sps.wilcoxon(per_pair["ld_clean"], per_pair["ld_corrupt"])
        baseline_rows.append(
            {
                "task": task,
                "n_pairs": len(per_pair),
                "median_ld_clean": float(per_pair["ld_clean"].median()),
                "median_ld_corrupt": float(per_pair["ld_corrupt"].median()),
                "wilcoxon_stat": float(w_base.statistic),
                "wilcoxon_p": float(w_base.pvalue),
            }
        )

        for (position, layer), group in valid.groupby(["position", "layer"]):
            vals = group["rescue_fraction"].to_numpy(dtype=float)
            vals = vals[np.isfinite(vals)]
            if len(vals) < 5:
                continue
            med_lo, med_hi = boot_ci(vals, np.median, SEED)
            mean_lo, mean_hi = boot_ci(vals, np.mean, SEED + 1)
            try:
                w = sps.wilcoxon(group["ld_patched"], group["ld_corrupt"])
                w_stat, w_p = float(w.statistic), float(w.pvalue)
            except ValueError:
                w_stat, w_p = float("nan"), float("nan")
            rows.append(
                {
                    "task": task,
                    "position": position,
                    "layer": int(layer),
                    "n_pairs": len(vals),
                    "median_rescue": float(np.median(vals)),
                    "median_ci_lo": med_lo,
                    "median_ci_hi": med_hi,
                    "mean_rescue": float(np.mean(vals)),
                    "mean_ci_lo": mean_lo,
                    "mean_ci_hi": mean_hi,
                    "wilcoxon_patched_vs_corrupt_stat": w_stat,
                    "wilcoxon_patched_vs_corrupt_p": w_p,
                }
            )

    out = pd.DataFrame(rows)
    Path(OUT_CSV).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_CSV, index=False)
    baselines = pd.DataFrame(baseline_rows)

    headline = pd.concat(
        [
            out[(out.task == "depth1_arith_update") & (out.position == "after_line_2") & (out.layer.isin([0, 25, 30]))],
            out[(out.task == "depth1_arith_update") & (out.position == "answer") & (out.layer == 47)],
            out[(out.task == "depth2_two_step") & (out.position == "after_line_1") & (out.layer == 0)],
            out[(out.task == "depth2_two_step") & (out.position == "after_line_2") & (out.layer.isin([20]))],
            out[(out.task == "depth2_two_step") & (out.position == "answer") & (out.layer == 47)],
        ]
    )
    cols = ["task", "position", "layer", "n_pairs", "median_rescue", "median_ci_lo", "median_ci_hi", "wilcoxon_patched_vs_corrupt_p"]
    md = (
        "# Patching uncertainty summary (bootstrap 95% CIs, Wilcoxon paired tests)\n\n"
        "## Baseline validity (ld_clean vs ld_corrupt per task)\n\n"
        + baselines.to_markdown(index=False)
        + "\n\n## Headline sites\n\n"
        + headline[cols].round(4).to_markdown(index=False)
        + "\n\nFull table: `results/tables/qwen3_patching_stats.csv`.\n"
    )
    Path(OUT_MD).write_text(md, encoding="utf-8")
    print(f"wrote {OUT_CSV} ({len(out)} cells) and {OUT_MD}")
    print(headline[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
