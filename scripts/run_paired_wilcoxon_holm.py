"""Run paired Wilcoxon tests with Holm family-wise error correction.

The input is the per-initialization RMSE table produced by
``scripts/plot_s2s_statistical_diagnostics.py``.  Each hypothesis compares
GeoGroupS2S with one local baseline for one target window and one variable.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "experiment_logs" / "s2s_paired_sample_rmse.csv"
DEFAULT_OUTPUT_CSV = ROOT / "experiment_logs" / "paired_wilcoxon_holm_results.csv"
DEFAULT_OUTPUT_MD = ROOT / "experiment_logs" / "paired_wilcoxon_holm_results.md"
DEFAULT_CONFIG = (
    ROOT
    / "configs"
    / "geogroups2s_slowclimate.yaml"
)
DEFAULT_CHECKPOINT = (
    ROOT
    / "logs"
    / "GeoGroupS2S_SlowClimate"
    / "lightning_logs"
    / "version_1"
    / "checkpoints"
    / "epoch=2-step=3453.ckpt"
)


def holm_adjust(p_values: list[float]) -> list[float]:
    """Return Holm-adjusted p-values in the original hypothesis order."""
    order = sorted(range(len(p_values)), key=p_values.__getitem__)
    adjusted = [1.0] * len(p_values)
    running_max = 0.0
    family_size = len(p_values)
    for rank, index in enumerate(order):
        candidate = min(1.0, (family_size - rank) * p_values[index])
        running_max = max(running_max, candidate)
        adjusted[index] = running_max
    return adjusted


def load_pairs(path: Path) -> dict[tuple[str, str, str], list[dict[str, str]]]:
    grouped: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {
            "sample",
            "baseline",
            "horizon",
            "variable",
            "baseline_rmse",
            "ours_rmse",
        }
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Input is missing columns: {sorted(missing)}")
        for row in reader:
            grouped[(row["baseline"], row["horizon"], row["variable"])].append(row)
    return grouped


def compute_results(
    grouped: dict[tuple[str, str, str], list[dict[str, str]]],
) -> list[dict[str, object]]:
    results: list[dict[str, object]] = []
    for (baseline, horizon, variable), rows in sorted(grouped.items()):
        sample_ids = [int(row["sample"]) for row in rows]
        if len(sample_ids) != len(set(sample_ids)):
            raise ValueError(
                f"Duplicate sample identifiers for {baseline}/{horizon}/{variable}"
            )

        baseline_rmse = np.asarray(
            [float(row["baseline_rmse"]) for row in rows], dtype=np.float64
        )
        ours_rmse = np.asarray(
            [float(row["ours_rmse"]) for row in rows], dtype=np.float64
        )
        difference = ours_rmse - baseline_rmse
        statistic, p_value = wilcoxon(
            difference,
            alternative="two-sided",
            zero_method="wilcox",
            method="auto",
        )
        results.append(
            {
                "baseline": baseline,
                "horizon": horizon,
                "variable": variable,
                "n": len(rows),
                "mean_baseline_rmse": float(np.mean(baseline_rmse)),
                "mean_ours_rmse": float(np.mean(ours_rmse)),
                "mean_difference_ours_minus_baseline": float(np.mean(difference)),
                "median_difference_ours_minus_baseline": float(
                    np.median(difference)
                ),
                "wilcoxon_statistic": float(statistic),
                "p_value_two_sided": float(p_value),
            }
        )

    adjusted = holm_adjust(
        [float(result["p_value_two_sided"]) for result in results]
    )
    for result, p_adjusted in zip(results, adjusted):
        result["p_value_holm"] = p_adjusted
        result["significant_holm_0_05"] = p_adjusted < 0.05
    return results


def write_csv(results: list[dict[str, object]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)


def write_markdown(
    results: list[dict[str, object]],
    path: Path,
    input_path: Path,
    model_label: str,
    config_path: Path,
    checkpoint_path: Path,
) -> None:
    significant = sum(bool(row["significant_holm_0_05"]) for row in results)
    lines = [
        "# Paired Wilcoxon tests with Holm correction",
        "",
        f"- Model tested: `{model_label}`",
        f"- Configuration: `{config_path}`",
        f"- Checkpoint: `{checkpoint_path}`",
        f"- Paired-error input: `{input_path}`",
        "- Paired unit: one aligned 2018 initialization date.",
        "- Test: two-sided Wilcoxon signed-rank test on per-initialization RMSE.",
        (
            f"- Multiplicity family: all {len(results)} local baseline x horizon x "
            "variable hypotheses; Holm family-wise error correction."
        ),
        (
            f"- Result at corrected alpha 0.05: {significant}/{len(results)} "
            "hypotheses reject equal paired-error distributions."
        ),
        (
            "- Scope warning: the input file was generated for the SlowClimate "
            "checkpoint above. These results do not validate table values from a "
            "different GeoGroupS2S checkpoint."
        ),
        "",
        (
            "| Baseline | Window | Variable | n | Mean difference "
            "(ours-baseline) | Median difference | W | Raw p | Holm p | Significant |"
        ),
        "|---|---|---|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for row in results:
        lines.append(
            "| {baseline} | {horizon} | {variable} | {n} | {mean:.6g} | "
            "{median:.6g} | {statistic:.1f} | {raw:.3e} | {adjusted:.3e} | "
            "{significant} |".format(
                baseline=row["baseline"],
                horizon=row["horizon"],
                variable=row["variable"],
                n=row["n"],
                mean=row["mean_difference_ours_minus_baseline"],
                median=row["median_difference_ours_minus_baseline"],
                statistic=row["wilcoxon_statistic"],
                raw=row["p_value_two_sided"],
                adjusted=row["p_value_holm"],
                significant="yes" if row["significant_holm_0_05"] else "no",
            )
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT_CSV)
    parser.add_argument("--output-md", type=Path, default=DEFAULT_OUTPUT_MD)
    parser.add_argument(
        "--model-label", default="GeoGroupS2S SlowClimate diagnostic model"
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    args = parser.parse_args()

    grouped = load_pairs(args.input)
    results = compute_results(grouped)
    if not results:
        raise ValueError(f"No paired rows found in {args.input}")
    write_csv(results, args.output_csv)
    write_markdown(
        results,
        args.output_md,
        args.input,
        args.model_label,
        args.config,
        args.checkpoint,
    )
    print(f"wrote {args.output_csv}")
    print(f"wrote {args.output_md}")


if __name__ == "__main__":
    main()
