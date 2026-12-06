"""Create supplementary diagnostics from the final aligned SlowClimate results."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


VARIABLES = ["z500", "z850", "t500", "t850", "t2m", "u10", "v10"]
HORIZONS = ["W34", "W56"]
HORIZON_LABELS = ["W3-4", "W5-6"]
BASELINES = [("CirT (Repro.)", "CirT"), ("STELLA-S2S", "STELLA-S2S")]


def load_main_metrics(path: Path) -> dict[tuple[str, str, str], float]:
    values: dict[tuple[str, str, str], float] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            values[(row["Method"], row["Horizon"], row["Variable"])] = float(
                row["RMSE"]
            )
    return values


def relative_improvements(
    values: dict[tuple[str, str, str], float],
) -> dict[str, np.ndarray]:
    output: dict[str, np.ndarray] = {}
    for method, label in BASELINES:
        matrix = np.zeros((len(HORIZONS), len(VARIABLES)), dtype=float)
        for i, horizon in enumerate(HORIZONS):
            for j, variable in enumerate(VARIABLES):
                baseline = values[(method, horizon, variable)]
                ours = values[("GeoGroupS2S", horizon, variable)]
                matrix[i, j] = 100.0 * (baseline - ours) / baseline
        output[label] = matrix
    return output


def load_win_rates(path: Path) -> dict[str, np.ndarray]:
    wins: dict[tuple[str, str, str], list[bool]] = defaultdict(list)
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            key = (row["baseline"], row["horizon"], row["variable"])
            wins[key].append(float(row["ours_rmse"]) < float(row["baseline_rmse"]))

    output: dict[str, np.ndarray] = {}
    for _, label in BASELINES:
        matrix = np.zeros((len(HORIZONS), len(VARIABLES)), dtype=float)
        for i, horizon in enumerate(HORIZONS):
            for j, variable in enumerate(VARIABLES):
                observations = wins[(label, horizon, variable)]
                if len(observations) != 295:
                    raise ValueError(
                        f"Expected 295 pairs for {label}/{horizon}/{variable}, "
                        f"found {len(observations)}"
                    )
                matrix[i, j] = 100.0 * np.mean(observations)
        output[label] = matrix
    return output


def annotated_heatmaps(
    matrices: dict[str, np.ndarray],
    title: str,
    colorbar_label: str,
    output_stem: Path,
    vmin: float,
    vmax: float,
    cmap: str,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.0), constrained_layout=True)
    image = None
    for axis, (_, label) in zip(axes, BASELINES):
        matrix = matrices[label]
        image = axis.imshow(matrix, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
        axis.set_title(f"GeoGroupS2S vs {label}", fontsize=11)
        axis.set_xticks(range(len(VARIABLES)), VARIABLES)
        axis.set_yticks(range(len(HORIZONS)), HORIZON_LABELS)
        axis.tick_params(labelsize=9)
        threshold = (vmin + vmax) / 2.0
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                color = "white" if matrix[i, j] > threshold else "#222222"
                axis.text(
                    j,
                    i,
                    f"{matrix[i, j]:.1f}",
                    ha="center",
                    va="center",
                    color=color,
                    fontsize=8.5,
                    fontweight="semibold",
                )
    fig.suptitle(title, fontsize=12)
    colorbar = fig.colorbar(image, ax=axes, shrink=0.88, pad=0.02)
    colorbar.set_label(colorbar_label, fontsize=9)
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(output_stem.with_suffix(".png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--paired", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    improvements = relative_improvements(load_main_metrics(args.metrics))
    improvement_max = max(float(matrix.max()) for matrix in improvements.values())
    annotated_heatmaps(
        improvements,
        "Relative RMSE reduction from the aligned main-table evaluation",
        "RMSE reduction (%)",
        args.output_dir / "slowclimate_relative_rmse_reduction",
        vmin=0.0,
        vmax=max(5.0, np.ceil(improvement_max / 5.0) * 5.0),
        cmap="YlGnBu",
    )

    annotated_heatmaps(
        load_win_rates(args.paired),
        "Fraction of paired 2018 initializations with lower RMSE (n=295)",
        "Paired wins (%)",
        args.output_dir / "slowclimate_paired_win_rate",
        vmin=0.0,
        vmax=100.0,
        cmap="YlGn",
    )


if __name__ == "__main__":
    main()
