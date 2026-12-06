"""Evaluate the three local main-table models on the same 295 dates."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

import evaluate_latitude_bands as evaluation


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=ROOT / "experiment_logs" / "aligned_main_metrics_slowclimate.csv",
    )
    args = parser.parse_args()

    # Reuse the verified physical-unit RMSE/ACC accumulation, but aggregate over
    # the full latitude range instead of separate latitude bands.
    evaluation.BANDS = {
        "Global": lambda abs_latitudes: np.ones_like(abs_latitudes, dtype=bool)
    }
    evaluation.ACC_MODE = "raw_spatial_sample_mean"
    methods = evaluation.DEFAULT_METHODS
    common_offset = max(
        evaluation.infer_history_offset(
            evaluation.load_config(Path(spec["config"]))["data_args"]
        )
        for spec in methods
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows: list[dict] = []
    for spec in methods:
        rows.extend(
            evaluation.evaluate_method(
                spec,
                batch_size=args.batch_size,
                device=device,
                common_absolute_offset=common_offset,
            )
        )
        if device.type == "cuda":
            torch.cuda.empty_cache()

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "Method",
                "Horizon",
                "Latitude band",
                "Variable",
                "RMSE",
                "ACC",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {args.output_csv}")


if __name__ == "__main__":
    main()
