import argparse
import csv
import math
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from geogroups2s import dataset as dataset_mod
from geogroups2s.training import S2SBenchmarkModel

DEFAULT_METHODS = [
    {
        "name": "CirT (Repro.)",
        "config": ROOT / "configs" / "cirt_baseline.yaml",
        "checkpoint": ROOT / "logs" / "CirTFullBaseline" / "lightning_logs" / "version_1" / "checkpoints" / "epoch=8-step=7785.ckpt",
    },
    {
        "name": "STELLA-S2S",
        "config": ROOT / "configs" / "stella_s2s_baseline.yaml",
        "checkpoint": ROOT / "logs" / "STELLAS2SFullBaseline" / "lightning_logs" / "version_1" / "checkpoints" / "epoch=13-step=96866.ckpt",
    },
    {
        "name": "GeoGroupS2S",
        "config": ROOT / "configs" / "geogroups2s_slowclimate.yaml",
        "checkpoint": ROOT / "logs" / "GeoGroupS2S_SlowClimate" / "lightning_logs" / "version_1" / "checkpoints" / "epoch=2-step=3453.ckpt",
    },
]

TARGETS = {
    "z500": ("geopotential", 500, "pressure"),
    "z850": ("geopotential", 850, "pressure"),
    "t500": ("temperature", 500, "pressure"),
    "t850": ("temperature", 850, "pressure"),
    "t2m": ("2m_temperature", None, "single"),
    "u10": ("10m_u_component_of_wind", None, "single"),
    "v10": ("10m_v_component_of_wind", None, "single"),
}

BANDS = {
    "Low-Lat.": lambda a: a <= 30.0,
    "Mid-Lat.": lambda a: (a > 30.0) & (a <= 60.0),
    "High-Lat.": lambda a: a > 60.0,
}

# Preserve the historical latitude-band diagnostic by default. The aligned
# main-table evaluator overrides this with the metric stated in the manuscript.
ACC_MODE = "climatology_global"


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.load(f, Loader=yaml.FullLoader)


def channel_index(data_args: dict, var_name: str, level: int | None, levels: list[int]) -> int:
    if var_name in data_args["pred_single_vars"]:
        offset = len(data_args["pred_pressure_vars"]) * len(levels)
        return offset + data_args["pred_single_vars"].index(var_name)
    v_idx = data_args["pred_pressure_vars"].index(var_name)
    l_idx = levels.index(level)
    return v_idx * len(levels) + l_idx


def make_test_dataset(data_args: dict) -> dataset_mod.S2SDataset:
    kwargs = {
        "data_dir": data_args["data_dir"],
        "n_step": data_args["n_step"],
        "lead_time": data_args["lead_time"],
        "single_vars": data_args["single_vars"],
        "pred_single_vars": data_args["pred_single_vars"],
        "pred_pressure_vars": data_args["pred_pressure_vars"],
        "static_feature_names": data_args.get("static_feature_names", []),
        "static_feature_path": data_args.get("static_feature_path"),
        "max_open_cache_shards": data_args.get("max_open_cache_shards", 2),
        "history_lite": data_args.get("history_lite", {}),
    }
    return dataset_mod.S2SDataset(years=data_args["test_years"], **kwargs)


def infer_history_offset(data_args: dict) -> int:
    history = data_args.get("history_lite", {}) or {}
    if not history.get("enabled", False):
        return 0
    lags = [int(v) for v in history.get("lags", [])]
    mean_windows = [int(v) for v in history.get("mean_windows", [])]
    lag_offset = max(lags, default=0)
    mean_offset = max((w - 1 for w in mean_windows), default=0)
    return max(lag_offset, mean_offset)


def init_accumulators(method_name: str, week_labels: list[str]) -> dict:
    stats = {}
    for horizon in week_labels:
        for band in BANDS:
            for var in TARGETS:
                stats[(method_name, horizon, band, var)] = {
                    "se_num": 0.0,
                    "se_den": 0.0,
                    "acc_num": 0.0,
                    "acc_pred2": 0.0,
                    "acc_true2": 0.0,
                    "raw_acc_sum": 0.0,
                    "raw_acc_count": 0,
                }
    return stats


def update_weighted_stats(acc, key, pred, truth, clim, lat_weights):
    # pred/truth: [B, H_band, W], lat_weights: [H_band]
    weight = lat_weights.view(1, -1, 1).to(pred.device, dtype=pred.dtype)
    valid = torch.isfinite(pred) & torch.isfinite(truth)
    valid_w = valid.to(pred.dtype) * weight
    diff = pred - truth
    pred_anom = pred - clim
    true_anom = truth - clim

    acc[key]["se_num"] += torch.nansum(diff.square() * valid_w).double().item()
    acc[key]["se_den"] += torch.nansum(valid_w).double().item()
    acc[key]["acc_num"] += torch.nansum(pred_anom * true_anom * valid_w).double().item()
    acc[key]["acc_pred2"] += torch.nansum(pred_anom.square() * valid_w).double().item()
    acc[key]["acc_true2"] += torch.nansum(true_anom.square() * valid_w).double().item()

    if ACC_MODE == "raw_spatial_sample_mean":
        weight_sum = valid_w.sum(dim=(-2, -1))
        safe_weight_sum = weight_sum.clamp_min(1e-12)
        pred_mean = torch.nansum(pred * valid_w, dim=(-2, -1)) / safe_weight_sum
        true_mean = torch.nansum(truth * valid_w, dim=(-2, -1)) / safe_weight_sum
        pred_centered = pred - pred_mean[:, None, None]
        true_centered = truth - true_mean[:, None, None]
        numerator = torch.nansum(pred_centered * true_centered * valid_w, dim=(-2, -1))
        pred_ss = torch.nansum(pred_centered.square() * valid_w, dim=(-2, -1))
        true_ss = torch.nansum(true_centered.square() * valid_w, dim=(-2, -1))
        denominator = torch.sqrt(pred_ss * true_ss)
        sample_acc = numerator / denominator.clamp_min(1e-12)
        usable = (weight_sum > 0) & (denominator > 0) & torch.isfinite(sample_acc)
        acc[key]["raw_acc_sum"] += sample_acc[usable].double().sum().item()
        acc[key]["raw_acc_count"] += int(usable.sum().item())


def evaluate_method(spec: dict, batch_size: int, device: torch.device, common_absolute_offset: int) -> list[dict]:
    cfg = load_config(Path(spec["config"]))
    model_args = deepcopy(cfg["model_args"])
    data_args = deepcopy(cfg["data_args"])
    model_args["num_workers"] = 0
    data_args["batch_size"] = batch_size

    test_ds = make_test_dataset(data_args)
    dataset_offset = int(getattr(test_ds, "history_offset", infer_history_offset(data_args)))
    start_in_dataset = max(0, common_absolute_offset - dataset_offset)
    if start_in_dataset:
        eval_ds = Subset(test_ds, range(start_in_dataset, len(test_ds)))
    else:
        eval_ds = test_ds
    loader = DataLoader(eval_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=torch.cuda.is_available())

    model = S2SBenchmarkModel.load_from_checkpoint(
        checkpoint_path=str(spec["checkpoint"]),
        model_args=model_args,
        data_args=data_args,
        map_location="cpu",
    )
    model.eval().to(device)

    levels = model.levels
    if data_args.get("lead_time", 1) == 15:
        week_labels = ["W34", "W56"]
    elif data_args.get("lead_time", 1) == 1:
        week_labels = ["W12", "W34", "W56"]
    else:
        week_labels = [f"Step_{i + 1}" for i in range(model_args.get("pred_len", 2))]

    lats = np.asarray(test_ds.lats, dtype=np.float32)
    abs_lats = np.abs(lats)
    band_indices = {name: np.where(fn(abs_lats))[0] for name, fn in BANDS.items()}
    weights_all = torch.cos(torch.deg2rad(torch.tensor(lats, dtype=torch.float32))).clamp_min(0.0)
    stats = init_accumulators(spec["name"], week_labels[: model_args.get("pred_len", 2)])

    target_indices = {
        show_name: channel_index(data_args, raw_name, level, levels)
        for show_name, (raw_name, level, _) in TARGETS.items()
    }

    print(
        f"[{spec['name']}] evaluating {len(eval_ds)} test samples "
        f"(dataset_offset={dataset_offset}, common_absolute_offset={common_absolute_offset}) "
        f"from {spec['checkpoint']}"
    )
    with torch.inference_mode():
        for batch_idx, batch in enumerate(loader, start=1):
            timestamp, x, y, coords = batch
            timestamp = timestamp.to(device, non_blocking=True)
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            coords = coords.to(device, non_blocking=True)

            use_amp = device.type == "cuda"
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                preds = model(x, coords, timestamp)
            preds = preds[:, :, :, : y.shape[3], : y.shape[4]]
            if preds.shape[1] != y.shape[1]:
                y = y[:, : preds.shape[1]]
            preds_phys = (preds.float() * model.sigmas.to(device) + model.means.to(device)).float()
            y_phys = (y.float() * model.sigmas.to(device) + model.means.to(device)).float()

            for h_idx, horizon in enumerate(week_labels[: y_phys.shape[1]]):
                for var_name, c_idx in target_indices.items():
                    clim = model.means[0, 0, c_idx, 0, 0].to(device, dtype=preds_phys.dtype)
                    p_full = preds_phys[:, h_idx, c_idx]
                    t_full = y_phys[:, h_idx, c_idx]
                    for band_name, idx_np in band_indices.items():
                        idx = torch.as_tensor(idx_np, device=device, dtype=torch.long)
                        band_weights = weights_all[idx_np].to(device)
                        key = (spec["name"], horizon, band_name, var_name)
                        update_weighted_stats(
                            stats,
                            key,
                            p_full.index_select(1, idx),
                            t_full.index_select(1, idx),
                            clim,
                            band_weights,
                        )

            if batch_idx == 1 or batch_idx % 10 == 0 or batch_idx == len(loader):
                print(f"[{spec['name']}] batch {batch_idx}/{len(loader)}")

    rows = []
    for (method, horizon, band, var), s in stats.items():
        rmse = math.sqrt(s["se_num"] / max(s["se_den"], 1e-12))
        if ACC_MODE == "raw_spatial_sample_mean":
            acc_val = s["raw_acc_sum"] / s["raw_acc_count"] if s["raw_acc_count"] else float("nan")
        else:
            acc_den = math.sqrt(max(s["acc_pred2"], 0.0) * max(s["acc_true2"], 0.0))
            acc_val = s["acc_num"] / acc_den if acc_den > 0 else float("nan")
        rows.append(
            {
                "Method": method,
                "Horizon": horizon,
                "Latitude band": band,
                "Variable": var,
                "RMSE": rmse,
                "ACC": acc_val,
            }
        )
    return rows


def write_csv(rows: list[dict], path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["Method", "Horizon", "Latitude band", "Variable", "RMSE", "ACC"])
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(rows: list[dict], path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    methods = list(dict.fromkeys(row["Method"] for row in rows))
    horizons = list(dict.fromkeys(row["Horizon"] for row in rows))
    variables = list(TARGETS.keys())
    bands = list(BANDS.keys())
    lookup = {(r["Method"], r["Horizon"], r["Latitude band"], r["Variable"]): r for r in rows}

    lines = [
        "# Latitude-Band Evaluation",
        "",
        "Bands: Low-Lat. = |lat| <= 30 deg; Mid-Lat. = 30 < |lat| <= 60 deg; High-Lat. = |lat| > 60 deg.",
        "RMSE is latitude-weighted within each band using cos(lat). ACC uses the same band weights and scalar climatological mean used by the existing evaluation code.",
        "",
    ]
    for horizon in horizons:
        lines.append(f"## {horizon} RMSE")
        header = ["Variable"]
        for method in methods:
            for band in bands:
                header.append(f"{method} {band}")
        lines.append("| " + " | ".join(header) + " |")
        lines.append("|" + "|".join(["---"] * len(header)) + "|")
        for var in variables:
            vals = [var]
            for method in methods:
                for band in bands:
                    vals.append(f"{lookup[(method, horizon, band, var)]['RMSE']:.3f}")
            lines.append("| " + " | ".join(vals) + " |")
        lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--output-csv", default=str(ROOT / "experiment_logs" / "latitude_band_metrics.csv"))
    parser.add_argument("--output-md", default=str(ROOT / "experiment_logs" / "latitude_band_metrics.md"))
    parser.add_argument("--ours-only", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    methods = DEFAULT_METHODS[1:] if args.ours_only else DEFAULT_METHODS
    common_absolute_offset = max(
        infer_history_offset(load_config(Path(spec["config"]))["data_args"])
        for spec in methods
    )
    rows = []
    for spec in methods:
        if not Path(spec["checkpoint"]).exists():
            raise FileNotFoundError(f"Missing checkpoint for {spec['name']}: {spec['checkpoint']}")
        rows.extend(evaluate_method(spec, batch_size=args.batch_size, device=device, common_absolute_offset=common_absolute_offset))
        if device.type == "cuda":
            torch.cuda.empty_cache()

    csv_path = Path(args.output_csv)
    md_path = Path(args.output_md)
    write_csv(rows, csv_path)
    write_markdown(rows, md_path)
    print(f"wrote {csv_path}")
    print(f"wrote {md_path}")


if __name__ == "__main__":
    main()
