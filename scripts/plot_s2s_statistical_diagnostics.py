import argparse
import csv
import math
import sys
from collections import defaultdict
from copy import deepcopy
from datetime import datetime, timedelta
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from geogroups2s import dataset as dataset_mod
from geogroups2s.training import S2SBenchmarkModel


METHOD_CIRT = {
    "name": "CirT",
    "config": ROOT / "configs" / "cirt_baseline.yaml",
    "checkpoint": ROOT / "logs" / "CirTFullBaseline" / "lightning_logs" / "version_1" / "checkpoints" / "epoch=8-step=7785.ckpt",
}

METHOD_STELLA = {
    "name": "STELLA-S2S",
    "config": ROOT / "configs" / "stella_s2s_baseline.yaml",
    "checkpoint": ROOT / "logs" / "STELLAS2SFullBaseline" / "lightning_logs" / "version_1" / "checkpoints" / "epoch=13-step=96866.ckpt",
}

METHOD_OURS = {
    "name": "GeoGroupS2S",
    "config": ROOT / "configs" / "geogroups2s_slowclimate.yaml",
    "checkpoint": ROOT / "logs" / "GeoGroupS2S_SlowClimate" / "lightning_logs" / "version_1" / "checkpoints" / "epoch=2-step=3453.ckpt",
}

BASELINE_METHODS = [METHOD_CIRT, METHOD_STELLA]

TARGETS = {
    "z500": ("geopotential", 500),
    "z850": ("geopotential", 850),
    "t500": ("temperature", 500),
    "t850": ("temperature", 850),
    "t2m": ("2m_temperature", None),
    "u10": ("10m_u_component_of_wind", None),
    "v10": ("10m_v_component_of_wind", None),
}

MAP_TARGETS = ["z500", "z850", "t2m", "u10"]
HEATMAP_TARGETS = ["z500", "z850", "t2m", "u10"]
STRATIFIED_TARGETS = ["z500", "z850", "t2m", "u10"]
HORIZONS = ["W34", "W56"]
MONTH_LABELS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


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
    return max(max(lags, default=0), max((w - 1 for w in mean_windows), default=0))


def make_loader(spec: dict, batch_size: int, common_absolute_offset: int):
    cfg = load_config(Path(spec["config"]))
    model_args = deepcopy(cfg["model_args"])
    data_args = deepcopy(cfg["data_args"])
    model_args["num_workers"] = 0
    data_args["batch_size"] = batch_size
    test_ds = make_test_dataset(data_args)
    dataset_offset = int(getattr(test_ds, "history_offset", infer_history_offset(data_args)))
    start_in_dataset = max(0, common_absolute_offset - dataset_offset)
    eval_ds = Subset(test_ds, range(start_in_dataset, len(test_ds))) if start_in_dataset else test_ds
    loader = DataLoader(
        eval_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )
    return cfg, model_args, data_args, test_ds, eval_ds, loader, dataset_offset


def load_model(spec: dict, model_args: dict, data_args: dict, device: torch.device):
    model = S2SBenchmarkModel.load_from_checkpoint(
        checkpoint_path=str(spec["checkpoint"]),
        model_args=model_args,
        data_args=data_args,
        map_location="cpu",
    )
    return model.eval().to(device)


def to_phys(preds: torch.Tensor, y: torch.Tensor, model: S2SBenchmarkModel, device: torch.device):
    preds = preds[:, :, :, : y.shape[3], : y.shape[4]]
    if preds.shape[1] != y.shape[1]:
        y = y[:, : preds.shape[1]]
    means = model.means.to(device)
    sigmas = model.sigmas.to(device)
    return (preds.float() * sigmas + means).float(), (y.float() * sigmas + means).float()


def doy_to_month(doy_zero_based: int) -> int:
    dt = datetime(2018, 1, 1) + timedelta(days=int(doy_zero_based))
    return dt.month


def init_grid_stats(shape: tuple[int, int], baseline_names: list[str]):
    stats = {}
    for baseline in baseline_names:
        for horizon in HORIZONS:
            for var in MAP_TARGETS:
                stats[(baseline, horizon, var)] = {
                    "baseline_se": np.zeros(shape, dtype=np.float64),
                    "ours_se": np.zeros(shape, dtype=np.float64),
                    "diff_sum": np.zeros(shape, dtype=np.float64),
                    "diff_sq_sum": np.zeros(shape, dtype=np.float64),
                    "n": 0,
                }
    return stats


def weighted_sample_rmse(se: torch.Tensor, weight_map: torch.Tensor) -> np.ndarray:
    # se: [B, H, W], weight_map: [H, W]
    denom = torch.sum(weight_map)
    val = torch.sqrt(torch.sum(se * weight_map.unsqueeze(0), dim=(1, 2)) / torch.clamp_min(denom, 1e-12))
    return val.detach().cpu().numpy()


def build_masks(lats: np.ndarray, lons: np.ndarray, static_path: Path):
    static = np.load(static_path, allow_pickle=True)
    land = static["land_sea_mask"].astype(np.float32) > 0.5
    orog = static["orography"].astype(np.float32)
    lat_weights = np.cos(np.deg2rad(lats)).clip(min=0.0).astype(np.float32)
    weight_map = np.repeat(lat_weights[:, None], len(lons), axis=1)

    land_orog = orog[land]
    high_thr = np.nanpercentile(land_orog, 75) if land_orog.size else np.nanpercentile(orog, 75)
    high_orog = land & (orog >= high_thr)

    masks = {
        "Ocean": ~land,
        "Land": land,
        "High Orography": high_orog,
    }
    return masks, weight_map, orog, land.astype(np.float32)


def compute_stats(batch_size: int, device: torch.device, output_npz: Path):
    specs = BASELINE_METHODS + [METHOD_OURS]
    raw_cfgs = {spec["name"]: load_config(Path(spec["config"])) for spec in specs}
    common_absolute_offset = max(infer_history_offset(raw_cfgs[spec["name"]]["data_args"]) for spec in specs)

    loaders = {}
    for spec in specs:
        cfg, model_args, data_args, ds, eval_ds, loader, offset = make_loader(
            spec, batch_size, common_absolute_offset
        )
        loaders[spec["name"]] = {
            "spec": spec,
            "cfg": cfg,
            "model_args": model_args,
            "data_args": data_args,
            "dataset": ds,
            "eval": eval_ds,
            "loader": loader,
            "offset": offset,
        }

    lengths = {name: len(info["eval"]) for name, info in loaders.items()}
    if len(set(lengths.values())) != 1:
        raise RuntimeError(f"Aligned datasets have different lengths: {lengths}")

    offsets = {name: info["offset"] for name, info in loaders.items()}
    print(
        f"aligned samples={next(iter(lengths.values()))}, common_absolute_offset={common_absolute_offset}, "
        f"dataset_offsets={offsets}"
    )

    models = {
        name: load_model(info["spec"], info["model_args"], info["data_args"], device)
        for name, info in loaders.items()
    }

    ref_name = BASELINE_METHODS[0]["name"]
    ref_model = models[ref_name]
    ref_data_args = loaders[ref_name]["data_args"]
    levels = ref_model.levels
    target_indices = {name: channel_index(ref_data_args, *TARGETS[name], levels) for name in TARGETS}
    lats = np.asarray(loaders[ref_name]["dataset"].lats, dtype=np.float32)
    lons = np.asarray(loaders[ref_name]["dataset"].lons, dtype=np.float32)
    static_path = Path(loaders[METHOD_OURS["name"]]["data_args"]["static_feature_path"])
    masks, weight_map_np, orog, land = build_masks(lats, lons, static_path)
    weight_map_t = torch.as_tensor(weight_map_np, device=device, dtype=torch.float32)
    mask_weights_t = {
        name: torch.as_tensor(weight_map_np * mask.astype(np.float32), device=device, dtype=torch.float32)
        for name, mask in masks.items()
    }

    baseline_names = [spec["name"] for spec in BASELINE_METHODS]
    grid_stats = init_grid_stats((len(lats), len(lons)), baseline_names)
    sample_rows = []
    strat_rows = []

    use_amp = device.type == "cuda"
    loader_names = [spec["name"] for spec in specs]
    loader_iterables = [loaders[name]["loader"] for name in loader_names]
    with torch.inference_mode():
        for batch_idx, batches in enumerate(zip(*loader_iterables), start=1):
            batch_by_name = dict(zip(loader_names, batches))
            ref_timestamp = batch_by_name[ref_name][0]
            for name, batch in batch_by_name.items():
                if not torch.equal(ref_timestamp, batch[0]):
                    raise RuntimeError(f"Timestamp mismatch at batch {batch_idx}: {ref_name} vs {name}")

            pred_phys = {}
            truth_phys_by_name = {}
            for name, batch in batch_by_name.items():
                timestamp, x, y, coords = batch
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                coords = coords.to(device, non_blocking=True)
                ts = timestamp.to(device, non_blocking=True)
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                    pred = models[name](x, coords, ts)
                pred_phys[name], truth_phys_by_name[name] = to_phys(pred, y, models[name], device)

            truth_phys = truth_phys_by_name[ref_name]
            # The aligned target tensors should be identical after denormalization up to tiny numerical noise.
            if batch_idx == 1:
                for name in loader_names[1:]:
                    max_truth_delta = torch.max(
                        torch.abs(truth_phys[:, :, :63] - truth_phys_by_name[name][:, :, :63])
                    ).item()
                    print(f"truth alignment max_abs_delta {ref_name} vs {name}={max_truth_delta:.6e}")

            months = [doy_to_month(v) for v in ref_timestamp.detach().cpu().numpy().tolist()]
            ours_phys = pred_phys[METHOD_OURS["name"]]

            for h_idx, horizon in enumerate(HORIZONS[: truth_phys.shape[1]]):
                for var, c_idx in target_indices.items():
                    se_o = (ours_phys[:, h_idx, c_idx] - truth_phys[:, h_idx, c_idx]).square()

                    for baseline_name in baseline_names:
                        se_b = (pred_phys[baseline_name][:, h_idx, c_idx] - truth_phys[:, h_idx, c_idx]).square()

                        if var in MAP_TARGETS:
                            key = (baseline_name, horizon, var)
                            diff = se_o - se_b
                            gs = grid_stats[key]
                            gs["baseline_se"] += se_b.sum(dim=0).detach().cpu().double().numpy()
                            gs["ours_se"] += se_o.sum(dim=0).detach().cpu().double().numpy()
                            gs["diff_sum"] += diff.sum(dim=0).detach().cpu().double().numpy()
                            gs["diff_sq_sum"] += diff.square().sum(dim=0).detach().cpu().double().numpy()
                            gs["n"] += se_b.shape[0]

                        rmse_b = weighted_sample_rmse(se_b, weight_map_t)
                        rmse_o = weighted_sample_rmse(se_o, weight_map_t)
                        for local_idx, month in enumerate(months):
                            sample_rows.append(
                                {
                                    "sample": (batch_idx - 1) * batch_size + local_idx,
                                    "month": month,
                                    "comparison": f"GeoGroupS2S vs {baseline_name}",
                                    "baseline": baseline_name,
                                    "horizon": horizon,
                                    "variable": var,
                                    "baseline_rmse": float(rmse_b[local_idx]),
                                    "ours_rmse": float(rmse_o[local_idx]),
                                    "improvement_pct": float(100.0 * (rmse_b[local_idx] - rmse_o[local_idx]) / max(rmse_b[local_idx], 1e-12)),
                                }
                            )

                        if var in STRATIFIED_TARGETS:
                            for group_name, group_weights in mask_weights_t.items():
                                g_b = weighted_sample_rmse(se_b, group_weights)
                                g_o = weighted_sample_rmse(se_o, group_weights)
                                for local_idx, month in enumerate(months):
                                    strat_rows.append(
                                        {
                                            "sample": (batch_idx - 1) * batch_size + local_idx,
                                            "month": month,
                                            "comparison": f"GeoGroupS2S vs {baseline_name}",
                                            "baseline": baseline_name,
                                            "horizon": horizon,
                                            "variable": var,
                                            "group": group_name,
                                            "baseline_rmse": float(g_b[local_idx]),
                                            "ours_rmse": float(g_o[local_idx]),
                                            "improvement_pct": float(100.0 * (g_b[local_idx] - g_o[local_idx]) / max(g_b[local_idx], 1e-12)),
                                        }
                                    )

            total_batches = len(loaders[ref_name]["loader"])
            if batch_idx == 1 or batch_idx % 10 == 0 or batch_idx == total_batches:
                print(f"batch {batch_idx}/{total_batches}")

    output_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_npz,
        lats=lats,
        lons=lons,
        weight_map=weight_map_np,
        orography=orog,
        land=land,
        grid_stats=np.array([grid_stats], dtype=object),
        sample_rows=np.array(sample_rows, dtype=object),
        strat_rows=np.array(strat_rows, dtype=object),
    )
    print(f"wrote {output_npz}")
    return lats, lons, grid_stats, sample_rows, strat_rows


def load_stats(npz_path: Path):
    z = np.load(npz_path, allow_pickle=True)
    return (
        z["lats"],
        z["lons"],
        z["grid_stats"].item(),
        z["sample_rows"].tolist(),
        z["strat_rows"].tolist(),
    )


def write_rows_csv(rows: list[dict], path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def summarize_monthly(sample_rows: list[dict]) -> list[dict]:
    grouped = defaultdict(list)
    for row in sample_rows:
        if row["variable"] in HEATMAP_TARGETS:
            grouped[(row["baseline"], row["horizon"], row["variable"], row["month"])].append(row["improvement_pct"])
    out = []
    for (baseline, horizon, var, month), values in sorted(grouped.items()):
        arr = np.asarray(values, dtype=np.float64)
        out.append(
            {
                "comparison": f"GeoGroupS2S vs {baseline}",
                "baseline": baseline,
                "horizon": horizon,
                "variable": var,
                "month": month,
                "n": len(arr),
                "mean_improvement_pct": float(np.nanmean(arr)),
                "ci95": float(1.96 * np.nanstd(arr, ddof=1) / math.sqrt(max(len(arr), 1))) if len(arr) > 1 else float("nan"),
            }
        )
    return out


def summarize_stratified(strat_rows: list[dict]) -> list[dict]:
    grouped = defaultdict(list)
    for row in strat_rows:
        grouped[(row["baseline"], row["horizon"], row["variable"], row["group"])].append(row["improvement_pct"])
    out = []
    for (baseline, horizon, var, group), values in sorted(grouped.items()):
        arr = np.asarray(values, dtype=np.float64)
        out.append(
            {
                "comparison": f"GeoGroupS2S vs {baseline}",
                "baseline": baseline,
                "horizon": horizon,
                "variable": var,
                "group": group,
                "n": len(arr),
                "mean_improvement_pct": float(np.nanmean(arr)),
                "ci95": float(1.96 * np.nanstd(arr, ddof=1) / math.sqrt(max(len(arr), 1))) if len(arr) > 1 else float("nan"),
            }
        )
    return out


def plot_delta_maps(lats, lons, grid_stats, out_path: Path):
    panels = [("W34", "z500"), ("W56", "z500"), ("W34", "t2m"), ("W56", "t2m")]
    baseline_names = [spec["name"] for spec in BASELINE_METHODS]
    fig, axes = plt.subplots(
        len(baseline_names),
        len(panels),
        figsize=(13.4, 3.15 * len(baseline_names)),
        squeeze=False,
        constrained_layout=True,
    )
    all_delta = []
    computed = {}
    for baseline in baseline_names:
        for horizon, var in panels:
            key = (baseline, horizon, var)
            gs = grid_stats[key]
            n = max(int(gs["n"]), 1)
            baseline_rmse = np.sqrt(gs["baseline_se"] / n)
            ours_rmse = np.sqrt(gs["ours_se"] / n)
            delta = 100.0 * (ours_rmse - baseline_rmse) / np.maximum(baseline_rmse, 1e-12)
            mean_diff = gs["diff_sum"] / n
            var_diff = np.maximum((gs["diff_sq_sum"] - (gs["diff_sum"] ** 2) / n) / max(n - 1, 1), 0.0)
            sem = np.sqrt(var_diff / n)
            sig_improve = (mean_diff + 1.96 * sem) < 0.0
            computed[key] = (delta, sig_improve)
            all_delta.append(delta)

    vmax = np.nanpercentile(np.abs(np.concatenate([d.ravel() for d in all_delta])), 96)
    vmax = min(max(vmax, 8.0), 45.0)
    vmax = max(vmax, 1e-6)
    mesh = None
    for row_idx, baseline in enumerate(baseline_names):
        for col_idx, (horizon, var) in enumerate(panels):
            ax = axes[row_idx, col_idx]
            delta, sig = computed[(baseline, horizon, var)]
            mesh = ax.pcolormesh(lons, lats, delta, shading="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
            sig_sparse = sig[::6, ::8]
            yy, xx = np.meshgrid(lats[::6], lons[::8], indexing="ij")
            ax.scatter(xx[sig_sparse], yy[sig_sparse], s=1.4, c="black", alpha=0.32, linewidths=0)
            ax.set_title(f"{horizon} {var}")
            ax.set_xlabel("Longitude")
            if col_idx == 0:
                ax.set_ylabel(f"vs {baseline}\nLatitude")
            else:
                ax.set_ylabel("Latitude")
            ax.set_xlim(float(lons.min()), float(lons.max()))
            ax.set_ylim(float(lats.min()), float(lats.max()))
            ax.grid(alpha=0.15, linewidth=0.5)
    cbar = fig.colorbar(mesh, ax=axes.ravel().tolist(), shrink=0.92, pad=0.015)
    cbar.set_label("Grid-point RMSE difference (%)\nnegative = Ours better")
    fig.suptitle("Spatial Skill Difference with Paired Significance Mask", fontsize=14, fontweight="bold")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    fig.savefig(out_path.with_suffix(".png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_monthly_heatmap(monthly_rows: list[dict], out_path: Path):
    available_months = sorted({int(r["month"]) for r in monthly_rows})
    baseline_names = [spec["name"] for spec in BASELINE_METHODS]
    row_labels = []
    data = []
    lookup = {(r["baseline"], r["horizon"], r["variable"], r["month"]): r for r in monthly_rows}
    for baseline in baseline_names:
        for horizon in HORIZONS:
            for var in HEATMAP_TARGETS:
                row_labels.append(f"{horizon} {var}")
                data.append(
                    [
                        lookup.get((baseline, horizon, var, m), {}).get("mean_improvement_pct", np.nan)
                        for m in available_months
                    ]
                )
    mat = np.asarray(data, dtype=np.float64)
    vmax = max(5.0, np.nanpercentile(np.abs(mat), 95))
    fig, ax = plt.subplots(figsize=(11.8, 7.2), constrained_layout=True)
    im = ax.imshow(mat, cmap="BrBG", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(np.arange(len(available_months)), [MONTH_LABELS[m - 1] for m in available_months])
    ax.set_yticks(np.arange(len(row_labels)), row_labels)
    for split_idx in range(len(HEATMAP_TARGETS) * len(HORIZONS), len(row_labels), len(HEATMAP_TARGETS) * len(HORIZONS)):
        ax.axhline(split_idx - 0.5, color="black", linewidth=0.8)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            if np.isfinite(val):
                ax.text(j, i, f"{val:.1f}", ha="center", va="center", fontsize=8.5, color="black")
    cbar = fig.colorbar(im, ax=ax, shrink=0.95)
    cbar.set_label("RMSE reduction (%)")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    fig.savefig(out_path.with_suffix(".png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_stratified_bars(strat_rows: list[dict], out_path: Path):
    groups = ["Ocean", "Land", "High Orography"]
    variables = ["z500", "z850", "t2m", "u10"]
    baseline_names = [spec["name"] for spec in BASELINE_METHODS]
    colors = {
        "z500": "#355C9A",
        "z850": "#6B78B8",
        "t2m": "#C86B3C",
        "u10": "#4A9A74",
    }
    lookup = {(r["baseline"], r["horizon"], r["variable"], r["group"]): r for r in strat_rows}
    fig, axes = plt.subplots(
        len(baseline_names),
        len(HORIZONS),
        figsize=(12.6, 4.0 * len(baseline_names)),
        sharey=False,
        squeeze=False,
        constrained_layout=True,
    )
    width = 0.18
    x = np.arange(len(groups))
    for row_idx, baseline in enumerate(baseline_names):
        for col_idx, horizon in enumerate(HORIZONS):
            ax = axes[row_idx, col_idx]
            for i, var in enumerate(variables):
                means = [
                    lookup.get((baseline, horizon, var, g), {}).get("mean_improvement_pct", np.nan)
                    for g in groups
                ]
                cis = [
                    lookup.get((baseline, horizon, var, g), {}).get("ci95", np.nan)
                    for g in groups
                ]
                offset = (i - (len(variables) - 1) / 2) * width
                ax.bar(x + offset, means, width, yerr=cis, capsize=2.5, label=var, color=colors[var], alpha=0.9)
            ax.axhline(0, color="black", linewidth=0.8)
            ax.set_xticks(x, groups)
            ax.set_title(f"{horizon} vs {baseline}")
            ax.set_ylabel("RMSE reduction (%)")
            ax.grid(axis="y", alpha=0.2)
    axes[0, -1].legend(loc="upper right", frameon=False, ncol=2)
    fig.suptitle("Geographic Stratification of Paired Skill Improvements", fontsize=14, fontweight="bold")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    fig.savefig(out_path.with_suffix(".png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument(
        "--cache-npz",
        default=str(ROOT / "experiment_logs" / "s2s_statistical_diagnostics_multibaseline_cache.npz"),
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    cache_npz = Path(args.cache_npz)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if cache_npz.exists() and not args.force:
        print(f"loading cached diagnostics from {cache_npz}")
        lats, lons, grid_stats, sample_rows, strat_rows = load_stats(cache_npz)
    else:
        lats, lons, grid_stats, sample_rows, strat_rows = compute_stats(args.batch_size, device, cache_npz)
        if device.type == "cuda":
            torch.cuda.empty_cache()

    monthly_rows = summarize_monthly(sample_rows)
    strat_summary = summarize_stratified(strat_rows)
    write_rows_csv(sample_rows, ROOT / "experiment_logs" / "s2s_paired_sample_rmse.csv")
    write_rows_csv(monthly_rows, ROOT / "experiment_logs" / "s2s_monthly_skill_summary.csv")
    write_rows_csv(strat_summary, ROOT / "experiment_logs" / "s2s_geographic_stratified_summary.csv")

    plot_delta_maps(lats, lons, grid_stats, ROOT / "paper_draft" / "figures" / "s2s_delta_rmse_significance.pdf")
    plot_monthly_heatmap(monthly_rows, ROOT / "paper_draft" / "figures" / "s2s_monthly_skill_heatmap.pdf")
    plot_stratified_bars(strat_summary, ROOT / "paper_draft" / "figures" / "s2s_geographic_stratification.pdf")
    print("wrote diagnostic figures and CSV summaries")


if __name__ == "__main__":
    main()
