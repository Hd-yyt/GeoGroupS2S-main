from pathlib import Path
import argparse
import re
import sys

import numpy as np
import xarray as xr
import yaml

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from geogroups2s import config


def build_year_cache(data_dir: Path, year: int, single_vars):
    pressure_dir = data_dir / "pressure_level_1.5"
    single_dir = data_dir / "single_level_1.5"
    cache_dir = data_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    pattern = re.compile(rf".*_{year}\d{{4}}\.zarr$")
    pressure_files = sorted(path for path in pressure_dir.glob(f"*{year}*.zarr") if pattern.match(path.name))
    single_files = sorted(path for path in single_dir.glob(f"*{year}*.zarr") if pattern.match(path.name))
    if not pressure_files or not single_files:
        raise FileNotFoundError(f"No zarr files found for year {year}")

    pressure_out = cache_dir / f"pressure_{year}.npy"
    single_out = cache_dir / f"single_{year}.npy"
    timestamp_out = cache_dir / f"timestamps_{year}.npy"
    single_var_out = cache_dir / f"single_vars_{year}.npy"

    pressure_shape = (len(pressure_files), len(config.ERA5_PRESSURE_LIST) * len(config.PRESSURE_LEVELS), 121, 240)
    single_shape = (len(single_files), len(single_vars), 121, 240)

    pressure_mm = np.lib.format.open_memmap(pressure_out, mode="w+", dtype=np.float32, shape=pressure_shape)
    single_mm = np.lib.format.open_memmap(single_out, mode="w+", dtype=np.float32, shape=single_shape)
    timestamps = np.empty(len(pressure_files), dtype="datetime64[ns]")

    for idx, (p_file, s_file) in enumerate(zip(pressure_files, single_files)):
        ds_p = xr.open_dataset(p_file, engine="zarr")
        ds_s = xr.open_dataset(s_file, engine="zarr")

        pressure_mm[idx] = ds_p[config.ERA5_PRESSURE_LIST].to_array().fillna(0.0).values.reshape(-1, 121, 240)
        single_mm[idx] = ds_s[single_vars].to_array().fillna(0.0).values.reshape(-1, 121, 240)
        timestamps[idx] = ds_p.time.values

        if (idx + 1) % 50 == 0 or idx + 1 == len(pressure_files):
            print(f"{year}: cached {idx + 1}/{len(pressure_files)}")

    np.save(timestamp_out, timestamps)
    np.save(single_var_out, np.array(single_vars, dtype=object))
    print(f"cache ready for {year}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/geogroups2s_slowclimate.yaml")
    parser.add_argument("--years", nargs="+", type=int, required=True)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    data_dir = Path(cfg["data_args"]["data_dir"])
    single_vars = cfg["data_args"]["single_vars"]

    for year in args.years:
        build_year_cache(data_dir, year, single_vars)


if __name__ == "__main__":
    main()
