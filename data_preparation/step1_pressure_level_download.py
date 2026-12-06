import os
import xarray as xr
import numpy as np
from datetime import datetime
import pandas as pd
import argparse
import config
from tqdm import tqdm
import traceback


def main(args):
    # Open the remote Zarr dataset on Google Cloud Storage.
    print("Opening Zarr dataset from GCS...")
    a = xr.open_zarr('gs://weatherbench2/datasets/era5_daily/1959-2023_01_10-full_37-1h-0p25deg-chunk-1-s2s.zarr')

    # Define the study period.
    start_date = datetime(1979, 1, 1)
    end_date = datetime(2018, 12, 31)
    date_range = pd.date_range(start_date, end_date)

    # Create the output directory.
    output_dir = f"{config.DATA_DIR}/pressure_level_1.5"
    os.makedirs(output_dir, exist_ok=True)

    # Downsample from 0.25 degrees to approximately 1.5 degrees.
    lat_idx = np.arange(0, len(a.latitude), 6)
    lon_idx = np.arange(0, len(a.longitude), 6)

    # Process one day at a time.
    for single_date in tqdm(date_range, desc="Processing pressure level data"):
        date_str = single_date.strftime('%Y-%m-%d')
        yyyymmdd = single_date.strftime('%Y%m%d')
        output_daily_file = f"{output_dir}/era5_pressure_full_1.5deg_{yyyymmdd}.zarr"

        # Skip dates that have already been processed.
        if os.path.exists(output_daily_file):
            continue

        try:
            # Select the current date and requested variables.
            daily_data = a.sel(time=date_str)[config.ERA5_PRESSURE_LEVEL]

            # Retain the date components for compatibility with the original pipeline.
            yy, mm, dd = daily_data.time.dt.strftime('%Y-%m-%d').item().split('-')

            # Select the requested pressure levels.
            pressure_levels_indices = np.where(np.isin(a.level.values, config.PRESSURE_LEVELS))[0]
            daily_data = daily_data.isel(level=pressure_levels_indices)

            # Apply spatial downsampling.
            daily_data = daily_data.isel(latitude=lat_idx, longitude=lon_idx)

            # Replace missing values with zero.
            daily_data = daily_data.fillna(0)

            # Write the daily data to a local Zarr store.
            daily_data.to_zarr(output_daily_file)

        except KeyError as e:
            # Handle dates that are absent from the source dataset.
            error_msg = f"Date {date_str} not found in dataset: {e}"
            print(f"\nWARNING: {error_msg}")
            with open(os.path.join(output_dir, "errors.log"), "a") as logf:
                logf.write(f"{date_str}: {error_msg}\n")

        except Exception as e:
            # Record other failures, including network and I/O errors.
            error_msg = f"Unexpected error on {date_str}: {e}"
            print(f"\nERROR: {error_msg}")
            traceback.print_exc()
            with open(os.path.join(output_dir, "errors.log"), "a") as logf:
                logf.write(f"{date_str}: {str(e)}\n")
                logf.write(traceback.format_exc() + "\n")
            continue


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download and downsample ERA5 pressure level data.")
    args = parser.parse_args()
    main(args)
