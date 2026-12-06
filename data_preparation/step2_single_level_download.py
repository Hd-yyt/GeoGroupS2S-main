import argparse
import os

import numpy as np
import pandas as pd
import xarray as xr
from tqdm import tqdm

import config

DATASET_URL = 'gs://weatherbench2/datasets/era5_daily/1959-2023_01_10-full_37-1h-0p25deg-chunk-1-s2s.zarr'


def disable_proxies():
    for key in ['HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY', 'http_proxy', 'https_proxy', 'all_proxy']:
        os.environ.pop(key, None)
    os.environ['NO_PROXY'] = '*'
    os.environ['no_proxy'] = '*'


def main(args):
    disable_proxies()
    print('Opening full ERA5 Zarr dataset from Google Cloud Storage...')
    full_ds = xr.open_zarr(
        DATASET_URL,
        storage_options={'token': 'anon'},
        consolidated=True,
    )
    needed_vars = config.ERA5_SINGLE_LEVEL + ['time', 'latitude', 'longitude']
    ds = full_ds[needed_vars]
    start_date = pd.Timestamp(args.start_date)
    end_date = pd.Timestamp(args.end_date)
    date_range = pd.date_range(start_date, end_date)
    output_dir = os.path.join(config.DATA_DIR, 'single_level_1.5')
    os.makedirs(output_dir, exist_ok=True)
    lat_idx = np.arange(0, len(ds.latitude), 6)
    lon_idx = np.arange(0, len(ds.longitude), 6)
    for single_date in tqdm(date_range, desc='Downloading single-level data'):
        yyyymmdd = single_date.strftime('%Y%m%d')
        output_daily_file = os.path.join(output_dir, f'era5_single_full_1.5deg_{yyyymmdd}.zarr')
        if os.path.exists(output_daily_file):
            continue
        try:
            daily_data = ds[config.ERA5_SINGLE_LEVEL].sel(time=single_date.strftime('%Y-%m-%d'))
            daily_data = daily_data.isel(latitude=lat_idx, longitude=lon_idx)
            daily_data = daily_data.fillna(0)
            daily_data.to_zarr(output_daily_file, mode='w')
        except KeyError:
            print(f'Date {single_date} not found in dataset.')
            with open(os.path.join(output_dir, 'missing_dates.log'), 'a', encoding='utf-8') as f:
                f.write(f'{single_date}\n')
        except Exception as e:
            print(f'Failed to process {single_date}: {e}')
            with open(os.path.join(output_dir, 'download_errors.log'), 'a', encoding='utf-8') as f:
                f.write(f'{single_date}: {e}\n')
    print('Single-level download completed!')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Download ERA5 single-level daily data at ~1.5 degree resolution.')
    parser.add_argument('--start_date', default='1979-01-01')
    parser.add_argument('--end_date', default='2018-12-31')
    args = parser.parse_args()
    main(args)
