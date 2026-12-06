import xarray as xr
from tqdm import tqdm
from pathlib import Path
import argparse
import numpy as np
import config
import re

import logging
logging.basicConfig(level=logging.INFO)
import warnings
warnings.filterwarnings("ignore")
    

def main(args):

    if args.dataset_name=='pressure_level_1.5':
        data_dir = Path(config.DATA_DIR) / 'pressure_level_1.5'
    elif args.dataset_name=='single_level_1.5':
        data_dir = Path(config.DATA_DIR) / 'single_level_1.5'
    
    # Set output directory
    output_dir = Path(config.DATA_DIR) / 'climatology_1.5'
    output_dir.mkdir(parents=True, exist_ok=True)
    

    print('Computing climatology including spatial domain...')
    
    output_file = output_dir / f'climatology_{args.dataset_name}_new.zarr'
    
    ## Collect all files
    dataset_files = list(data_dir.glob('*.zarr'))
    dataset_files.sort()
    climatology_mean = list()
    climatology_sigma = list()

    if args.dataset_name == 'single_level_1.5':
        PARAMS = config.ERA5_SINGLE_LEVEL
    elif args.dataset_name == 'pressure_level_1.5':
        PARAMS = config.ERA5_PRESSURE_LEVEL

    for params in PARAMS:
        running_sum = None
        running_sq_sum = None
        running_count = None

        for dataset_file in tqdm(dataset_files):
            ds = xr.open_dataset(dataset_file, engine='zarr')
            ds = ds[[params]]
            values = ds.to_array().values.astype(np.float64)
            values = values.reshape(-1, values.shape[-2], values.shape[-1])

            channel_sum = np.nansum(values, axis=(1, 2))
            channel_sq_sum = np.nansum(np.square(values), axis=(1, 2))
            channel_count = np.sum(~np.isnan(values), axis=(1, 2))

            if running_sum is None:
                running_sum = channel_sum
                running_sq_sum = channel_sq_sum
                running_count = channel_count
            else:
                running_sum += channel_sum
                running_sq_sum += channel_sq_sum
                running_count += channel_count

        mean = running_sum / np.maximum(running_count, 1)
        var = running_sq_sum / np.maximum(running_count, 1) - np.square(mean)
        var = np.maximum(var, 0.0)
        sigma = np.sqrt(var)

        climatology_mean.extend(mean.tolist())
        climatology_sigma.extend(sigma.tolist())
        
    if args.dataset_name == 'single_level_1.5':
        param_string = PARAMS
    elif args.dataset_name == 'pressure_level_1.5':
        param_string = [f"{param}-{level}" for param in config.ERA5_PRESSURE_LEVEL for level in config.PRESSURE_LEVELS]

    climatology_mean = np.array(climatology_mean)
    climatology_sigma = np.array(climatology_sigma)
    # Climatology dataset construction
    ds = xr.Dataset(
        {
            'mean': (('param'), climatology_mean),
            'sigma': (('param'), climatology_sigma),
        },

        coords = {
            'param': param_string,
        }
    )

    # Save climatology
    ds.to_zarr(output_file, mode='w')
    

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_name',default='single_level_1.5', choices=['single_level_1.5','pressure_level_1.5'])

    args = parser.parse_args()
    main(args)
