# Data preparation and expected layout

The experiments use ERA5 daily fields from the public WeatherBench2 Zarr
store:

`gs://weatherbench2/datasets/era5_daily/1959-2023_01_10-full_37-1h-0p25deg-chunk-1-s2s.zarr`

The scripts in `data_preparation/` select 1979--2018 and subsample every sixth
latitude/longitude point to the 121 x 240 grid used here. The split is
1979--2016 for training, 2017 for validation, and 2018 for testing.

Run the preparation scripts from the archive root. They write:

```text
data/S2S/
  pressure_level_1.5/
    era5_pressure_full_1.5deg_YYYYMMDD.zarr/
  single_level_1.5/
    era5_single_full_1.5deg_YYYYMMDD.zarr/
  climatology_1.5/
    climatology_pressure_level_1.5_new.zarr/
    climatology_single_level_1.5_new.zarr/
  static/
    static_features_1.5deg.npz
  cache/
    pressure_YEAR.npy
    single_YEAR.npy
    timestamps_YEAR.npy
    single_vars_YEAR.npy
```

Commands:

```bash
python data_preparation/step1_pressure_level_download.py
python data_preparation/step2_single_level_download.py
python data_preparation/step3_compute_climatology.py --dataset_name pressure_level_1.5
python data_preparation/step3_compute_climatology.py --dataset_name single_level_1.5
python scripts/build_static_features.py --data_dir data/S2S
python scripts/build_year_cache.py \
  --config configs/geogroups2s_slowclimate.yaml \
  --years 1979 1980 1981 1982 1983 1984 1985 1986 1987 1988 1989 \
          1990 1991 1992 1993 1994 1995 1996 1997 1998 1999 \
          2000 2001 2002 2003 2004 2005 2006 2007 2008 2009 \
          2010 2011 2012 2013 2014 2015 2016 2017 2018
```

The complete ERA5 derivative is not included because of its size. Reviewers
must also comply with the source dataset's terms and availability.
