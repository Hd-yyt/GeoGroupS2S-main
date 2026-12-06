import re
from collections import OrderedDict
from bisect import bisect_right
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import torch
import xarray as xr
from torch.utils.data import Dataset

from CIRT import config


DEFAULT_HISTORY_LITE_VARS = [
    'geopotential-500',
    'geopotential-850',
    'temperature-850',
    'u_component_of_wind-850',
    'v_component_of_wind-850',
    '2m_temperature',
    '10m_u_component_of_wind',
    '10m_v_component_of_wind',
]


def _as_bool(value, default=False):
    if value is None:
        return default
    return bool(value)


def history_lite_extra_channels(
    history_lite: Dict,
    pressure_vars: Sequence[str],
    single_vars: Sequence[str],
) -> int:
    """Return the number of channels appended by the HistoryLite encoder."""
    if not history_lite or not history_lite.get('enabled', False):
        return 0

    variables = history_lite.get('variables') or DEFAULT_HISTORY_LITE_VARS
    valid_count = 0
    pressure_vars = list(pressure_vars)
    single_vars = list(single_vars)

    for name in variables:
        if '-' in name:
            raw_name, level_str = name.rsplit('-', 1)
            if raw_name in pressure_vars and level_str.isdigit() and int(level_str) in config.PRESSURE_LEVELS:
                valid_count += 1
        elif name in single_vars:
            valid_count += 1

    lag_count = len(history_lite.get('lags', [7, 14]))
    mean_count = len(history_lite.get('mean_windows', []))
    parts = 0
    if _as_bool(history_lite.get('include_lagged'), True):
        parts += lag_count
    if _as_bool(history_lite.get('include_tendencies'), True):
        parts += lag_count
    if _as_bool(history_lite.get('include_means'), False):
        parts += mean_count
    if _as_bool(history_lite.get('include_mean_anomalies'), False):
        parts += mean_count
    return valid_count * parts


class S2SDataset(Dataset):
    def __init__(
        self,
        data_dir: str,
        years: List[int],
        n_step: int = 1,
        lead_time: int = 1,
        kernel_size: int = 4,
        single_vars: List[str] = [],
        pred_single_vars: List[str] = [],
        pred_pressure_vars: List[str] = [],
        is_normalized: bool = True,
        static_feature_names: List[str] = [],
        static_feature_path: str = None,
        max_open_cache_shards: int = 2,
        history_lite: Dict = None,
    ) -> None:
        self.data_dir = [
            Path(data_dir) / 'pressure_level_1.5',
            Path(data_dir) / 'single_level_1.5',
        ]
        self.normalization_file = [
            Path(data_dir) / 'climatology_1.5' / 'climatology_pressure_level_1.5_new.zarr',
            Path(data_dir) / 'climatology_1.5' / 'climatology_single_level_1.5_new.zarr',
        ]

        self.years = [str(year) for year in years]
        self.n_step = n_step
        self.lead_time = lead_time
        self.single_vars = single_vars
        self.pred_single_vars = pred_single_vars
        self.pred_pressure_vars = pred_pressure_vars
        self.is_normalized = is_normalized
        self.static_feature_names = static_feature_names
        self.static_feature_path = Path(static_feature_path) if static_feature_path else Path(data_dir) / 'static' / 'static_features_1.5deg.npz'
        self.history_lite = history_lite or {}
        self.cache_dir = Path(data_dir) / 'cache'
        self.cache_mode = False
        self.cache_shard_mode = False
        self.cache_shards = []
        self.max_open_cache_shards = max(2, int(max_open_cache_shards))
        self._open_cache_shards = OrderedDict()

        pressure_level_files, single_level_files = [], []
        for year in self.years:
            pattern = rf'.*{year}\d{{4}}\.zarr$'
            curr_files_p = list(self.data_dir[0].glob(f'*{year}*.zarr'))
            curr_files_s = list(self.data_dir[1].glob(f'*{year}*.zarr'))
            pressure_level_files.extend([f for f in curr_files_p if re.match(pattern, f.name)])
            single_level_files.extend([f for f in curr_files_s if re.match(pattern, f.name)])

        pressure_level_files.sort()
        single_level_files.sort()
        self.file_paths = [pressure_level_files, single_level_files]
        self._maybe_load_compiled_cache()

        norm_p_ds = xr.open_dataset(self.normalization_file[0], engine='zarr')
        norm_s_ds = xr.open_dataset(self.normalization_file[1], engine='zarr')

        self.mean_p = norm_p_ds['mean'].values[:, np.newaxis, np.newaxis]
        self.sigma_p = norm_p_ds['sigma'].values[:, np.newaxis, np.newaxis]
        self.mean_s = norm_s_ds['mean'].sel(param=self.single_vars).values[:, np.newaxis, np.newaxis]
        self.sigma_s = norm_s_ds['sigma'].sel(param=self.single_vars).values[:, np.newaxis, np.newaxis]

        p_target_names = [f"{p}-{l}" for p in self.pred_pressure_vars for l in config.PRESSURE_LEVELS]
        self.mean_p_pred = norm_p_ds['mean'].sel(param=p_target_names).values[:, np.newaxis, np.newaxis]
        self.sigma_p_pred = norm_p_ds['sigma'].sel(param=p_target_names).values[:, np.newaxis, np.newaxis]
        self.mean_s_pred = norm_s_ds['mean'].sel(param=self.pred_single_vars).values[:, np.newaxis, np.newaxis]
        self.sigma_s_pred = norm_s_ds['sigma'].sel(param=self.pred_single_vars).values[:, np.newaxis, np.newaxis]

        sample_ds = xr.open_dataset(self.file_paths[0][0], engine='zarr')
        self.lats = sample_ds.latitude.values
        self.lons = sample_ds.longitude.values
        lat_grid, lon_grid = np.meshgrid(self.lats, self.lons, indexing='ij')
        lat_grid_norm = (lat_grid + 90) / 180.0
        lon_grid_norm = lon_grid / 360.0

        coord_channels = [lat_grid_norm, lon_grid_norm]
        if self.static_feature_names:
            static_data = np.load(self.static_feature_path, allow_pickle=True)
            available_static = set(static_data['feature_names'].tolist())
            for name in self.static_feature_names:
                if name not in available_static:
                    raise KeyError(f"Static feature '{name}' not found in {self.static_feature_path}")
                coord_channels.append(static_data[name].astype(np.float32))
        self.lat_lon_grid = torch.tensor(np.stack(coord_channels, axis=0)).float()

        self.single_var_to_idx = {name: idx for idx, name in enumerate(self.single_vars)}
        self.pred_single_indices = [self.single_var_to_idx[name] for name in self.pred_single_vars]
        self._setup_history_lite()

        if self.cache_mode:
            self.timestamps = np.load(self.timestamp_cache_path, mmap_mode='r')
            self.pressure_cache = None
            self.single_cache = None
            self.single_cache_vars = np.load(self.single_var_cache_path, allow_pickle=True).tolist()
        elif self.cache_shard_mode:
            self._load_cache_shards()

    def _setup_history_lite(self):
        self.history_enabled = bool(self.history_lite.get('enabled', False))
        self.history_lags = [int(lag) for lag in self.history_lite.get('lags', [7, 14])]
        self.history_mean_windows = [int(window) for window in self.history_lite.get('mean_windows', [])]
        self.history_include_lagged = _as_bool(self.history_lite.get('include_lagged'), True)
        self.history_include_tendencies = _as_bool(self.history_lite.get('include_tendencies'), True)
        self.history_include_means = _as_bool(self.history_lite.get('include_means'), False)
        self.history_include_mean_anomalies = _as_bool(self.history_lite.get('include_mean_anomalies'), False)
        self.history_variables = self.history_lite.get('variables') or DEFAULT_HISTORY_LITE_VARS
        self.history_selected_indices = self._resolve_history_variables(self.history_variables)

        lag_offset = max(self.history_lags) if self.history_lags else 0
        mean_offset = max((window - 1 for window in self.history_mean_windows), default=0)
        self.history_offset = max(lag_offset, mean_offset) if self.history_enabled else 0

        if self.history_enabled and not self.history_selected_indices:
            raise ValueError("HistoryLite is enabled but no valid history variables were resolved.")

    def _resolve_history_variables(self, variables):
        pressure_vars = self.pred_pressure_vars or config.ERA5_PRESSURE_LIST
        pressure_lookup = {}
        for var_idx, var_name in enumerate(pressure_vars):
            for level_idx, level in enumerate(config.PRESSURE_LEVELS):
                pressure_lookup[f'{var_name}-{level}'] = var_idx * len(config.PRESSURE_LEVELS) + level_idx

        single_lookup = {name: idx for idx, name in enumerate(self.single_vars)}
        selected = []
        missing = []
        for name in variables:
            if '-' in name:
                if name in pressure_lookup:
                    selected.append(('pressure', pressure_lookup[name], name))
                else:
                    missing.append(name)
            elif name in single_lookup:
                selected.append(('single', single_lookup[name], name))
            else:
                missing.append(name)

        if self.history_enabled and missing:
            raise KeyError(f"HistoryLite variables not found in dataset channels: {missing}")
        return selected

    def __getstate__(self):
        state = self.__dict__.copy()
        # Windows DataLoader workers use spawn and pickle the Dataset.  Keep the
        # pickled state lightweight by reopening large memmap shards per worker.
        state['pressure_cache'] = None
        state['single_cache'] = None
        state['_open_cache_shards'] = OrderedDict()
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        if not hasattr(self, '_open_cache_shards'):
            self._open_cache_shards = OrderedDict()

    @staticmethod
    def _close_memmap(array):
        mmap_obj = getattr(array, '_mmap', None)
        if mmap_obj is not None:
            mmap_obj.close()

    @classmethod
    def _close_open_shard(cls, shard):
        if shard is None:
            return
        for array in shard.values():
            cls._close_memmap(array)

    @lru_cache(maxsize=256)
    def _load_pressure_file(self, path_str):
        ds = xr.open_dataset(Path(path_str), engine='zarr')
        return ds[config.ERA5_PRESSURE_LIST].to_array().fillna(0.0).values

    @lru_cache(maxsize=256)
    def _load_single_file(self, path_str):
        ds = xr.open_dataset(Path(path_str), engine='zarr')
        return ds[self.single_vars].to_array().fillna(0.0).values

    @lru_cache(maxsize=256)
    def _load_pred_single_file(self, path_str):
        ds = xr.open_dataset(Path(path_str), engine='zarr')
        return ds[self.pred_single_vars].to_array().fillna(0.0).values

    def _maybe_load_compiled_cache(self):
        year_key = '_'.join(self.years)
        self.pressure_cache_path = self.cache_dir / f'pressure_{year_key}.npy'
        self.single_cache_path = self.cache_dir / f'single_{year_key}.npy'
        self.timestamp_cache_path = self.cache_dir / f'timestamps_{year_key}.npy'
        self.single_var_cache_path = self.cache_dir / f'single_vars_{year_key}.npy'

        if all(path.exists() for path in [
            self.pressure_cache_path,
            self.single_cache_path,
            self.timestamp_cache_path,
            self.single_var_cache_path,
        ]):
            self.cache_mode = True
            return

        shard_candidates = []
        for year in self.years:
            shard_paths = (
                self.cache_dir / f'pressure_{year}.npy',
                self.cache_dir / f'single_{year}.npy',
                self.cache_dir / f'timestamps_{year}.npy',
                self.cache_dir / f'single_vars_{year}.npy',
            )
            if all(path.exists() for path in shard_paths):
                shard_candidates.append(shard_paths)

        if len(shard_candidates) == len(self.years):
            self.cache_shard_mode = True
            self.cache_shards = shard_candidates

    def _load_cache_shards(self):
        self.pressure_shards = []
        self.single_shards = []
        self.timestamp_shards = []
        self.shard_lengths = []
        self.shard_offsets = []
        offset = 0

        for pressure_path, single_path, timestamp_path, single_var_path in self.cache_shards:
            pressure_mm = np.load(pressure_path, mmap_mode='r')
            single_mm = np.load(single_path, mmap_mode='r')
            timestamps = np.load(timestamp_path, mmap_mode='r')
            single_vars = np.load(single_var_path, allow_pickle=True).tolist()

            try:
                if pressure_mm.shape[0] != single_mm.shape[0] or pressure_mm.shape[0] != len(timestamps):
                    continue
                if single_vars != self.single_vars:
                    continue

                # Keep only metadata at construction time. Opening all annual
                # memmaps at once makes Windows count tens of GB as active memory.
                self.pressure_shards.append(None)
                self.single_shards.append(None)
                self.timestamp_shards.append(None)
                self.shard_lengths.append(len(timestamps))
                self.shard_offsets.append(offset)
                offset += len(timestamps)
            finally:
                self._close_memmap(pressure_mm)
                self._close_memmap(single_mm)
                self._close_memmap(timestamps)

        self.total_cache_length = offset
        self._open_cache_shards = OrderedDict()
        if not self.shard_lengths:
            self.cache_shard_mode = False

    def _ensure_cache_arrays(self):
        if self.cache_mode and self.pressure_cache is None:
            self.pressure_cache = np.load(self.pressure_cache_path, mmap_mode='r')
            self.single_cache = np.load(self.single_cache_path, mmap_mode='r')

    def _ensure_cache_shards(self):
        if self.cache_shard_mode and not getattr(self, 'shard_lengths', None):
            self._load_cache_shards()

    def _open_cache_shard(self, shard_idx):
        if shard_idx in self._open_cache_shards:
            self._open_cache_shards.move_to_end(shard_idx)
            return self._open_cache_shards[shard_idx]

        pressure_path, single_path, timestamp_path, _ = self.cache_shards[shard_idx]
        shard = {
            'pressure': np.load(pressure_path, mmap_mode='r'),
            'single': np.load(single_path, mmap_mode='r'),
            'timestamp': np.load(timestamp_path, mmap_mode='r'),
        }
        self._open_cache_shards[shard_idx] = shard
        while len(self._open_cache_shards) > self.max_open_cache_shards:
            _, old_shard = self._open_cache_shards.popitem(last=False)
            self._close_open_shard(old_shard)
        return shard

    def _resolve_shard_index(self, global_idx):
        shard_idx = bisect_right(self.shard_offsets, global_idx) - 1
        local_idx = global_idx - self.shard_offsets[shard_idx]
        return shard_idx, local_idx

    def _get_cached_entry(self, global_idx):
        shard_idx, local_idx = self._resolve_shard_index(global_idx)
        shard = self._open_cache_shard(shard_idx)
        pressure = shard['pressure'][local_idx]
        single = shard['single'][local_idx]
        timestamp = shard['timestamp'][local_idx]
        return pressure, single, timestamp

    def _normalize_pressure(self, pressure):
        pressure = np.asarray(pressure)
        if pressure.ndim == 4:
            return (pressure - self.mean_p[np.newaxis, ...]) / self.sigma_p[np.newaxis, ...]
        return (pressure - self.mean_p) / self.sigma_p

    def _normalize_single(self, single):
        single = np.asarray(single)
        if single.ndim == 4:
            return (single - self.mean_s[np.newaxis, ...]) / self.sigma_s[np.newaxis, ...]
        return (single - self.mean_s) / self.sigma_s

    def _load_raw_entry(self, global_idx, shard_mode=False):
        if self.cache_mode:
            return self.pressure_cache[global_idx], self.single_cache[global_idx]
        if shard_mode:
            pressure, single, _ = self._get_cached_entry(global_idx)
            return pressure, single

        pressure = self._load_pressure_file(str(self.file_paths[0][global_idx])).reshape(-1, 121, 240)
        if len(self.single_vars) > 0:
            single = self._load_single_file(str(self.file_paths[1][global_idx])).reshape(-1, 121, 240)
        else:
            single = np.empty((0, pressure.shape[-2], pressure.shape[-1]), dtype=pressure.dtype)
        return pressure, single

    def _load_raw_window(self, start_idx, end_idx, shard_mode=False):
        if self.cache_mode:
            return self.pressure_cache[start_idx:end_idx], self.single_cache[start_idx:end_idx]
        if shard_mode:
            return (
                self._get_cached_window('pressure', start_idx, end_idx),
                self._get_cached_window('single', start_idx, end_idx),
            )

        pressure = np.stack(
            [self._load_pressure_file(str(self.file_paths[0][step_idx])).reshape(-1, 121, 240)
             for step_idx in range(start_idx, end_idx)],
            axis=0,
        )
        if len(self.single_vars) > 0:
            single = np.stack(
                [self._load_single_file(str(self.file_paths[1][step_idx])).reshape(-1, 121, 240)
                 for step_idx in range(start_idx, end_idx)],
                axis=0,
            )
        else:
            single = np.empty((pressure.shape[0], 0, pressure.shape[-2], pressure.shape[-1]), dtype=pressure.dtype)
        return pressure, single

    def _select_history_channels(self, pressure, single):
        selected = []
        for source, channel_idx, _ in self.history_selected_indices:
            if source == 'pressure':
                selected.append(pressure[channel_idx])
            else:
                selected.append(single[channel_idx])
        return np.stack(selected, axis=0).astype(np.float32, copy=False)

    def _history_window_mean(self, pressure_window, single_window):
        # Normalize and reduce only the variables consumed by HistoryLite.
        # Keep normalize-then-float32-mean (including its rounding) unchanged.
        selected_means = {}
        for source, raw, mean, sigma in [
            ('pressure', pressure_window, self.mean_p, self.sigma_p),
            ('single', single_window, self.mean_s, self.sigma_s),
        ]:
            indices = list(dict.fromkeys(i for kind, i, _ in self.history_selected_indices if kind == source))
            if not indices:
                continue
            selected = raw[:, indices]
            if self.is_normalized:
                selected = (selected - mean[indices][np.newaxis]) / sigma[indices][np.newaxis]
            reduced = selected.mean(axis=0, dtype=np.float32)
            for position, channel in enumerate(indices):
                selected_means[(source, channel)] = reduced[position]
        return np.stack([selected_means[(source, channel)]
                         for source, channel, _ in self.history_selected_indices], axis=0).astype(np.float32, copy=False)

    def _build_input_tensor(self, idx, pressure, single, shard_mode=False):
        if self.is_normalized:
            pressure = self._normalize_pressure(pressure)
            single = self._normalize_single(single)

        x_parts = [
            torch.from_numpy(np.asarray(pressure)),
            torch.from_numpy(np.asarray(single)),
        ]

        if self.history_enabled:
            current_selected = self._select_history_channels(pressure, single)
            history_parts = []

            for lag in self.history_lags:
                lag_pressure, lag_single = self._load_raw_entry(idx - lag, shard_mode=shard_mode)
                if self.is_normalized:
                    lag_pressure = self._normalize_pressure(lag_pressure)
                    lag_single = self._normalize_single(lag_single)
                lag_selected = self._select_history_channels(lag_pressure, lag_single)
                if self.history_include_lagged:
                    history_parts.append(lag_selected)
                if self.history_include_tendencies:
                    history_parts.append(current_selected - lag_selected)

            if self.history_include_means or self.history_include_mean_anomalies:
                for window in self.history_mean_windows:
                    start_idx = idx - window + 1
                    pressure_window, single_window = self._load_raw_window(start_idx, idx + 1, shard_mode=shard_mode)
                    mean_selected = self._history_window_mean(pressure_window, single_window)
                    if self.history_include_means:
                        history_parts.append(mean_selected)
                    if self.history_include_mean_anomalies:
                        history_parts.append(current_selected - mean_selected)

            if history_parts:
                x_parts.append(torch.from_numpy(np.concatenate(history_parts, axis=0)))

        return torch.cat(x_parts, dim=0).float()

    def _get_cached_window(self, kind, start_idx, end_idx):
        chunks = []
        cursor = start_idx
        while cursor < end_idx:
            shard_idx, local_idx = self._resolve_shard_index(cursor)
            shard_end = self.shard_offsets[shard_idx] + self.shard_lengths[shard_idx]
            next_cursor = min(end_idx, shard_end)
            shard = self._open_cache_shard(shard_idx)
            chunks.append(shard[kind][local_idx:local_idx + (next_cursor - cursor)])
            cursor = next_cursor
        if len(chunks) == 1:
            return chunks[0]
        return np.concatenate(chunks, axis=0)

    def _target_windows(self):
        windows = [(0, 14), (14, 28)]
        if self.lead_time != 15 and self.n_step >= 42:
            windows.append((28, 42))
        return windows

    def _build_cached_targets(self, idx, shard_mode=False):
        targets = []
        for start, end in self._target_windows():
            window_start = idx + self.lead_time + start
            window_end = idx + self.lead_time + end
            if shard_mode:
                p_window = self._get_cached_window('pressure', window_start, window_end)
                s_window = self._get_cached_window('single', window_start, window_end)
            else:
                p_window = self.pressure_cache[window_start:window_end]
                s_window = self.single_cache[window_start:window_end]

            p_mean = p_window.mean(axis=0, dtype=np.float32)
            target_parts = []
            if self.is_normalized:
                p_mean = (p_mean - self.mean_p_pred) / self.sigma_p_pred
            target_parts.append(torch.from_numpy(np.asarray(p_mean)))

            if len(self.pred_single_indices) > 0:
                s_mean = s_window[:, self.pred_single_indices].mean(axis=0, dtype=np.float32)
                if self.is_normalized:
                    s_mean = (s_mean - self.mean_s_pred) / self.sigma_s_pred
                target_parts.append(torch.from_numpy(np.asarray(s_mean)))

            targets.append(torch.cat(target_parts, dim=0).float())
        return torch.stack(targets, dim=0)

    def __len__(self):
        if self.cache_mode:
            return len(self.timestamps) - self.n_step - self.lead_time - self.history_offset
        if self.cache_shard_mode:
            return self.total_cache_length - self.n_step - self.lead_time - self.history_offset
        return len(self.file_paths[0]) - self.n_step - self.lead_time - self.history_offset

    def _aggregate_targets(self, output_full):
        return torch.stack([torch.mean(output_full[start:end].float(), dim=0) for start, end in self._target_windows()], dim=0)

    def _get_doy_index(self, timestamp_value):
        if isinstance(timestamp_value, np.datetime64):
            dt = timestamp_value.astype('datetime64[s]').astype(object)
        elif isinstance(timestamp_value, datetime):
            dt = timestamp_value
        else:
            dt = datetime.utcfromtimestamp(timestamp_value / 1e9)
        return dt.timetuple().tm_yday - 1

    def __getitem__(self, idx):
        idx = idx + self.history_offset
        pred_indices = [target_idx for target_idx in range(idx + self.lead_time, idx + self.lead_time + self.n_step)]

        if self.cache_mode:
            self._ensure_cache_arrays()
            p_in = self.pressure_cache[idx]
            s_in = self.single_cache[idx]

            x = self._build_input_tensor(idx, p_in, s_in)
            y = self._build_cached_targets(idx)
            timestamp = int(self._get_doy_index(self.timestamps[idx]))
            return timestamp, x, y, self.lat_lon_grid

        if self.cache_shard_mode:
            self._ensure_cache_shards()
            p_in, s_in, timestamp_value = self._get_cached_entry(idx)

            x = self._build_input_tensor(idx, p_in, s_in, shard_mode=True)
            y = self._build_cached_targets(idx, shard_mode=True)
            timestamp = int(self._get_doy_index(timestamp_value))
            return timestamp, x, y, self.lat_lon_grid

        ds_p = xr.open_dataset(self.file_paths[0][idx], engine='zarr')
        p_in = self._load_pressure_file(str(self.file_paths[0][idx]))
        p_in = p_in.reshape(-1, p_in.shape[-2], p_in.shape[-1])

        s_in = None
        if len(self.single_vars) > 0:
            s_in = self._load_single_file(str(self.file_paths[1][idx]))
            s_in = s_in.reshape(-1, s_in.shape[-2], s_in.shape[-1])
        else:
            s_in = np.empty((0, p_in.shape[-2], p_in.shape[-1]), dtype=p_in.dtype)

        p_preds, s_preds = [], []
        for step_idx in pred_indices:
            p_preds.append(self._load_pressure_file(str(self.file_paths[0][step_idx])))
            if len(self.pred_single_vars) > 0:
                s_preds.append(self._load_pred_single_file(str(self.file_paths[1][step_idx])))

        p_preds = np.array(p_preds).reshape(len(p_preds), -1, 121, 240)
        s_preds = np.array(s_preds)

        if self.is_normalized:
            p_preds = (p_preds - self.mean_p_pred[np.newaxis, ...]) / self.sigma_p_pred[np.newaxis, ...]
            if len(s_preds) > 0:
                s_preds = (s_preds - self.mean_s_pred[np.newaxis, ...]) / self.sigma_s_pred[np.newaxis, ...]

        x = self._build_input_tensor(idx, p_in, s_in)

        y_parts = [torch.from_numpy(np.asarray(p_preds))]
        if len(s_preds) > 0:
            y_parts.append(torch.from_numpy(np.asarray(s_preds)))
        output_full = torch.cat(y_parts, dim=1)

        y = self._aggregate_targets(output_full)
        timestamp = int(self._get_doy_index(ds_p.time.values))
        return timestamp, x, y, self.lat_lon_grid


