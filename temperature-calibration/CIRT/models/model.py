import os
import torch
import xarray as xr
import numpy as np
import lightning.pytorch as pl
from pathlib import Path
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from CIRT import dataset, config, utils, criterion
from CIRT.sam import SAM
from CIRT.models import CirT, CirTOriginal, CirTLite, CirTRefined, CirTLocalFFN, CirTChannelGate, CirTGeoCLIP, CirTStaticAware, CirTStaticGroupHeads, GeoSeasonDilatedNet, GeoSeasonHybridNet, STELLAS2S


class WeatherDataAugmentation:
    """气象数据专用增强模块，适用于小样本场景"""
    def __init__(self, enable_augmentation=True):
        self.enable_augmentation = enable_augmentation
        self.spatial_shift_max = 2
        self.noise_std = 0.05
        self.mixup_alpha = 0.2

    def __call__(self, x):
        if not self.enable_augmentation:
            return x
        return self._apply_mixup(x)

    def _spatial_jitter(self, x):
        """微小空间平移"""
        B, C, H, W = x.shape
        shift_h = torch.randint(-self.spatial_shift_max, self.spatial_shift_max + 1, (B,), device=x.device)
        shift_w = torch.randint(-self.spatial_shift_max, self.spatial_shift_max + 1, (B,), device=x.device)
        return torch.roll(x, shifts=(shift_h[0], shift_w[0]), dims=(2, 3))

    def _channel_noise(self, x):
        """通道级高斯噪声注入"""
        noise = torch.randn_like(x) * self.noise_std
        return x + noise

    def _apply_mixup(self, x):
        """Mixup 混合插值"""
        B = x.shape[0]
        if B <= 1:
            return x
        lam = torch.distributions.Beta(self.mixup_alpha, self.mixup_alpha).sample().to(x.device)
        perm = torch.randperm(B).to(x.device)
        return lam * x + (1 - lam) * x[perm]


class S2SBenchmarkModel(pl.LightningModule):
    def __init__(self, model_args, data_args):
        super(S2SBenchmarkModel, self).__init__()
        self.save_hyperparameters()
        self.model_args = dict(model_args)
        self.data_args = data_args
        self.levels = [10, 50, 100, 200, 300, 500, 700, 850, 925, 1000]
        self._apply_history_input_size()
        self.use_sam = self.model_args.get('use_sam', False)
        if self.use_sam:
            self.automatic_optimization = False
        self.model = self._build_model()
        self.loss_fn = criterion.MSE()
        self.val_loss_fn = criterion.RMSE(lat_adjusted=True)
        self.acc_metric = criterion.ACC(lat_adjusted=True)
        self.rmse_metric = criterion.RMSE(lat_adjusted=True)
        self.spectral_loss_fn = criterion.SpectralRes(is_train=True)
        self.pattern_corr_loss_fn = criterion.PatternCorrelationLoss(lat_adjusted=True)
        self._setup_normalization_stats()
        self._setup_training_weights()
        self._setup_auxiliary_indices()
        self.augmentation = WeatherDataAugmentation(enable_augmentation=self.model_args.get('enable_augmentation', True))

    def _base_output_channels(self):
        pressure_count = len(self.data_args.get('pred_pressure_vars', [])) * len(self.levels)
        single_count = len(self.data_args.get('pred_single_vars', []))
        return pressure_count + single_count

    def _apply_history_input_size(self):
        history_lite = self.data_args.get('history_lite', {})
        if not history_lite or not history_lite.get('enabled', False):
            return

        base_channels = (
            len(self.data_args.get('pred_pressure_vars', [])) * len(self.levels)
            + len(self.data_args.get('single_vars', []))
        )
        extra_channels = dataset.history_lite_extra_channels(
            history_lite,
            self.data_args.get('pred_pressure_vars', []),
            self.data_args.get('single_vars', []),
        )
        self.model_args['input_size'] = base_channels + extra_channels
        self.model_args['output_size'] = self._base_output_channels()

    def load_state_dict(self, state_dict, strict: bool = True):
        if strict:
            legacy_derived_buffers = {
                "upper_pattern_idx",
                "upper_pattern_target_weights",
                "pattern_corr_loss_fn.weights",
            }
            missing_legacy = legacy_derived_buffers.difference(state_dict.keys())
            if missing_legacy:
                strict = False
        return super().load_state_dict(state_dict, strict=strict)

    @staticmethod
    def _set_dropout_layers_train(module: torch.nn.Module, enabled: bool) -> None:
        for submodule in module.modules():
            if isinstance(submodule, (torch.nn.Dropout, torch.nn.Dropout1d, torch.nn.Dropout2d, torch.nn.Dropout3d)):
                submodule.train(enabled)

    def _build_model(self):
        architecture = self.model_args.get('architecture', 'CirT')
        common_kwargs = {
            'input_size': self.model_args['input_size'],
            'output_len': self.model_args.get('pred_len', 2),
            'embed_dim': self.model_args.get('embed_dim', 256),
            'depth': self.model_args.get('depth', 8),
            'decoder_depth': self.model_args.get('decoder_depth', 2),
            'num_heads': self.model_args.get('num_heads', 16),
            'mlp_ratio': self.model_args.get('mlp_ratio', 4.0),
            'drop_path': self.model_args.get('drop_path', 0.1),
            'drop_rate': self.model_args.get('drop_rate', 0.1),
        }
        coord_in_chans = self.model_args.get(
            'coord_in_chans',
            2 + len(self.data_args.get('static_feature_names', [])),
        )

        if architecture == 'CirTLite':
            common_kwargs['mixer_kernel_size'] = self.model_args.get('mixer_kernel_size', 5)
            return CirTLite.Model(**common_kwargs)
        if architecture == 'CirTOriginal':
            return CirTOriginal.Model(**common_kwargs)
        if architecture == 'CirTRefined':
            return CirTRefined.Model(**common_kwargs)
        if architecture == 'CirTLocalFFN':
            return CirTLocalFFN.Model(**common_kwargs)
        if architecture == 'CirTChannelGate':
            return CirTChannelGate.Model(**common_kwargs)
        if architecture == 'CirTGeoCLIP':
            common_kwargs['geoclip_fusion'] = self.model_args.get('geoclip_fusion', 'add')
            common_kwargs['geoclip_trainable'] = self.model_args.get('geoclip_trainable', False)
            return CirTGeoCLIP.Model(**common_kwargs)
        if architecture == 'CirTStaticAware':
            common_kwargs['coord_in_chans'] = self.model_args.get('coord_in_chans', 2)
            common_kwargs['static_in_chans'] = self.model_args.get('static_in_chans', len(self.data_args.get('static_feature_names', [])))
            common_kwargs['near_surface_channels'] = self.model_args.get('near_surface_channels', 3)
            return CirTStaticAware.Model(**common_kwargs)
        if architecture == 'CirTStaticGroupHeads':
            common_kwargs['output_size'] = self.model_args.get('output_size', self.model_args.get('input_size', 63))
            common_kwargs['coord_in_chans'] = self.model_args.get('coord_in_chans', 2)
            common_kwargs['static_in_chans'] = self.model_args.get('static_in_chans', len(self.data_args.get('static_feature_names', [])))
            common_kwargs['surface_channel_indices'] = self.model_args.get('surface_channel_indices', [60, 61, 62])
            common_kwargs['upper_channel_indices'] = self.model_args.get('upper_channel_indices', [5, 7, 25, 27])
            common_kwargs['wind_channel_indices'] = self.model_args.get('wind_channel_indices')
            common_kwargs['mass_channel_indices'] = self.model_args.get('mass_channel_indices', [5, 7])
            common_kwargs['static_to_backbone'] = self.model_args.get('static_to_backbone', True)
            common_kwargs['surface_head_use_static'] = self.model_args.get('surface_head_use_static', True)
            common_kwargs['upper_head_use_time'] = self.model_args.get('upper_head_use_time', True)
            common_kwargs['upper_head_static_slot'] = self.model_args.get('upper_head_static_slot', False)
            common_kwargs['upper_head_use_static'] = self.model_args.get('upper_head_use_static', False)
            common_kwargs['static_gate_init'] = self.model_args.get('static_gate_init', -1.0)
            common_kwargs['surface_gate_init'] = self.model_args.get('surface_gate_init', -1.0)
            common_kwargs['upper_gate_init'] = self.model_args.get('upper_gate_init', -1.0)
            common_kwargs['residual_head_mode'] = self.model_args.get('residual_head_mode', 'grouped')
            common_kwargs['shared_gate_init'] = self.model_args.get('shared_gate_init', -1.0)
            common_kwargs['mass_gate_init'] = self.model_args.get('mass_gate_init', -0.5)
            common_kwargs['use_se'] = self.model_args.get('use_se', False)
            common_kwargs['se_reduction'] = self.model_args.get('se_reduction', 8)
            common_kwargs['use_sfno_stem'] = self.model_args.get('use_sfno_stem', False)
            common_kwargs['sfno_modes_h'] = self.model_args.get('sfno_modes_h', 48)
            common_kwargs['sfno_modes_w'] = self.model_args.get('sfno_modes_w', 64)
            common_kwargs['use_vertical_mixer'] = self.model_args.get('use_vertical_mixer', False)
            common_kwargs['pressure_vars'] = self.model_args.get('pressure_vars', len(self.data_args.get('pred_pressure_vars', [])))
            common_kwargs['pressure_levels'] = self.model_args.get('pressure_levels', 10)
            common_kwargs['single_vars'] = self.model_args.get('single_vars_count', len(self.data_args.get('pred_single_vars', [])))
            common_kwargs['vertical_mixer_drop'] = self.model_args.get('vertical_mixer_drop', 0.0)
            common_kwargs['use_pressure_aware_mixer'] = self.model_args.get('use_pressure_aware_mixer', False)
            common_kwargs['pressure_mixer_tau'] = self.model_args.get('pressure_mixer_tau', 0.8)
            common_kwargs['pressure_mixer_gate_init'] = self.model_args.get('pressure_mixer_gate_init', -2.0)
            common_kwargs['pressure_mixer_residual_scale'] = self.model_args.get('pressure_mixer_residual_scale', 0.05)
            common_kwargs['pressure_mixer_drop'] = self.model_args.get('pressure_mixer_drop', 0.0)
            common_kwargs['pressure_level_values'] = self.model_args.get('pressure_level_values')
            common_kwargs['use_mass_head'] = self.model_args.get('use_mass_head', False)
            common_kwargs['mass_lowfreq_modes_h'] = self.model_args.get('mass_lowfreq_modes_h', 24)
            common_kwargs['mass_lowfreq_modes_w'] = self.model_args.get('mass_lowfreq_modes_w', 48)
            common_kwargs['use_horizon_upper_heads'] = self.model_args.get('use_horizon_upper_heads', False)
            common_kwargs['base_input_size'] = self.model_args.get('base_input_size')
            common_kwargs['use_history_adapter'] = self.model_args.get('use_history_adapter', False)
            common_kwargs['history_adapter_hidden'] = self.model_args.get('history_adapter_hidden', 64)
            common_kwargs['history_adapter_gate_init'] = self.model_args.get('history_adapter_gate_init', -2.5)
            common_kwargs['use_history_memory_branch'] = self.model_args.get('use_history_memory_branch', False)
            common_kwargs['history_memory_depth'] = self.model_args.get('history_memory_depth', 1)
            common_kwargs['history_memory_gate_init'] = self.model_args.get('history_memory_gate_init', -3.0)
            common_kwargs['use_history_cross_attention'] = self.model_args.get('use_history_cross_attention', False)
            common_kwargs['history_cross_heads'] = self.model_args.get('history_cross_heads', 4)
            common_kwargs['history_cross_gate_init'] = self.model_args.get('history_cross_gate_init', -2.0)
            common_kwargs['use_surface_residual_calibration'] = self.model_args.get('use_surface_residual_calibration', False)
            common_kwargs['surface_residual_hidden'] = self.model_args.get('surface_residual_hidden', 32)
            common_kwargs['surface_residual_gate_init'] = self.model_args.get('surface_residual_gate_init', -2.0)
            common_kwargs['surface_residual_use_coords'] = self.model_args.get('surface_residual_use_coords', True)
            common_kwargs['surface_residual_use_history'] = self.model_args.get('surface_residual_use_history', False)
            common_kwargs['use_wind_residual_calibration'] = self.model_args.get('use_wind_residual_calibration', False)
            common_kwargs['wind_residual_hidden'] = self.model_args.get('wind_residual_hidden', 32)
            common_kwargs['wind_residual_gate_init'] = self.model_args.get('wind_residual_gate_init', -2.0)
            common_kwargs['wind_residual_use_coords'] = self.model_args.get('wind_residual_use_coords', True)
            common_kwargs['wind_residual_use_history'] = self.model_args.get('wind_residual_use_history', True)
            common_kwargs['wind_residual_context_indices'] = self.model_args.get('wind_residual_context_indices')
            return CirTStaticGroupHeads.Model(**common_kwargs)
        if architecture == 'GeoSeasonDilatedNet':
            common_kwargs['coord_in_chans'] = self.model_args.get('coord_in_chans', 2)
            common_kwargs['static_in_chans'] = self.model_args.get('static_in_chans', len(self.data_args.get('static_feature_names', [])))
            return GeoSeasonDilatedNet.Model(**common_kwargs)
        if architecture == 'GeoSeasonHybridNet':
            common_kwargs['coord_in_chans'] = self.model_args.get('coord_in_chans', 2)
            common_kwargs['static_in_chans'] = self.model_args.get('static_in_chans', len(self.data_args.get('static_feature_names', [])))
            return GeoSeasonHybridNet.Model(**common_kwargs)
        if architecture == 'STELLAS2S':
            common_kwargs['coord_in_chans'] = self.model_args.get('coord_in_chans', 2)
            return STELLAS2S.Model(**common_kwargs)
        if architecture == 'CirTSFNO':
            common_kwargs['coord_in_chans'] = coord_in_chans
            common_kwargs['use_sfno_stem'] = True
            common_kwargs['sfno_modes_h'] = self.model_args.get('sfno_modes_h', 48)
            common_kwargs['sfno_modes_w'] = self.model_args.get('sfno_modes_w', 64)
            return CirT.Model(**common_kwargs)

        common_kwargs['coord_in_chans'] = coord_in_chans
        return CirT.Model(**common_kwargs)

    def _setup_normalization_stats(self):
        norm_p_path = Path(self.data_args['data_dir']) / 'climatology_1.5' / 'climatology_pressure_level_1.5_new.zarr'
        norm_s_path = Path(self.data_args['data_dir']) / 'climatology_1.5' / 'climatology_single_level_1.5_new.zarr'

        p_names = [f"{p}-{l}" for p in self.data_args['pred_pressure_vars'] for l in self.levels]
        s_names = self.data_args['pred_single_vars']

        ds_p = xr.open_dataset(norm_p_path, engine='zarr')
        ds_s = xr.open_dataset(norm_s_path, engine='zarr')

        mean_full = np.concatenate([ds_p['mean'].sel(param=p_names).values, ds_s['mean'].sel(param=s_names).values])
        sigma_full = np.concatenate([ds_p['sigma'].sel(param=p_names).values, ds_s['sigma'].sel(param=s_names).values])

        self.register_buffer("means", torch.from_numpy(mean_full).float().view(1, 1, 63, 1, 1))
        self.register_buffer("sigmas", torch.from_numpy(sigma_full).float().view(1, 1, 63, 1, 1))

    def _setup_training_weights(self):
        channel_weights = torch.ones(63, dtype=torch.float32)
        if self.model_args.get('use_pressure_weighted_loss', False):
            pressure_alpha = float(self.model_args.get('pressure_loss_alpha', 0.5))
            levels = torch.tensor(self.levels, dtype=torch.float32)
            boundaries = torch.empty(len(levels) + 1, dtype=torch.float32)
            boundaries[0] = max(1.0, levels[0] - (levels[1] - levels[0]) / 2)
            boundaries[-1] = levels[-1] + (levels[-1] - levels[-2]) / 2
            boundaries[1:-1] = 0.5 * (levels[:-1] + levels[1:])
            thickness = (boundaries[1:] - boundaries[:-1]).clamp_min(1.0)
            level_weights = thickness / thickness.mean()
            level_weights = (1.0 - pressure_alpha) + pressure_alpha * level_weights
            focus_levels = self.model_args.get('pressure_loss_focus_levels', {})
            if isinstance(focus_levels, list):
                focus_levels = {str(level): self.model_args.get('pressure_loss_focus_weight', 1.0) for level in focus_levels}
            for var_idx in range(len(self.data_args['pred_pressure_vars'])):
                for level_idx, level in enumerate(self.levels):
                    weight = level_weights[level_idx].item()
                    weight *= float(focus_levels.get(str(level), focus_levels.get(level, 1.0)))
                    channel_weights[var_idx * len(self.levels) + level_idx] *= weight
        task_weights = self.model_args.get('target_channel_weights', {})
        if task_weights:
            pressure_vars = self.data_args['pred_pressure_vars']
            single_vars = self.data_args['pred_single_vars']
            for key, weight in task_weights.items():
                if '-' in key:
                    raw_name, level_str = key.rsplit('-', 1)
                    if raw_name in pressure_vars and level_str.isdigit():
                        var_idx = pressure_vars.index(raw_name)
                        level_idx = self.levels.index(int(level_str))
                        channel_weights[var_idx * len(self.levels) + level_idx] = float(weight)
                elif key in single_vars:
                    offset = len(pressure_vars) * len(self.levels)
                    channel_weights[offset + single_vars.index(key)] = float(weight)
        self.register_buffer("channel_loss_weights", channel_weights.view(1, 1, 63, 1, 1))

    def _setup_auxiliary_indices(self):
        pressure_vars = self.data_args['pred_pressure_vars']
        single_vars = self.data_args['pred_single_vars']
        aux_cfg = self.model_args.get('aux_loss_groups', {})

        def to_indices(names):
            indices = []
            for name in names:
                if '-' in name:
                    raw_name, level_str = name.rsplit('-', 1)
                    if raw_name in pressure_vars and level_str.isdigit():
                        var_idx = pressure_vars.index(raw_name)
                        level_idx = self.levels.index(int(level_str))
                        indices.append(var_idx * len(self.levels) + level_idx)
                elif name in single_vars:
                    offset = len(pressure_vars) * len(self.levels)
                    indices.append(offset + single_vars.index(name))
            return indices

        def to_weighted_indices(weight_map):
            indices = []
            weights = []
            for name, weight in weight_map.items():
                resolved = to_indices([name])
                if resolved:
                    indices.append(resolved[0])
                    weights.append(float(weight))
            return indices, weights

        surface_idx = to_indices(aux_cfg.get('surface', []))
        upper_idx = to_indices(aux_cfg.get('upper_air', []))
        consistency_weight_map = self.model_args.get('upper_consistency_target_weights')
        if consistency_weight_map:
            consistency_idx, consistency_weights = to_weighted_indices(consistency_weight_map)
        else:
            consistency_idx = to_indices(self.model_args.get('upper_consistency_targets', []))
            consistency_weights = [1.0] * len(consistency_idx)
        spectral_weight_map = self.model_args.get('upper_spectral_target_weights', {})
        spectral_idx, spectral_weights = to_weighted_indices(spectral_weight_map)
        acc_weight_map = self.model_args.get('upper_pattern_target_weights', {})
        acc_idx, acc_weights = to_weighted_indices(acc_weight_map)
        self.register_buffer("surface_aux_idx", torch.tensor(surface_idx, dtype=torch.long))
        self.register_buffer("upper_aux_idx", torch.tensor(upper_idx, dtype=torch.long))
        self.register_buffer("upper_consistency_idx", torch.tensor(consistency_idx, dtype=torch.long))
        self.register_buffer("upper_consistency_target_weights", torch.tensor(consistency_weights, dtype=torch.float32))
        self.register_buffer("upper_spectral_idx", torch.tensor(spectral_idx, dtype=torch.long))
        self.register_buffer("upper_spectral_target_weights", torch.tensor(spectral_weights, dtype=torch.float32))
        self.register_buffer("upper_pattern_idx", torch.tensor(acc_idx, dtype=torch.long))
        self.register_buffer("upper_pattern_target_weights", torch.tensor(acc_weights, dtype=torch.float32))

    @staticmethod
    def _spatial_gradients(field: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Central-difference gradients for [B, T, H, W] weather fields."""
        grad_y = torch.zeros_like(field)
        grad_x = torch.zeros_like(field)
        grad_y[..., 1:-1, :] = 0.5 * (field[..., 2:, :] - field[..., :-2, :])
        grad_x[..., :, 1:-1] = 0.5 * (field[..., :, 2:] - field[..., :, :-2])
        grad_y[..., 0, :] = field[..., 1, :] - field[..., 0, :]
        grad_y[..., -1, :] = field[..., -1, :] - field[..., -2, :]
        grad_x[..., :, 0] = field[..., :, 1] - field[..., :, 0]
        grad_x[..., :, -1] = field[..., :, -1] - field[..., :, -2]
        return grad_y, grad_x

    @staticmethod
    def _safe_cosine(u1: torch.Tensor, v1: torch.Tensor, u2: torch.Tensor, v2: torch.Tensor) -> torch.Tensor:
        dot = u1 * u2 + v1 * v2
        norm1 = torch.sqrt(u1 ** 2 + v1 ** 2 + 1e-6)
        norm2 = torch.sqrt(u2 ** 2 + v2 ** 2 + 1e-6)
        return dot / (norm1 * norm2).clamp_min(1e-6)

    def _compute_loss(self, preds, y, aux_outputs=None):
        if torch.allclose(self.channel_loss_weights, torch.ones_like(self.channel_loss_weights)):
            loss = self.loss_fn(preds, y)
        else:
            weighted_error = (preds - y) ** 2 * self.channel_loss_weights
            loss = torch.nanmean(weighted_error)

        surface_weight = self.model_args.get('surface_aux_weight', 0.0)
        upper_weight = self.model_args.get('upper_aux_weight', 0.0)

        if surface_weight > 0 and self.surface_aux_idx.numel() > 0:
            loss = loss + surface_weight * torch.nanmean(
                (preds[:, :, self.surface_aux_idx] - y[:, :, self.surface_aux_idx]) ** 2
            )
        if upper_weight > 0 and self.upper_aux_idx.numel() > 0:
            loss = loss + upper_weight * torch.nanmean(
                (preds[:, :, self.upper_aux_idx] - y[:, :, self.upper_aux_idx]) ** 2
            )
        consistency_weight = self.model_args.get('upper_consistency_weight', 0.0)
        if (
            consistency_weight > 0
            and aux_outputs is not None
            and 'base_preds' in aux_outputs
            and self.upper_consistency_idx.numel() > 0
        ):
            base_preds = aux_outputs['base_preds']
            consistency_delta = preds[:, :, self.upper_consistency_idx] - base_preds[:, :, self.upper_consistency_idx]
            consistency_weights = self.upper_consistency_target_weights.view(1, 1, -1, 1, 1)
            loss = loss + consistency_weight * torch.nanmean((consistency_delta ** 2) * consistency_weights)
        spectral_weight = self.model_args.get('upper_spectral_weight', 0.0)
        if spectral_weight > 0 and self.upper_spectral_idx.numel() > 0:
            spectral_loss = 0.0
            weight_sum = 0.0
            for idx, weight in zip(self.upper_spectral_idx.tolist(), self.upper_spectral_target_weights.tolist()):
                pred_slice = preds[:, :, idx].float()
                target_slice = y[:, :, idx].float()
                spectral_loss = spectral_loss + float(weight) * self.spectral_loss_fn(pred_slice, target_slice)
                weight_sum += float(weight)
            if weight_sum > 0:
                loss = loss + spectral_weight * (spectral_loss / weight_sum)
        pattern_weight = self.model_args.get('upper_pattern_weight', 0.0)
        if pattern_weight > 0 and self.upper_pattern_idx.numel() > 0:
            pattern_loss = 0.0
            weight_sum = 0.0
            for idx, weight in zip(self.upper_pattern_idx.tolist(), self.upper_pattern_target_weights.tolist()):
                pattern_loss = pattern_loss + float(weight) * self.pattern_corr_loss_fn(
                    preds[:, :, idx],
                    y[:, :, idx],
                )
                weight_sum += float(weight)
            if weight_sum > 0:
                loss = loss + pattern_weight * (pattern_loss / weight_sum)
        thickness_weight = self.model_args.get('thickness_consistency_weight', 0.0)
        if thickness_weight > 0:
            z500_idx = self.model_args.get('thickness_z500_idx', 5)
            z850_idx = self.model_args.get('thickness_z850_idx', 7)
            pred_z500 = preds[:, :, z500_idx] * self.sigmas[:, :, z500_idx] + self.means[:, :, z500_idx]
            pred_z850 = preds[:, :, z850_idx] * self.sigmas[:, :, z850_idx] + self.means[:, :, z850_idx]
            true_z500 = y[:, :, z500_idx] * self.sigmas[:, :, z500_idx] + self.means[:, :, z500_idx]
            true_z850 = y[:, :, z850_idx] * self.sigmas[:, :, z850_idx] + self.means[:, :, z850_idx]
            thickness_scale = torch.sqrt(self.sigmas[:, :, z500_idx] ** 2 + self.sigmas[:, :, z850_idx] ** 2).clamp_min(1e-6)
            pred_thickness = (pred_z500 - pred_z850) / thickness_scale
            true_thickness = (true_z500 - true_z850) / thickness_scale
            loss = loss + thickness_weight * torch.nanmean((pred_thickness - true_thickness) ** 2)

        wind_vector_weight = self.model_args.get('wind_vector_consistency_weight', 0.0)
        wind_gradient_weight = self.model_args.get('wind_gradient_consistency_weight', 0.0)
        wind_geostrophic_weight = self.model_args.get('wind_geostrophic_consistency_weight', 0.0)
        if wind_vector_weight > 0 or wind_gradient_weight > 0 or wind_geostrophic_weight > 0:
            wind_indices = self.model_args.get('wind_vector_indices', [60, 61])
            if len(wind_indices) >= 2:
                u_idx, v_idx = int(wind_indices[0]), int(wind_indices[1])
                pred_u = preds[:, :, u_idx] * self.sigmas[:, :, u_idx] + self.means[:, :, u_idx]
                pred_v = preds[:, :, v_idx] * self.sigmas[:, :, v_idx] + self.means[:, :, v_idx]
                true_u = y[:, :, u_idx] * self.sigmas[:, :, u_idx] + self.means[:, :, u_idx]
                true_v = y[:, :, v_idx] * self.sigmas[:, :, v_idx] + self.means[:, :, v_idx]

                if wind_vector_weight > 0:
                    speed_scale = torch.sqrt(
                        self.sigmas[:, :, u_idx] ** 2 + self.sigmas[:, :, v_idx] ** 2
                    ).clamp_min(1e-6)
                    pred_speed = torch.sqrt(pred_u ** 2 + pred_v ** 2 + 1e-6)
                    true_speed = torch.sqrt(true_u ** 2 + true_v ** 2 + 1e-6)
                    speed_loss = torch.nanmean(((pred_speed - true_speed) / speed_scale) ** 2)
                    direction_loss = torch.nanmean(1.0 - self._safe_cosine(pred_u, pred_v, true_u, true_v))
                    direction_weight = self.model_args.get('wind_direction_weight', 0.25)
                    loss = loss + wind_vector_weight * (speed_loss + direction_weight * direction_loss)

                if wind_gradient_weight > 0:
                    pred_uy, pred_ux = self._spatial_gradients(preds[:, :, u_idx])
                    pred_vy, pred_vx = self._spatial_gradients(preds[:, :, v_idx])
                    true_uy, true_ux = self._spatial_gradients(y[:, :, u_idx])
                    true_vy, true_vx = self._spatial_gradients(y[:, :, v_idx])
                    grad_loss = (
                        torch.nanmean((pred_uy - true_uy) ** 2)
                        + torch.nanmean((pred_ux - true_ux) ** 2)
                        + torch.nanmean((pred_vy - true_vy) ** 2)
                        + torch.nanmean((pred_vx - true_vx) ** 2)
                    ) / 4.0
                    loss = loss + wind_gradient_weight * grad_loss

                if wind_geostrophic_weight > 0:
                    z_idx = int(self.model_args.get('wind_geostrophic_z_idx', 7))
                    pred_z = preds[:, :, z_idx] * self.sigmas[:, :, z_idx] + self.means[:, :, z_idx]
                    true_z = y[:, :, z_idx] * self.sigmas[:, :, z_idx] + self.means[:, :, z_idx]
                    pred_zy, pred_zx = self._spatial_gradients(pred_z)
                    true_zy, true_zx = self._spatial_gradients(true_z)
                    # A simple geostrophic proxy: flow tends to align with a rotated geopotential gradient.
                    pred_geo_u, pred_geo_v = -pred_zy, pred_zx
                    true_geo_u, true_geo_v = -true_zy, true_zx
                    pred_alignment = self._safe_cosine(pred_u, pred_v, pred_geo_u, pred_geo_v)
                    true_alignment = self._safe_cosine(true_u, true_v, true_geo_u, true_geo_v)
                    loss = loss + wind_geostrophic_weight * torch.nanmean((pred_alignment - true_alignment) ** 2)
        return loss

    # --- 淇敼 1: Forward 鎺ユ敹 coords ---
    def forward(self, x, coords, timestamp=None, return_aux=False):
        if return_aux and self.model_args.get('architecture', 'CirT') == 'CirTStaticGroupHeads':
            return self.model(x, coords, timestamp, return_aux=True)
        outputs = self.model(x, coords, timestamp)
        if return_aux:
            return outputs, None
        return outputs

    def training_step(self, batch, batch_idx):
        if self.use_sam:
            optimizer = self.optimizers()
            loss = self._training_loss_from_batch(batch)
            self.manual_backward(loss)
            optimizer.first_step(zero_grad=True)

            second_loss = self._training_loss_from_batch(batch)
            self.manual_backward(second_loss)
            optimizer.second_step(zero_grad=True)

            self.log("train_loss", loss.detach(), on_step=False, on_epoch=True, prog_bar=True)
            return loss.detach()

        return self._automatic_training_step(batch)

    def _automatic_training_step(self, batch):
        timestamp, x, y, coords = batch
        # 应用数据增强
        if self.training:
            x = self.augmentation(x)
        preds, aux_outputs = self(x, coords, timestamp, return_aux=True)
        preds = preds[:, :, :, :y.shape[3], :y.shape[4]]
        if aux_outputs is not None and 'base_preds' in aux_outputs:
            aux_outputs['base_preds'] = aux_outputs['base_preds'][:, :, :, :y.shape[3], :y.shape[4]]
        if preds.shape[1] != y.shape[1]:
            y = y[:, :preds.shape[1]]
            if aux_outputs is not None and 'base_preds' in aux_outputs:
                aux_outputs['base_preds'] = aux_outputs['base_preds'][:, :preds.shape[1]]

        loss = self._compute_loss(preds, y, aux_outputs=aux_outputs)
        self.log("train_loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        if (
            aux_outputs is not None
            and 'base_preds' in aux_outputs
            and self.upper_consistency_idx.numel() > 0
        ):
            consistency_delta = preds[:, :, self.upper_consistency_idx] - aux_outputs['base_preds'][:, :, self.upper_consistency_idx]
            consistency_weights = self.upper_consistency_target_weights.view(1, 1, -1, 1, 1)
            self.log(
                "train_upper_consistency",
                torch.nanmean((consistency_delta ** 2) * consistency_weights),
                on_step=False,
                on_epoch=True,
                prog_bar=False,
            )
        if self.model_args.get('upper_spectral_weight', 0.0) > 0 and self.upper_spectral_idx.numel() > 0:
            spectral_val = 0.0
            weight_sum = 0.0
            for idx, weight in zip(self.upper_spectral_idx.tolist(), self.upper_spectral_target_weights.tolist()):
                spectral_val = spectral_val + float(weight) * self.spectral_loss_fn(preds[:, :, idx].float(), y[:, :, idx].float())
                weight_sum += float(weight)
            if weight_sum > 0:
                self.log(
                    "train_upper_spectral",
                    spectral_val / weight_sum,
                    on_step=False,
                    on_epoch=True,
                    prog_bar=False,
                )
        if self.model_args.get('upper_pattern_weight', 0.0) > 0 and self.upper_pattern_idx.numel() > 0:
            pattern_val = 0.0
            weight_sum = 0.0
            for idx, weight in zip(self.upper_pattern_idx.tolist(), self.upper_pattern_target_weights.tolist()):
                pattern_val = pattern_val + float(weight) * self.pattern_corr_loss_fn(
                    preds[:, :, idx],
                    y[:, :, idx],
                )
                weight_sum += float(weight)
            if weight_sum > 0:
                self.log(
                    "train_upper_pattern",
                    pattern_val / weight_sum,
                    on_step=False,
                    on_epoch=True,
                    prog_bar=False,
                )
        return loss

    def _training_loss_from_batch(self, batch):
        timestamp, x, y, coords = batch
        # 应用数据增强
        if self.training:
            x = self.augmentation(x)
        preds, aux_outputs = self(x, coords, timestamp, return_aux=True)
        preds = preds[:, :, :, :y.shape[3], :y.shape[4]]
        if aux_outputs is not None and 'base_preds' in aux_outputs:
            aux_outputs['base_preds'] = aux_outputs['base_preds'][:, :, :, :y.shape[3], :y.shape[4]]
        if preds.shape[1] != y.shape[1]:
            y = y[:, :preds.shape[1]]
            if aux_outputs is not None and 'base_preds' in aux_outputs:
                aux_outputs['base_preds'] = aux_outputs['base_preds'][:, :preds.shape[1]]
        return self._compute_loss(preds, y, aux_outputs=aux_outputs)

    def validation_step(self, batch, batch_idx):
        timestamp, x, y, coords = batch
        preds = self(x, coords, timestamp)
        preds = preds[:, :, :, :y.shape[3], :y.shape[4]]
        if preds.shape[1] != y.shape[1]:
            y = y[:, :preds.shape[1]]

        loss = self.val_loss_fn(preds, y)
        self.log("val_loss", loss, on_epoch=True, prog_bar=True)
        return loss

    def test_step(self, batch, batch_idx):
        timestamp, x, y, coords = batch
        n_members = int(self.model_args.get('mc_dropout_ensemble_members', 1))
        use_mc_ensemble = bool(self.model_args.get('use_mc_dropout_ensemble', False)) and n_members > 1

        if use_mc_ensemble:
            preds_samples = []
            self.eval()
            self._set_dropout_layers_train(self.model, True)
            for _ in range(n_members):
                with torch.no_grad():
                    p = self(x, coords, timestamp)
                p = p[:, :, :, :y.shape[3], :y.shape[4]]
                if p.shape[1] != y.shape[1]:
                    p = p[:, :y.shape[1]]
                preds_samples.append(p)
            self._set_dropout_layers_train(self.model, False)
            preds_stack = torch.stack(preds_samples, dim=0)
            preds = preds_stack.mean(dim=0)
            spread = preds_stack.std(dim=0)
            self.log('test_ensemble_std_mean', spread.nanmean(), on_epoch=True)
            self.log('test_ensemble_std_p90', torch.nanquantile(spread.flatten(), 0.9), on_epoch=True)
        else:
            preds = self(x, coords, timestamp)
            preds = preds[:, :, :, :y.shape[3], :y.shape[4]]
        if preds.shape[1] != y.shape[1]:
            y = y[:, :preds.shape[1]]

        preds_phys = preds * self.sigmas + self.means
        y_phys = y * self.sigmas + self.means

        def get_c_idx(var_name, level=None):
            if var_name in self.data_args['pred_single_vars']:
                offset = len(self.data_args['pred_pressure_vars']) * len(self.levels)
                return offset + self.data_args['pred_single_vars'].index(var_name)
            v_idx = self.data_args['pred_pressure_vars'].index(var_name)
            l_idx = self.levels.index(level)
            return v_idx * len(self.levels) + l_idx

        target_vars = {
            'z500': ('geopotential', 500, 'pressure'),
            'z850': ('geopotential', 850, 'pressure'),
            't500': ('temperature', 500, 'pressure'),
            't850': ('temperature', 850, 'pressure'),
            't2m': ('2m_temperature', None, 'single'),
            'u10': ('10m_u_component_of_wind', None, 'single'),
            'v10': ('10m_v_component_of_wind', None, 'single'),
        }

        if self.data_args.get('lead_time', 1) == 15:
            week_labels = ['W34', 'W56']
        elif self.data_args.get('lead_time', 1) == 1:
            week_labels = ['W12', 'W34', 'W56']
        else:
            week_labels = [f'Step_{i + 1}' for i in range(y.shape[1])]

        for w_idx, w_name in enumerate(week_labels[:y.shape[1]]):
            for show_name, (raw_name, level, src) in target_vars.items():
                c_idx = get_c_idx(raw_name, level)
                p_slice = preds_phys[:, w_idx, c_idx]
                y_slice = y_phys[:, w_idx, c_idx]
                rmse_val = self.rmse_metric(p_slice, y_slice)
                self.log(f'test_{w_name}_RMSE_{show_name}', rmse_val, on_epoch=True)
                param_key = raw_name if src == 'single' else f'{raw_name}-{level}'
                acc_val = self.acc_metric(p_slice, y_slice, param=param_key, source=src)
                self.log(f'test_{w_name}_ACC_{show_name}', acc_val, on_epoch=True)

        return self.val_loss_fn(preds, y)

    def configure_optimizers(self):
        weight_decay = self.model_args.get('weight_decay', 1e-4)
        if self.model_args.get('use_sam', False):
            optimizer = SAM(
                self.model.parameters(),
                torch.optim.AdamW,
                lr=self.model_args['learning_rate'],
                weight_decay=weight_decay,
                rho=self.model_args.get('sam_rho', 0.05),
                adaptive=self.model_args.get('sam_adaptive', False),
            )
        else:
            optimizer = torch.optim.AdamW(
                self.model.parameters(), 
                lr=self.model_args['learning_rate'],
                weight_decay=weight_decay
            )
        return {
            'optimizer': optimizer,
            'lr_scheduler': {
                'scheduler': CosineAnnealingLR(optimizer, T_max=self.model_args['t_max'],
                                               eta_min=self.model_args['learning_rate'] / 10),
                'interval': 'epoch',
            }
        }

    def on_train_epoch_end(self):
        if self.use_sam:
            scheduler = self.lr_schedulers()
            if scheduler is not None:
                scheduler.step()

    def setup(self, stage=None):
        dataset_kwargs = {
            'data_dir': self.data_args['data_dir'],
            'n_step': self.data_args['n_step'],
            'lead_time': self.data_args['lead_time'],
            'single_vars': self.data_args['single_vars'],
            'pred_single_vars': self.data_args['pred_single_vars'],
            'pred_pressure_vars': self.data_args['pred_pressure_vars'],
            'static_feature_names': self.data_args.get('static_feature_names', []),
            'static_feature_path': self.data_args.get('static_feature_path'),
            'max_open_cache_shards': self.data_args.get('max_open_cache_shards', 2),
            'history_lite': self.data_args.get('history_lite', {}),
        }

        if stage == 'fit' or stage is None:
            self.train_dataset = dataset.S2SDataset(years=self.data_args['train_years'], **dataset_kwargs)
            self.val_dataset = dataset.S2SDataset(years=self.data_args['val_years'], **dataset_kwargs)

        if stage == 'test' or stage is None:
            self.test_dataset = dataset.S2SDataset(years=self.data_args['test_years'], **dataset_kwargs)

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            num_workers=self.model_args['num_workers'],
            batch_size=self.data_args['batch_size'],
            shuffle=True,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=self.model_args['num_workers'] > 0,
            prefetch_factor=2 if self.model_args['num_workers'] > 0 else None,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            num_workers=self.model_args['num_workers'],
            batch_size=self.data_args['batch_size'],
            pin_memory=torch.cuda.is_available(),
            persistent_workers=self.model_args['num_workers'] > 0,
            prefetch_factor=2 if self.model_args['num_workers'] > 0 else None,
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_dataset,
            num_workers=self.model_args['num_workers'],
            batch_size=self.data_args['batch_size'],
            pin_memory=torch.cuda.is_available(),
            persistent_workers=self.model_args['num_workers'] > 0,
            prefetch_factor=2 if self.model_args['num_workers'] > 0 else None,
        )
