import torch
import torch.nn as nn
from timm.models.vision_transformer import trunc_normal_
from torch.jit import Final
from typing import Optional
from timm.layers import DropPath, use_fused_attn, Mlp

from CIRT.models.sfno_stem import LowRankSFNOStem


class PatchEmbed(nn.Module):
    def __init__(
        self,
        img_size=(121, 240),
        in_chans=63,
        embed_dim=768,
        norm_layer=None,
        flatten=True,
        bias=True,
    ):
        super().__init__()
        self.img_size = img_size
        self.num_patches = img_size[0]
        self.flatten = flatten
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=(1, img_size[1]), stride=1, bias=bias)
        self.norm = norm_layer(embed_dim) if norm_layer else nn.Identity()

    def forward(self, x):
        x = self.proj(x)
        if self.flatten:
            x = x.flatten(2).transpose(1, 2)
        return self.norm(x)


class Attention(nn.Module):
    fused_attn: Final[bool]

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = False,
        qk_norm: bool = False,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        norm_layer: nn.Module = nn.LayerNorm,
    ) -> None:
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = dim // self.num_heads
        self.scale = self.head_dim ** -0.5
        self.fused_attn = use_fused_attn()
        self.dim = dim

        freq_dim = (dim // 2 + 1) * 2
        self.q = nn.Linear(freq_dim, dim, bias=qkv_bias)
        self.k = nn.Linear(freq_dim, dim, bias=qkv_bias)
        self.v = nn.Linear(freq_dim, dim, bias=qkv_bias)
        self.q_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, tokens, channels = x.shape
        x = torch.fft.rfft(x, norm="forward")
        x = torch.view_as_real(x)
        x = torch.cat((x[:, :, :, 0], -x[:, :, :, 1]), dim=-1)

        q = self.q(x).reshape(bsz, self.num_heads, tokens, self.head_dim)
        k = self.k(x).reshape(bsz, self.num_heads, tokens, self.head_dim)
        v = self.v(x).reshape(bsz, self.num_heads, tokens, self.head_dim)
        q = q * self.scale
        attn = q @ k.transpose(-2, -1)
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        x = attn @ v
        x = x.transpose(1, 2).reshape(bsz, tokens, channels)
        x = self.proj_drop(self.proj(x))

        real, imag = torch.split(x, x.shape[-1] // 2, dim=-1)
        x = torch.stack([real, -imag], dim=-1)
        x = torch.view_as_complex(x.contiguous())
        return torch.fft.irfft(x, n=self.dim, norm="forward")


class LayerScale(nn.Module):
    def __init__(self, dim: int, init_values: float = 1e-5):
        super().__init__()
        self.gamma = nn.Parameter(init_values * torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gamma


class Block(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = False,
        qk_norm: bool = False,
        proj_drop: float = 0.0,
        attn_drop: float = 0.0,
        init_values: Optional[float] = None,
        drop_path: float = 0.0,
        act_layer: nn.Module = nn.GELU,
        norm_layer: nn.Module = nn.LayerNorm,
        mlp_layer: nn.Module = Mlp,
    ) -> None:
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(
            dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            qk_norm=qk_norm,
            attn_drop=attn_drop,
            proj_drop=proj_drop,
            norm_layer=norm_layer,
        )
        self.ls1 = LayerScale(dim, init_values=init_values) if init_values else nn.Identity()
        self.drop_path1 = DropPath(drop_path) if drop_path > 0 else nn.Identity()

        self.norm2 = norm_layer(dim)
        self.mlp = mlp_layer(in_features=dim, hidden_features=int(dim * mlp_ratio), act_layer=act_layer, drop=proj_drop)
        self.ls2 = LayerScale(dim, init_values=init_values) if init_values else nn.Identity()
        self.drop_path2 = DropPath(drop_path) if drop_path > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.drop_path1(self.ls1(self.attn(self.norm1(x))))
        x = x + self.drop_path2(self.ls2(self.mlp(self.norm2(x))))
        return x


class TokenSE(nn.Module):
    def __init__(self, dim: int, reduction: int = 8):
        super().__init__()
        hidden = max(dim // reduction, 8)
        self.net = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = self.net(x.mean(dim=1))
        return x * gate.unsqueeze(1)


class MemoryCrossAttention(nn.Module):
    """Let current upper-air tokens query sparse historical memory tokens."""
    def __init__(self, dim: int, num_heads: int = 4, drop: float = 0.0):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError("dim must be divisible by num_heads")
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.proj = nn.Linear(dim, dim)
        self.attn_drop = nn.Dropout(drop)
        self.proj_drop = nn.Dropout(drop)

    def forward(self, query_tokens: torch.Tensor, memory_tokens: torch.Tensor) -> torch.Tensor:
        bsz, query_len, dim = query_tokens.shape
        memory_len = memory_tokens.shape[1]
        q = self.q(query_tokens).reshape(bsz, query_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k(memory_tokens).reshape(bsz, memory_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v(memory_tokens).reshape(bsz, memory_len, self.num_heads, self.head_dim).transpose(1, 2)
        attn = (q * self.scale) @ k.transpose(-2, -1)
        attn = self.attn_drop(attn.softmax(dim=-1))
        out = (attn @ v).transpose(1, 2).reshape(bsz, query_len, dim)
        return self.proj_drop(self.proj(out))


class VerticalColumnMixer(nn.Module):
    def __init__(self, pressure_vars=6, levels=10, single_vars=3, drop=0.0):
        super().__init__()
        self.pressure_vars = pressure_vars
        self.levels = levels
        self.single_vars = single_vars
        self.expected_pressure_channels = pressure_vars * levels
        self.level_mixer = nn.Sequential(
            nn.Conv3d(pressure_vars, pressure_vars, kernel_size=(3, 1, 1), padding=(1, 0, 0), groups=pressure_vars, bias=False),
            nn.GELU(),
            nn.Conv3d(pressure_vars, pressure_vars, kernel_size=1, bias=False),
        )
        self.dropout = nn.Dropout3d(drop) if drop > 0 else nn.Identity()
        nn.init.zeros_(self.level_mixer[-1].weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pressure = x[:, :self.expected_pressure_channels]
        singles = x[:, self.expected_pressure_channels:self.expected_pressure_channels + self.single_vars]
        if pressure.shape[1] != self.expected_pressure_channels:
            return x
        bsz, _, height, width = pressure.shape
        pressure_3d = pressure.reshape(bsz, self.pressure_vars, self.levels, height, width)
        mixed = pressure_3d + self.dropout(self.level_mixer(pressure_3d))
        mixed = mixed.reshape(bsz, self.expected_pressure_channels, height, width)
        if singles.numel() == 0:
            return mixed
        return torch.cat([mixed, singles, x[:, self.expected_pressure_channels + self.single_vars:]], dim=1)


class PressureAwareColumnMixer(nn.Module):
    def __init__(
        self,
        pressure_vars=6,
        levels=10,
        single_vars=3,
        pressure_level_values=None,
        tau=0.8,
        gate_init=-2.0,
        residual_scale=0.05,
        drop=0.0,
    ):
        super().__init__()
        self.pressure_vars = pressure_vars
        self.levels = levels
        self.single_vars = single_vars
        self.expected_pressure_channels = pressure_vars * levels
        self.residual_scale = residual_scale
        if pressure_level_values is None:
            pressure_level_values = [10, 50, 100, 200, 300, 500, 700, 850, 925, 1000]
        if len(pressure_level_values) != levels:
            raise ValueError("pressure_level_values length must match pressure levels")
        log_pressure = torch.log(torch.tensor(pressure_level_values, dtype=torch.float32))
        distance = torch.abs(log_pressure[:, None] - log_pressure[None, :])
        kernel = torch.exp(-distance / max(float(tau), 1e-6))
        kernel = kernel / kernel.sum(dim=-1, keepdim=True)
        self.register_buffer("pressure_kernel", kernel)
        self.pressure_residual = nn.Parameter(torch.zeros(levels, levels))
        self.gate = nn.Parameter(torch.tensor(gate_init))
        self.var_mix = nn.Conv3d(pressure_vars, pressure_vars, kernel_size=1, bias=False)
        self.dropout = nn.Dropout3d(drop) if drop > 0 else nn.Identity()
        nn.init.normal_(self.var_mix.weight, mean=0.0, std=1e-3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pressure = x[:, :self.expected_pressure_channels]
        singles = x[:, self.expected_pressure_channels:self.expected_pressure_channels + self.single_vars]
        if pressure.shape[1] != self.expected_pressure_channels:
            return x
        bsz, _, height, width = pressure.shape
        pressure_3d = pressure.reshape(bsz, self.pressure_vars, self.levels, height, width)
        residual = self.residual_scale * torch.tanh(self.pressure_residual)
        kernel = (self.pressure_kernel + residual).clamp_min(1e-6)
        kernel = kernel / kernel.sum(dim=-1, keepdim=True)
        vertical_context = torch.einsum("ij,bvjhw->bvihw", kernel, pressure_3d)
        vertical_delta = vertical_context - pressure_3d
        mixed_delta = self.dropout(self.var_mix(vertical_delta))
        mixed = pressure_3d + torch.sigmoid(self.gate) * mixed_delta
        mixed = mixed.reshape(bsz, self.expected_pressure_channels, height, width)
        if singles.numel() == 0:
            return mixed
        return torch.cat([mixed, singles, x[:, self.expected_pressure_channels + self.single_vars:]], dim=1)


class Model(nn.Module):
    def __init__(
        self,
        img_size=(121, 240),
        input_size=63,
        output_size=None,
        base_input_size=None,
        coord_in_chans=2,
        static_in_chans=2,
        embed_dim=256,
        depth=8,
        decoder_depth=2,
        num_heads=16,
        mlp_ratio=4.0,
        drop_path=0.1,
        drop_rate=0.1,
        output_len=2,
        surface_channel_indices=None,
        upper_channel_indices=None,
        wind_channel_indices=None,
        mass_channel_indices=None,
        static_to_backbone=True,
        surface_head_use_static=True,
        upper_head_use_time=True,
        static_gate_init=-1.0,
        surface_gate_init=-1.0,
        upper_gate_init=-1.0,
        residual_head_mode="grouped",
        shared_gate_init=-1.0,
        mass_gate_init=-0.5,
        use_se=False,
        se_reduction=8,
        use_sfno_stem=False,
        sfno_modes_h=48,
        sfno_modes_w=64,
        use_vertical_mixer=False,
        pressure_vars=6,
        pressure_levels=10,
        single_vars=3,
        vertical_mixer_drop=0.0,
        use_pressure_aware_mixer=False,
        pressure_mixer_tau=0.8,
        pressure_mixer_gate_init=-2.0,
        pressure_mixer_residual_scale=0.05,
        pressure_mixer_drop=0.0,
        pressure_level_values=None,
        use_mass_head=False,
        mass_lowfreq_modes_h=24,
        mass_lowfreq_modes_w=48,
        use_horizon_upper_heads=False,
        use_history_adapter=False,
        history_adapter_hidden=64,
        history_adapter_gate_init=-2.5,
        use_history_memory_branch=False,
        history_memory_depth=1,
        history_memory_gate_init=-3.0,
        use_history_cross_attention=False,
        history_cross_heads=4,
        history_cross_gate_init=-2.0,
        use_surface_residual_calibration=False,
        surface_residual_hidden=32,
        surface_residual_gate_init=-2.0,
        surface_residual_use_coords=True,
        surface_residual_use_history=False,
        use_wind_residual_calibration=False,
        wind_residual_hidden=32,
        wind_residual_gate_init=-2.0,
        wind_residual_use_coords=True,
        wind_residual_use_history=True,
        wind_residual_context_indices=None,
        upper_head_static_slot=False,
        upper_head_use_static=False,
    ):
        super().__init__()
        self.img_size = img_size
        self.patch_size = img_size[1]
        self.raw_input_size = input_size
        self.output_size = output_size or input_size
        self.input_size = base_input_size or self.output_size
        self.output_len = output_len
        self.coord_in_chans = coord_in_chans
        self.static_in_chans = static_in_chans
        self.surface_channel_indices = surface_channel_indices or [60, 61, 62]
        self.upper_channel_indices = upper_channel_indices or [5, 7, 25, 27]
        if residual_head_mode not in {"grouped", "shared", "none"}:
            raise ValueError(
                "residual_head_mode must be one of: grouped, shared, none"
            )
        self.residual_head_mode = residual_head_mode
        self.shared_channel_indices = (
            list(self.surface_channel_indices) + list(self.upper_channel_indices)
        )
        self.wind_channel_indices = wind_channel_indices or self.surface_channel_indices[:2]
        self.mass_channel_indices = mass_channel_indices or [5, 7]
        self.static_to_backbone = static_to_backbone
        self.surface_head_use_static = surface_head_use_static
        self.upper_head_use_time = upper_head_use_time
        self.upper_head_static_slot = bool(upper_head_static_slot)
        self.upper_head_use_static = bool(upper_head_use_static)
        if self.upper_head_use_static and not self.upper_head_static_slot:
            raise ValueError("upper_head_use_static requires upper_head_static_slot")
        if self.upper_head_static_slot and (
            residual_head_mode != "grouped" or use_horizon_upper_heads or use_mass_head
        ):
            raise ValueError("The paired static-slot control requires grouped, non-horizon, non-mass heads")
        self.use_surface_residual_calibration = use_surface_residual_calibration
        self.surface_residual_use_coords = surface_residual_use_coords
        self.surface_residual_use_history = surface_residual_use_history
        self.use_wind_residual_calibration = use_wind_residual_calibration
        self.wind_residual_use_coords = wind_residual_use_coords
        self.wind_residual_use_history = wind_residual_use_history
        self.wind_residual_context_indices = wind_residual_context_indices or []
        self.use_mass_head = use_mass_head
        self.mass_lowfreq_modes_h = mass_lowfreq_modes_h
        self.mass_lowfreq_modes_w = mass_lowfreq_modes_w
        self.use_horizon_upper_heads = use_horizon_upper_heads
        self.history_channels = max(0, self.raw_input_size - self.input_size)
        self.use_history_memory_branch = use_history_memory_branch and self.history_channels > 0
        self.use_history_adapter = (
            use_history_adapter
            and self.raw_input_size > self.input_size
            and not self.use_history_memory_branch
        )
        if self.use_history_adapter:
            hidden = max(int(history_adapter_hidden), self.history_channels // 2, 16)
            self.history_adapter = nn.Sequential(
                nn.Conv2d(self.history_channels, hidden, kernel_size=1),
                nn.GELU(),
                nn.Conv2d(hidden, self.input_size, kernel_size=1),
            )
            self.history_adapter_gate = nn.Parameter(torch.tensor(history_adapter_gate_init))
            nn.init.zeros_(self.history_adapter[-1].weight)
            nn.init.zeros_(self.history_adapter[-1].bias)
        else:
            self.history_adapter = None
            self.history_adapter_gate = None
        if self.use_history_memory_branch:
            self.history_memory_embeds = PatchEmbed(img_size, self.history_channels, embed_dim)
            self.history_memory_pos_embed = nn.Parameter(torch.zeros(1, img_size[0], embed_dim), requires_grad=True)
            self.history_memory_blocks = nn.ModuleList(
                [
                    Block(
                        embed_dim,
                        num_heads,
                        mlp_ratio=1.0,
                        qkv_bias=True,
                        drop_path=0.0,
                        norm_layer=nn.LayerNorm,
                        proj_drop=drop_rate,
                        attn_drop=drop_rate,
                    )
                    for _ in range(max(0, int(history_memory_depth)))
                ]
            )
            self.history_memory_norm = nn.LayerNorm(embed_dim)
            self.history_memory_proj = nn.Linear(embed_dim, embed_dim)
            self.history_memory_gate = nn.Parameter(torch.tensor(history_memory_gate_init))
            self.use_history_cross_attention = use_history_cross_attention
            self.history_cross_attn = (
                MemoryCrossAttention(embed_dim, num_heads=int(history_cross_heads), drop=drop_rate)
                if self.use_history_cross_attention
                else None
            )
            self.history_cross_gate = (
                nn.Parameter(torch.tensor(history_cross_gate_init))
                if self.use_history_cross_attention
                else None
            )
        else:
            self.history_memory_embeds = None
            self.history_memory_pos_embed = None
            self.history_memory_blocks = None
            self.history_memory_norm = None
            self.history_memory_proj = None
            self.history_memory_gate = None
            self.use_history_cross_attention = False
            self.history_cross_attn = None
            self.history_cross_gate = None
        self.use_se = use_se
        self.sfno_stem = (
            LowRankSFNOStem(self.input_size, img_size=img_size, modes_h=sfno_modes_h, modes_w=sfno_modes_w)
            if use_sfno_stem
            else None
        )
        self.vertical_mixer = (
            VerticalColumnMixer(
                pressure_vars=pressure_vars,
                levels=pressure_levels,
                single_vars=single_vars,
                drop=vertical_mixer_drop,
            )
            if use_vertical_mixer
            else None
        )
        self.pressure_aware_mixer = (
            PressureAwareColumnMixer(
                pressure_vars=pressure_vars,
                levels=pressure_levels,
                single_vars=single_vars,
                pressure_level_values=pressure_level_values,
                tau=pressure_mixer_tau,
                gate_init=pressure_mixer_gate_init,
                residual_scale=pressure_mixer_residual_scale,
                drop=pressure_mixer_drop,
            )
            if use_pressure_aware_mixer
            else None
        )

        self.token_embeds = PatchEmbed(img_size, self.input_size, embed_dim)
        self.coord_embeds = PatchEmbed(img_size, in_chans=coord_in_chans, embed_dim=embed_dim)
        self.static_embeds = PatchEmbed(img_size, in_chans=static_in_chans, embed_dim=embed_dim)
        self.doy_embeds = nn.Embedding(366, embed_dim)
        self.time_harmonic_proj = nn.Sequential(
            nn.Linear(4, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )

        self.static_gate = nn.Parameter(torch.tensor(static_gate_init))
        self.surface_gate = nn.Parameter(torch.tensor(surface_gate_init))
        self.upper_gate = nn.Parameter(torch.tensor(upper_gate_init))
        self.shared_gate = nn.Parameter(torch.tensor(shared_gate_init))
        self.mass_gate = nn.Parameter(torch.tensor(mass_gate_init))
        self.static_norm = nn.LayerNorm(embed_dim)
        self.static_scale = nn.Linear(embed_dim, embed_dim)
        self.static_bias = nn.Linear(embed_dim, embed_dim)

        self.num_patches = self.token_embeds.num_patches
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, embed_dim), requires_grad=True)

        self.pos_drop = nn.Dropout(p=drop_rate)
        dpr = [x.item() for x in torch.linspace(0, drop_path, depth)]
        self.blocks = nn.ModuleList(
            [
                Block(
                    embed_dim,
                    num_heads,
                    mlp_ratio,
                    qkv_bias=True,
                    drop_path=dpr[i],
                    norm_layer=nn.LayerNorm,
                    proj_drop=drop_rate,
                    attn_drop=drop_rate,
                )
                for i in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.shared_se = TokenSE(embed_dim, reduction=se_reduction) if use_se else nn.Identity()

        head = []
        for _ in range(decoder_depth):
            head.extend([nn.Linear(embed_dim, embed_dim), nn.GELU()])
        head.append(nn.Linear(embed_dim, self.output_size * self.output_len * self.img_size[1]))
        self.head = nn.Sequential(*head)

        surface_refine_in = embed_dim * (3 if self.surface_head_use_static else 2)
        upper_refine_in = embed_dim * (2 if self.upper_head_use_time else 1)
        self.surface_refine = nn.Sequential(
            nn.Linear(surface_refine_in, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, len(self.surface_channel_indices) * self.output_len * self.img_size[1]),
        )
        self.upper_refine = nn.Sequential(
            nn.Linear(upper_refine_in, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, len(self.upper_channel_indices) * self.output_len * self.img_size[1]),
        )
        self.shared_refine = nn.Sequential(
            nn.Linear(embed_dim * 3, embed_dim),
            nn.GELU(),
            nn.Linear(
                embed_dim,
                len(self.shared_channel_indices) * self.output_len * self.img_size[1],
            ),
        )
        self.upper_horizon_embeds = (
            nn.Embedding(self.output_len, embed_dim) if self.use_horizon_upper_heads else None
        )
        self.upper_horizon_refine = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(upper_refine_in, embed_dim),
                    nn.GELU(),
                    nn.Linear(embed_dim, len(self.upper_channel_indices) * self.img_size[1]),
                )
                for _ in range(self.output_len)
            ]
        ) if self.use_horizon_upper_heads else None
        self.mass_refine = nn.Sequential(
            nn.Linear(upper_refine_in, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, len(self.mass_channel_indices) * self.output_len * self.img_size[1]),
        )
        if self.use_surface_residual_calibration:
            residual_in_chans = len(self.surface_channel_indices)
            if self.surface_residual_use_coords:
                residual_in_chans += coord_in_chans + static_in_chans
            if self.surface_residual_use_history:
                residual_in_chans += self.history_channels
            residual_hidden = max(int(surface_residual_hidden), 8)
            self.surface_residual_calibrator = nn.Sequential(
                nn.Conv2d(residual_in_chans, residual_hidden, kernel_size=3, padding=1),
                nn.GELU(),
                nn.Conv2d(residual_hidden, residual_hidden, kernel_size=3, padding=1),
                nn.GELU(),
                nn.Conv2d(residual_hidden, len(self.surface_channel_indices) * self.output_len, kernel_size=1),
            )
            self.surface_residual_gate = nn.Parameter(torch.tensor(surface_residual_gate_init))
        else:
            self.surface_residual_calibrator = None
            self.surface_residual_gate = None

        if self.use_wind_residual_calibration:
            wind_in_chans = len(self.wind_channel_indices)
            wind_in_chans += len(self.wind_residual_context_indices)
            if self.wind_residual_use_coords:
                wind_in_chans += coord_in_chans + static_in_chans
            if self.wind_residual_use_history:
                wind_in_chans += self.history_channels
            wind_hidden = max(int(wind_residual_hidden), 8)
            self.wind_residual_calibrator = nn.Sequential(
                nn.Conv2d(wind_in_chans, wind_hidden, kernel_size=3, padding=1),
                nn.GELU(),
                nn.Conv2d(wind_hidden, wind_hidden, kernel_size=3, padding=1),
                nn.GELU(),
                nn.Conv2d(wind_hidden, len(self.wind_channel_indices) * self.output_len, kernel_size=1),
            )
            self.wind_residual_gate = nn.Parameter(torch.tensor(wind_residual_gate_init))
        else:
            self.wind_residual_calibrator = None
            self.wind_residual_gate = None

        self.initialize_weights()
        # Equivalent to an extra block of columns in the upper head's first
        # linear layer: W_z*z + W_h*h + W_s*z_s + b. Construct it after legacy
        # initialization so existing parameters and checkpoints keep their shapes
        # and initialization. Both paired controls allocate the same zero-initialized
        # block; the restricted control feeds zeros into it.
        self.upper_static_projection = None
        if self.upper_head_static_slot:
            self.upper_static_projection = nn.Linear(embed_dim, embed_dim, bias=False)
            nn.init.zeros_(self.upper_static_projection.weight)

    def refine_upper(self, upper_features, static_tokens):
        if self.upper_static_projection is None:
            return self.upper_refine(upper_features)
        if static_tokens is None:
            raise ValueError("Static-slot routing requires static tokens")
        routed_static = static_tokens if self.upper_head_use_static else torch.zeros_like(static_tokens)
        hidden = self.upper_refine[0](upper_features) + self.upper_static_projection(routed_static)
        return self.upper_refine[2](self.upper_refine[1](hidden))

    def initialize_weights(self):
        trunc_normal_(self.token_embeds.proj.weight.data.view(self.token_embeds.proj.weight.shape[0], -1), std=0.02)
        trunc_normal_(self.coord_embeds.proj.weight.data.view(self.coord_embeds.proj.weight.shape[0], -1), std=0.02)
        trunc_normal_(self.static_embeds.proj.weight.data.view(self.static_embeds.proj.weight.shape[0], -1), std=0.02)
        if self.history_memory_embeds is not None:
            trunc_normal_(
                self.history_memory_embeds.proj.weight.data.view(self.history_memory_embeds.proj.weight.shape[0], -1),
                std=0.02,
            )
            trunc_normal_(self.history_memory_pos_embed, std=0.02)
        nn.init.normal_(self.doy_embeds.weight, std=0.02)
        if self.upper_horizon_embeds is not None:
            nn.init.normal_(self.upper_horizon_embeds.weight, std=0.02)
        self.apply(self._init_weights)
        if self.history_adapter is not None:
            nn.init.zeros_(self.history_adapter[-1].weight)
            nn.init.zeros_(self.history_adapter[-1].bias)
        if self.surface_residual_calibrator is not None:
            nn.init.zeros_(self.surface_residual_calibrator[-1].weight)
            nn.init.zeros_(self.surface_residual_calibrator[-1].bias)
        if self.wind_residual_calibrator is not None:
            nn.init.zeros_(self.wind_residual_calibrator[-1].weight)
            nn.init.zeros_(self.wind_residual_calibrator[-1].bias)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.LayerNorm):
            nn.init.constant_(module.bias, 0)
            nn.init.constant_(module.weight, 1.0)

    def _split_coords(self, coords: torch.Tensor):
        coord_tokens = coords[:, :self.coord_in_chans]
        static_tokens = coords[:, self.coord_in_chans:self.coord_in_chans + self.static_in_chans]
        return coord_tokens, static_tokens

    def _time_features(self, timestamp: torch.Tensor) -> torch.Tensor:
        phase = (timestamp.float() / 365.0) * (2 * torch.pi)
        harmonics = torch.stack(
            [torch.sin(phase), torch.cos(phase), torch.sin(2 * phase), torch.cos(2 * phase)],
            dim=-1,
        )
        return self.time_harmonic_proj(harmonics).unsqueeze(1)

    def unpatchify(self, x: torch.Tensor, channels: Optional[int] = None):
        patch_width = self.patch_size
        out_channels = self.output_size if channels is None else channels
        out_len = self.output_len
        height = self.img_size[0]
        width = self.img_size[1] // patch_width
        x = x.reshape(x.shape[0], height, width, patch_width, out_channels * out_len)
        x = torch.einsum("nhwpc->nchpw", x)
        return x.reshape(x.shape[0], out_len, out_channels, height, width * patch_width)

    def unpatchify_single_horizon(self, x: torch.Tensor, channels: int):
        patch_width = self.patch_size
        height = self.img_size[0]
        width = self.img_size[1] // patch_width
        x = x.reshape(x.shape[0], height, width, patch_width, channels)
        x = torch.einsum("nhwpc->nchpw", x)
        return x.reshape(x.shape[0], channels, height, width * patch_width)

    def _lowpass_residual(self, x: torch.Tensor) -> torch.Tensor:
        """Constrain mass-field corrections to large-scale Fourier modes."""
        if self.mass_lowfreq_modes_h <= 0 or self.mass_lowfreq_modes_w <= 0:
            return x
        bsz, out_len, channels, height, width = x.shape
        with torch.autocast(device_type=x.device.type, enabled=False):
            x_fp32 = x.float().reshape(bsz * out_len * channels, height, width)
            freq = torch.fft.rfft2(x_fp32, norm="ortho")
            keep_h = min(self.mass_lowfreq_modes_h, height)
            keep_w = min(self.mass_lowfreq_modes_w, freq.shape[-1])
            filtered = torch.zeros_like(freq)
            top = (keep_h + 1) // 2
            bottom = keep_h // 2
            filtered[:, :top, :keep_w] = freq[:, :top, :keep_w]
            if bottom > 0:
                filtered[:, -bottom:, :keep_w] = freq[:, -bottom:, :keep_w]
            out = torch.fft.irfft2(filtered, s=(height, width), norm="ortho")
        return out.reshape(bsz, out_len, channels, height, width).to(dtype=x.dtype)

    def _apply_history_adapter(self, x: torch.Tensor) -> torch.Tensor:
        if self.history_adapter is None:
            if self.history_channels > 0:
                return x[:, :self.input_size]
            return x
        base = x[:, :self.input_size]
        history = x[:, self.input_size:self.raw_input_size]
        if history.shape[1] != self.history_channels:
            return base
        residual = self.history_adapter(history)
        return base + torch.sigmoid(self.history_adapter_gate).to(dtype=base.dtype) * residual

    def _split_base_history(self, x: torch.Tensor):
        if self.history_channels <= 0:
            return x, None
        base = x[:, :self.input_size]
        history = x[:, self.input_size:self.raw_input_size]
        return base, history

    def _encode_history_memory(self, history: Optional[torch.Tensor]):
        if self.history_memory_embeds is None or history is None or history.shape[1] != self.history_channels:
            return None
        memory = self.history_memory_embeds(history)
        memory = self.pos_drop(memory + self.history_memory_pos_embed)
        for blk in self.history_memory_blocks:
            memory = blk(memory)
        memory = self.history_memory_norm(memory)
        return self.history_memory_proj(memory)

    def forward_encoder(self, x: torch.Tensor, coords: Optional[torch.Tensor] = None, timestamp: Optional[torch.Tensor] = None):
        if self.use_history_memory_branch:
            x, history = self._split_base_history(x)
            history_tokens = self._encode_history_memory(history)
        else:
            x = self._apply_history_adapter(x)
            history_tokens = None
        if self.pressure_aware_mixer is not None:
            x = self.pressure_aware_mixer(x)
        if self.vertical_mixer is not None:
            x = self.vertical_mixer(x)
        if self.sfno_stem is not None:
            x = self.sfno_stem(x)
        x_emb = self.token_embeds(x)
        static_tokens = None
        time_tokens = None

        if coords is not None:
            coord_inputs, static_inputs = self._split_coords(coords)
            coord_emb = self.coord_embeds(coord_inputs)
            static_tokens = self.static_norm(self.static_embeds(static_inputs))
            if self.static_to_backbone:
                static_gain = torch.sigmoid(self.static_gate)
                coord_emb = coord_emb * (1 + static_gain * torch.tanh(self.static_scale(static_tokens)))
                coord_emb = coord_emb + static_gain * self.static_bias(static_tokens)
            x_emb = x_emb + coord_emb

        if timestamp is not None:
            time_tokens = self.doy_embeds(timestamp).unsqueeze(1) + self._time_features(timestamp)
            x_emb = x_emb + time_tokens

        x = self.pos_drop(x_emb + self.pos_embed)
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        x = self.shared_se(x)
        return x, static_tokens, time_tokens, history_tokens

    def forward(self, x, coords=None, timestamp=None, return_aux=False):
        raw_current = x[:, :self.input_size]
        raw_history = x[:, self.input_size:self.raw_input_size] if self.history_channels > 0 else None
        encoded, static_tokens, time_tokens, history_tokens = self.forward_encoder(x, coords, timestamp)
        base_preds = self.unpatchify(self.head(encoded))
        preds = base_preds.clone()

        if (
            static_tokens is not None
            and time_tokens is not None
            and self.residual_head_mode == "grouped"
        ):
            shared_time = time_tokens.expand(-1, encoded.shape[1], -1)
            surface_parts = [encoded]
            if self.surface_head_use_static:
                surface_parts.append(static_tokens)
            surface_parts.append(shared_time)
            surface_features = torch.cat(surface_parts, dim=-1)
            surface_delta = self.unpatchify(
                self.surface_refine(surface_features),
                channels=len(self.surface_channel_indices),
            )
            preds[:, :, self.surface_channel_indices] = (
                preds[:, :, self.surface_channel_indices]
                + torch.sigmoid(self.surface_gate) * surface_delta
            )

            upper_encoded = encoded
            if history_tokens is not None:
                if self.history_cross_attn is not None:
                    memory_context = self.history_cross_attn(encoded, history_tokens)
                    memory_gain = torch.sigmoid(self.history_cross_gate).to(dtype=encoded.dtype)
                    upper_encoded = encoded + memory_gain * memory_context
                else:
                    memory_gain = torch.sigmoid(self.history_memory_gate).to(dtype=encoded.dtype)
                    upper_encoded = encoded + memory_gain * history_tokens

            upper_parts = [upper_encoded]
            if self.upper_head_use_time:
                upper_parts.append(shared_time)
            upper_features = torch.cat(upper_parts, dim=-1)
            if self.use_horizon_upper_heads:
                horizon_deltas = []
                for horizon_idx, refine_head in enumerate(self.upper_horizon_refine):
                    horizon_ids = torch.full(
                        (encoded.shape[0],),
                        horizon_idx,
                        dtype=torch.long,
                        device=encoded.device,
                    )
                    horizon_encoded = upper_encoded + self.upper_horizon_embeds(horizon_ids).unsqueeze(1)
                    horizon_parts = [horizon_encoded]
                    if self.upper_head_use_time:
                        horizon_parts.append(shared_time)
                    horizon_features = torch.cat(horizon_parts, dim=-1)
                    horizon_deltas.append(
                        self.unpatchify_single_horizon(
                            refine_head(horizon_features),
                            channels=len(self.upper_channel_indices),
                        )
                    )
                upper_delta = torch.stack(horizon_deltas, dim=1)
            else:
                upper_delta = self.unpatchify(
                    self.refine_upper(upper_features, static_tokens),
                    channels=len(self.upper_channel_indices),
                )
            preds[:, :, self.upper_channel_indices] = (
                preds[:, :, self.upper_channel_indices]
                + torch.sigmoid(self.upper_gate) * upper_delta
            )

            if self.use_mass_head:
                mass_delta = self.unpatchify(
                    self.mass_refine(upper_features),
                    channels=len(self.mass_channel_indices),
                )
                mass_delta = self._lowpass_residual(mass_delta)
                preds[:, :, self.mass_channel_indices] = (
                    preds[:, :, self.mass_channel_indices]
                    + torch.sigmoid(self.mass_gate) * mass_delta
                )

        if (
            static_tokens is not None
            and time_tokens is not None
            and self.residual_head_mode == "shared"
        ):
            shared_time = time_tokens.expand(-1, encoded.shape[1], -1)
            shared_features = torch.cat(
                [encoded, static_tokens, shared_time],
                dim=-1,
            )
            shared_delta = self.unpatchify(
                self.shared_refine(shared_features),
                channels=len(self.shared_channel_indices),
            )
            preds[:, :, self.shared_channel_indices] = (
                preds[:, :, self.shared_channel_indices]
                + torch.sigmoid(self.shared_gate) * shared_delta
            )

        if self.surface_residual_calibrator is not None:
            residual_inputs = [raw_current[:, self.surface_channel_indices]]
            if self.surface_residual_use_coords and coords is not None:
                residual_inputs.append(coords[:, :self.coord_in_chans + self.static_in_chans])
            if self.surface_residual_use_history and raw_history is not None:
                residual_inputs.append(raw_history)
            surface_context = torch.cat(residual_inputs, dim=1)
            surface_residual = self.surface_residual_calibrator(surface_context)
            bsz, _, height, width = surface_residual.shape
            surface_residual = surface_residual.reshape(
                bsz,
                self.output_len,
                len(self.surface_channel_indices),
                height,
                width,
            )
            preds[:, :, self.surface_channel_indices] = (
                preds[:, :, self.surface_channel_indices]
                + torch.sigmoid(self.surface_residual_gate).to(dtype=preds.dtype) * surface_residual
            )

        if self.wind_residual_calibrator is not None:
            wind_inputs = [raw_current[:, self.wind_channel_indices]]
            if self.wind_residual_context_indices:
                wind_inputs.append(raw_current[:, self.wind_residual_context_indices])
            if self.wind_residual_use_coords and coords is not None:
                wind_inputs.append(coords[:, :self.coord_in_chans + self.static_in_chans])
            if self.wind_residual_use_history and raw_history is not None:
                wind_inputs.append(raw_history)
            wind_context = torch.cat(wind_inputs, dim=1)
            wind_residual = self.wind_residual_calibrator(wind_context)
            bsz, _, height, width = wind_residual.shape
            wind_residual = wind_residual.reshape(
                bsz,
                self.output_len,
                len(self.wind_channel_indices),
                height,
                width,
            )
            preds[:, :, self.wind_channel_indices] = (
                preds[:, :, self.wind_channel_indices]
                + torch.sigmoid(self.wind_residual_gate).to(dtype=preds.dtype) * wind_residual
            )

        if return_aux:
            return preds, {
                'base_preds': base_preds,
            }

        return preds
