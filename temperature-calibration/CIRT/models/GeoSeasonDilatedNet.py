import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvGNAct(nn.Module):
    def __init__(self, in_chans, out_chans, kernel_size=3, stride=1, dilation=1, groups=1):
        super().__init__()
        padding = ((kernel_size - 1) // 2) * dilation
        self.block = nn.Sequential(
            nn.Conv2d(in_chans, out_chans, kernel_size=kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=False),
            nn.GroupNorm(num_groups=max(1, min(8, out_chans // 8)), num_channels=out_chans),
            nn.GELU(),
        )

    def forward(self, x):
        return self.block(x)


class FiLMLayer(nn.Module):
    def __init__(self, embed_dim, channels):
        super().__init__()
        self.to_scale = nn.Linear(embed_dim, channels)
        self.to_bias = nn.Linear(embed_dim, channels)

    def forward(self, x, cond):
        scale = self.to_scale(cond).unsqueeze(-1).unsqueeze(-1)
        bias = self.to_bias(cond).unsqueeze(-1).unsqueeze(-1)
        return x * (1.0 + torch.tanh(scale)) + bias


class ResidualDilatedBlock(nn.Module):
    def __init__(self, channels, dilation, time_dim, drop=0.0):
        super().__init__()
        self.depthwise = ConvGNAct(channels, channels, kernel_size=5, dilation=dilation, groups=channels)
        self.pointwise = ConvGNAct(channels, channels, kernel_size=1)
        self.film = FiLMLayer(time_dim, channels)
        self.dropout = nn.Dropout2d(drop) if drop > 0 else nn.Identity()

    def forward(self, x, cond):
        residual = x
        x = self.depthwise(x)
        x = self.film(x, cond)
        x = self.pointwise(x)
        x = self.dropout(x)
        return residual + x


class Model(nn.Module):
    def __init__(
        self,
        img_size=(121, 240),
        input_size=63,
        output_len=2,
        embed_dim=160,
        depth=8,
        decoder_depth=2,
        mlp_ratio=4.0,
        drop_rate=0.05,
        coord_in_chans=2,
        static_in_chans=2,
        **kwargs,
    ):
        super().__init__()
        self.img_size = img_size
        self.input_size = input_size
        self.output_len = output_len
        self.coord_in_chans = coord_in_chans
        self.static_in_chans = static_in_chans
        hidden_dim = embed_dim

        self.dynamic_stem = nn.Sequential(
            ConvGNAct(input_size, hidden_dim, kernel_size=3),
            ConvGNAct(hidden_dim, hidden_dim, kernel_size=3),
        )
        self.coord_stem = nn.Sequential(
            ConvGNAct(coord_in_chans, hidden_dim // 2, kernel_size=3),
            ConvGNAct(hidden_dim // 2, hidden_dim // 2, kernel_size=3),
        )
        self.static_stem = nn.Sequential(
            ConvGNAct(static_in_chans, hidden_dim // 2, kernel_size=3),
            ConvGNAct(hidden_dim // 2, hidden_dim // 2, kernel_size=3),
        )
        self.merge = ConvGNAct(hidden_dim * 2, hidden_dim, kernel_size=1)

        self.day_embed = nn.Embedding(366, hidden_dim)
        self.harmonic_proj = nn.Sequential(
            nn.Linear(4, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        dilations = [1, 2, 4, 8, 4, 2, 1, 1]
        if depth != len(dilations):
            if depth < len(dilations):
                dilations = dilations[:depth]
            else:
                dilations = dilations + [1] * (depth - len(dilations))
        self.blocks = nn.ModuleList([
            ResidualDilatedBlock(hidden_dim, dilation=d, time_dim=hidden_dim, drop=drop_rate)
            for d in dilations
        ])

        self.stage_gates = nn.Parameter(torch.zeros(len(self.blocks)))
        self.head = nn.Sequential(
            ConvGNAct(hidden_dim * (len(self.blocks) + 1), hidden_dim, kernel_size=3),
            ConvGNAct(hidden_dim, hidden_dim, kernel_size=3),
            nn.Conv2d(hidden_dim, output_len * input_size, kernel_size=1),
        )

    def _split_coords(self, coords):
        coord = coords[:, :self.coord_in_chans]
        static = coords[:, self.coord_in_chans:self.coord_in_chans + self.static_in_chans]
        return coord, static

    def _time_cond(self, timestamp, device):
        timestamp = timestamp.long()
        phase = (timestamp.float() / 365.0) * (2.0 * math.pi)
        harmonic = torch.stack(
            [torch.sin(phase), torch.cos(phase), torch.sin(2 * phase), torch.cos(2 * phase)],
            dim=-1,
        ).to(device)
        return self.day_embed(timestamp) + self.harmonic_proj(harmonic)

    def forward(self, x, coords=None, timestamp=None):
        dyn = self.dynamic_stem(x)
        if coords is None:
            static_ctx = torch.zeros_like(dyn)
        else:
            coord, static = self._split_coords(coords)
            coord_feat = self.coord_stem(coord)
            static_feat = self.static_stem(static)
            static_ctx = torch.cat([coord_feat, static_feat], dim=1)
            static_ctx = self.merge(torch.cat([dyn, static_ctx], dim=1))

        x = dyn + static_ctx
        cond = self._time_cond(timestamp if timestamp is not None else torch.zeros(x.shape[0], device=x.device, dtype=torch.long), x.device)

        features = [x]
        for gate, block in zip(self.stage_gates, self.blocks):
            x = block(x, cond)
            features.append(torch.sigmoid(gate) * x)

        fused = torch.cat(features, dim=1)
        out = self.head(fused)
        out = out.view(out.shape[0], self.output_len, self.input_size, self.img_size[0], self.img_size[1])
        return out
