"""
Low-rank lat-weighted spectral mixing (SFNO-style stem).

Uses sqrt(cos(lat)) area weighting before rfft2 and unweighting after irfft2 to reduce
polar artifacts compared to a naive spatial-only path, while mixing channels in a
truncated complex Fourier block (FNO / SFNO family).
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn


def latitude_sqrt_area_weights(h: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """ERA5-style 1.5° grid: 121 latitudes from 90°N to 90°S (linear)."""
    lats_deg = torch.linspace(90.0, -90.0, h, device=device, dtype=dtype)
    cos_lat = torch.cos(lats_deg * (math.pi / 180.0)).abs().clamp(min=1e-3)
    return torch.sqrt(cos_lat).view(1, 1, h, 1)


class LowRankSFNOStem(nn.Module):
    def __init__(
        self,
        channels: int,
        img_size=(121, 240),
        modes_h: int = 48,
        modes_w: int = 64,
    ):
        super().__init__()
        h, w = int(img_size[0]), int(img_size[1])
        self.img_size = (h, w)
        self.channels = channels
        self.modes_h = min(int(modes_h), h)
        self.modes_w = min(int(modes_w), w // 2 + 1)

        scale = 1.0 / (channels * self.modes_h * self.modes_w + 1e-6) ** 0.5
        self.w_real = nn.Parameter(torch.randn(channels, channels, self.modes_h, self.modes_w) * scale)
        self.w_imag = nn.Parameter(torch.randn(channels, channels, self.modes_h, self.modes_w) * scale)
        self.bias = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.residual_gate = nn.Parameter(torch.tensor(-4.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        b, c, h, w = x.shape
        if c != self.channels or (h, w) != self.img_size:
            raise ValueError(f"LowRankSFNOStem expects B,{self.channels},{self.img_size[0]},{self.img_size[1]}, got {x.shape}")

        # Keep FFT and complex arithmetic in float32 even when the outer model runs under AMP.
        with torch.autocast(device_type=x.device.type, enabled=False):
            x_fp32 = x.float()
            lw = latitude_sqrt_area_weights(h, x_fp32.dtype, x_fp32.device)
            xw = x_fp32 * lw
            x_ft = torch.fft.rfft2(xw, norm="ortho")

            mh, mw = self.modes_h, self.modes_w
            z = x_ft[:, :, :mh, :mw]
            zr, zi = z.real, z.imag
            wr, wi = self.w_real.float(), self.w_imag.float()

            out_real = torch.einsum("ocxy,bcxy->boxy", wr, zr) - torch.einsum("ocxy,bcxy->boxy", wi, zi)
            out_imag = torch.einsum("ocxy,bcxy->boxy", wr, zi) + torch.einsum("ocxy,bcxy->boxy", wi, zr)

            out_ft = x_ft.clone()
            out_ft[:, :, :mh, :mw] = torch.complex(out_real, out_imag)

            y = torch.fft.irfft2(out_ft, s=(h, w), norm="ortho")
            y = y / lw.clamp(min=1e-2)
            out = x_fp32 + y + self.bias.float()

        delta = out.to(dtype=residual.dtype) - x_fp32.to(dtype=residual.dtype)
        return residual + torch.sigmoid(self.residual_gate).to(dtype=residual.dtype) * delta
