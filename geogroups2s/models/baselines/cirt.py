from functools import lru_cache
import numpy as np
import torch
import torch.nn as nn
from timm.models.vision_transformer import trunc_normal_
from torch.jit import Final
import torch.nn.functional as F
from typing import Optional
from timm.layers import DropPath, use_fused_attn, Mlp

from geogroups2s.models.spectral_stem import LowRankSFNOStem


# --------------------------------------------------------
# Core components
# --------------------------------------------------------

class PatchEmbed(nn.Module):
    """
    Embed each latitude row of a two-dimensional field as one token.
    """

    def __init__(
            self,
            img_size=[121, 240],
            in_chans=63,
            embed_dim=768,
            norm_layer=None,
            flatten=True,
            bias=True,
    ):
        super().__init__()
        self.img_size = img_size
        self.num_patches = img_size[0]  # H (121)
        self.flatten = flatten

        # The kernel spans the full longitude dimension.
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=[1, img_size[1]], stride=1, bias=bias)
        self.norm = norm_layer(embed_dim) if norm_layer else nn.Identity()

    def forward(self, x):
        B, C, H, W = x.shape
        x = self.proj(x)  # -> [B, Embed_Dim, H, 1]
        if self.flatten:
            x = x.flatten(2).transpose(1, 2)  # BCHW -> BNC -> [B, H, Embed_Dim]
        x = self.norm(x)
        return x


class Attention(nn.Module):
    fused_attn: Final[bool]

    def __init__(
            self,
            dim: int,
            num_heads: int = 8,
            qkv_bias: bool = False,
            qk_norm: bool = False,
            attn_drop: float = 0.,
            proj_drop: float = 0.,
            norm_layer: nn.Module = nn.LayerNorm,
    ) -> None:
        super().__init__()
        assert dim % num_heads == 0, 'dim should be divisible by num_heads'
        self.num_heads = num_heads
        self.head_dim = dim // self.num_heads
        self.scale = self.head_dim ** -0.5
        self.fused_attn = use_fused_attn()
        self.dim = dim

        # Retain the attention bias after collapsing the longitude dimension.
        self.attn_bias = nn.Parameter(torch.zeros(121, 121, 2), requires_grad=True)

        self.qkv = nn.Linear((dim // 2 + 1) * 2, dim * 3, bias=qkv_bias)
        self.q = nn.Linear((dim // 2 + 1) * 2, dim, bias=qkv_bias)
        self.k = nn.Linear((dim // 2 + 1) * 2, dim, bias=qkv_bias)
        self.v = nn.Linear((dim // 2 + 1) * 2, dim, bias=qkv_bias)

        self.q_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape

        # Keep the FFT-based token mixing in float32 to avoid ComplexHalf instability under AMP.
        with torch.autocast(device_type=x.device.type, enabled=False):
            x_fp32 = x.float()
            x_freq = torch.fft.rfft(x_fp32, norm="forward")
            x_freq = torch.view_as_real(x_freq)
            x_freq = torch.cat((x_freq[:, :, :, 0], -x_freq[:, :, :, 1]), dim=-1)

            q = self.q(x_freq).reshape(B, self.num_heads, N, self.head_dim)
            k = self.k(x_freq).reshape(B, self.num_heads, N, self.head_dim)
            v = self.v(x_freq).reshape(B, self.num_heads, N, self.head_dim)
            q = q * self.scale
            attn = q @ k.transpose(-2, -1)

            attn = attn.softmax(dim=-1)
            attn = self.attn_drop(attn)
            x_out = attn @ v
            x_out = x_out.transpose(1, 2).reshape(B, N, C)
            x_out = self.proj(x_out)
            x_out = self.proj_drop(x_out)

            real, img = torch.split(x_out, x_out.shape[-1] // 2, dim=-1)
            x_out = torch.stack([real, -img], dim=-1)
            x_out = torch.view_as_complex(x_out)
            x_out = torch.fft.irfft(x_out, self.dim, norm="forward")

        return x_out.to(dtype=x.dtype)


class LayerScale(nn.Module):
    def __init__(self, dim: int, init_values: float = 1e-5, inplace: bool = False) -> None:
        super().__init__()
        self.inplace = inplace
        self.gamma = nn.Parameter(init_values * torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.mul_(self.gamma) if self.inplace else x * self.gamma


class Block(nn.Module):
    def __init__(
            self, dim: int, num_heads: int, mlp_ratio: float = 4., qkv_bias: bool = False,
            qk_norm: bool = False, proj_drop: float = 0., attn_drop: float = 0.,
            init_values: Optional[float] = None, drop_path: float = 0.,
            act_layer: nn.Module = nn.GELU, norm_layer: nn.Module = nn.LayerNorm, mlp_layer: nn.Module = Mlp,
    ) -> None:
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_norm=qk_norm, attn_drop=attn_drop,
                              proj_drop=proj_drop, norm_layer=norm_layer)
        self.ls1 = LayerScale(dim, init_values=init_values) if init_values else nn.Identity()
        self.drop_path1 = DropPath(drop_path) if drop_path > 0. else nn.Identity()

        self.norm2 = norm_layer(dim)
        self.mlp = mlp_layer(in_features=dim, hidden_features=int(dim * mlp_ratio), act_layer=act_layer, drop=proj_drop)
        self.ls2 = LayerScale(dim, init_values=init_values) if init_values else nn.Identity()
        self.drop_path2 = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.drop_path1(self.ls1(self.attn(self.norm1(x))))
        x = x + self.drop_path2(self.ls2(self.mlp(self.norm2(x))))
        return x


# --------------------------------------------------------
# CirT model with coordinate and seasonal embeddings
# --------------------------------------------------------

class CirTBaseline(nn.Module):
    def __init__(
            self,
            img_size=[121, 240],
            input_size=63,
            coord_in_chans=2,
            patch_size=124,  # Kept for API compatibility; img_size[1] defines the effective patch width.
            embed_dim=256,
            depth=8,
            decoder_depth=2,
            num_heads=16,
            mlp_ratio=4.0,
            drop_path=0.1,
            drop_rate=0.1,
            output_len=2,
            use_sfno_stem: bool = False,
            sfno_modes_h: int = 48,
            sfno_modes_w: int = 64,
    ):
        super().__init__()

        self.img_size = img_size
        self.patch_size = img_size[1]
        self.input_size = input_size
        self.output_len = output_len
        self.use_sfno_stem = use_sfno_stem
        self.sfno_stem = (
            LowRankSFNOStem(
                channels=input_size,
                img_size=(img_size[0], img_size[1]),
                modes_h=sfno_modes_h,
                modes_w=sfno_modes_w,
            )
            if use_sfno_stem
            else None
        )

        # --------------------------------------------------------------------------
        # 1. Embedding layers
        # --------------------------------------------------------------------------

        # A. Atmospheric fields: (Batch, 63, H, W) -> (Batch, H, Embed_Dim)
        self.token_embeds = PatchEmbed(img_size, input_size, embed_dim)

        # B. Coordinates: (Batch, 2, H, W) -> (Batch, H, Embed_Dim)
        # The two input channels represent latitude and longitude.
        self.coord_embeds = PatchEmbed(img_size, in_chans=coord_in_chans, embed_dim=embed_dim)

        # C. Day of year: (Batch) -> (Batch, Embed_Dim)
        # Allocate 366 entries to include leap years.
        self.doy_embeds = nn.Embedding(366, embed_dim)

        self.num_patches = self.token_embeds.num_patches
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, embed_dim), requires_grad=True)

        # --------------------------------------------------------------------------
        # 2. ViT Backbone
        # --------------------------------------------------------------------------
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
                )
                for i in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(embed_dim)

        # --------------------------------------------------------------------------
        # 3. Prediction Head
        # --------------------------------------------------------------------------
        self.head = nn.ModuleList()
        for _ in range(decoder_depth):
            self.head.append(nn.Linear(embed_dim, embed_dim))
            self.head.append(nn.GELU())

        # Size the output layer according to the forecast length.
        self.head.append(nn.Linear(embed_dim, self.input_size * self.output_len * self.img_size[1]))
        self.head = nn.Sequential(*self.head)

        self.initialize_weights()

    def initialize_weights(self):
        # Initialize the atmospheric-field embedding.
        w = self.token_embeds.proj.weight.data
        trunc_normal_(w.view([w.shape[0], -1]), std=0.02)

        # Initialize the coordinate embedding.
        w_c = self.coord_embeds.proj.weight.data
        trunc_normal_(w_c.view([w_c.shape[0], -1]), std=0.02)

        # Initialize the day-of-year embedding.
        nn.init.normal_(self.doy_embeds.weight, std=0.02)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def unpatchify(self, x: torch.Tensor, h=None, w=None):
        """
        x: (B, L, V * output_len * patch_size)
        return imgs: (B, output_len, V, H, W)
        """
        p = self.patch_size
        c = self.input_size
        ol = self.output_len
        h = self.img_size[0] // 1
        w = self.img_size[1] // p
        assert h * w == x.shape[1]

        # Match the layout produced by the prediction head.
        # head output: [B, N, C * ol * p]
        x = x.reshape(shape=(x.shape[0], h, w, p, c * ol))
        x = torch.einsum("nhwpc->nchpw", x)
        imgs = x.reshape(shape=(x.shape[0], ol, c, h, w * p))
        return imgs

    def forward_encoder(self, x: torch.Tensor, coords: Optional[torch.Tensor] = None,
                        timestamp: Optional[torch.Tensor] = None):
        # 1. Atmospheric-field embedding
        # x: [B, 63, H, W] -> [B, H, D]
        x_emb = self.token_embeds(x)

        # 2. Coordinate embedding
        if coords is not None:
            # coords: [B, 2, H, W] -> [B, H, D]
            c_emb = self.coord_embeds(coords)
            x_emb = x_emb + c_emb

        # 3. Day-of-year embedding
        if timestamp is not None:
            # timestamp: [B]
            # timestamp contains preprocessed day-of-year indices in [0, 365].

            # [B, D] -> [B, 1, D], then broadcast over latitude tokens.
            t_emb = self.doy_embeds(timestamp).unsqueeze(1)
            x_emb = x_emb + t_emb

        # 4. Add learnable positional embeddings.
        x = x_emb + self.pos_embed
        x = self.pos_drop(x)

        # 5. Transformer Blocks
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)

        return x

    def forward(self, x, coords=None, timestamp=None):
        """
        x: [B, 63, H, W]
        coords: optional tensor with shape [B, 2, H, W]
        timestamp: optional day-of-year index tensor with shape [B]
        """
        B, V, H, W = x.shape

        if self.sfno_stem is not None:
            x = self.sfno_stem(x)

        # Encode atmospheric fields with coordinate and seasonal context.
        out_transformers = self.forward_encoder(x, coords, timestamp)

        # Decode
        preds = self.head(out_transformers)
        preds = self.unpatchify(preds)  # -> [B, Output_Len, V, H, W]

        return preds
