import torch
import torch.nn as nn
from timm.models.vision_transformer import trunc_normal_
from torch.jit import Final
from typing import Optional
from timm.layers import DropPath, use_fused_attn, Mlp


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


class Model(nn.Module):
    def __init__(
        self,
        img_size=(121, 240),
        input_size=63,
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
        near_surface_channels=3,
    ):
        super().__init__()
        self.img_size = img_size
        self.patch_size = img_size[1]
        self.input_size = input_size
        self.output_len = output_len
        self.coord_in_chans = coord_in_chans
        self.static_in_chans = static_in_chans
        self.near_surface_channels = near_surface_channels

        self.token_embeds = PatchEmbed(img_size, input_size, embed_dim)
        self.coord_embeds = PatchEmbed(img_size, in_chans=coord_in_chans, embed_dim=embed_dim)
        self.static_embeds = PatchEmbed(img_size, in_chans=static_in_chans, embed_dim=embed_dim)
        self.doy_embeds = nn.Embedding(366, embed_dim)
        self.time_harmonic_proj = nn.Sequential(
            nn.Linear(4, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )

        self.static_gate = nn.Parameter(torch.tensor(-1.0))
        self.surface_gate = nn.Parameter(torch.tensor(-1.0))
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

        head = []
        for _ in range(decoder_depth):
            head.extend([nn.Linear(embed_dim, embed_dim), nn.GELU()])
        head.append(nn.Linear(embed_dim, self.input_size * self.output_len * self.img_size[1]))
        self.head = nn.Sequential(*head)

        self.surface_refine = nn.Sequential(
            nn.Linear(embed_dim * 3, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, self.near_surface_channels * self.output_len * self.img_size[1]),
        )

        self.initialize_weights()

    def initialize_weights(self):
        trunc_normal_(self.token_embeds.proj.weight.data.view(self.token_embeds.proj.weight.shape[0], -1), std=0.02)
        trunc_normal_(self.coord_embeds.proj.weight.data.view(self.coord_embeds.proj.weight.shape[0], -1), std=0.02)
        trunc_normal_(self.static_embeds.proj.weight.data.view(self.static_embeds.proj.weight.shape[0], -1), std=0.02)
        nn.init.normal_(self.doy_embeds.weight, std=0.02)
        self.apply(self._init_weights)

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
        out_channels = self.input_size if channels is None else channels
        out_len = self.output_len
        height = self.img_size[0]
        width = self.img_size[1] // patch_width
        x = x.reshape(x.shape[0], height, width, patch_width, out_channels * out_len)
        x = torch.einsum("nhwpc->nchpw", x)
        return x.reshape(x.shape[0], out_len, out_channels, height, width * patch_width)

    def forward_encoder(self, x: torch.Tensor, coords: Optional[torch.Tensor] = None, timestamp: Optional[torch.Tensor] = None):
        x_emb = self.token_embeds(x)
        static_tokens = None

        if coords is not None:
            coord_inputs, static_inputs = self._split_coords(coords)
            coord_emb = self.coord_embeds(coord_inputs)
            static_tokens = self.static_norm(self.static_embeds(static_inputs))
            static_gain = torch.sigmoid(self.static_gate)
            coord_emb = coord_emb * (1 + static_gain * torch.tanh(self.static_scale(static_tokens)))
            coord_emb = coord_emb + static_gain * self.static_bias(static_tokens)
            x_emb = x_emb + coord_emb

        time_tokens = None
        if timestamp is not None:
            time_tokens = self.doy_embeds(timestamp).unsqueeze(1) + self._time_features(timestamp)
            x_emb = x_emb + time_tokens

        x = self.pos_drop(x_emb + self.pos_embed)
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x), static_tokens, time_tokens

    def forward(self, x, coords=None, timestamp=None):
        encoded, static_tokens, time_tokens = self.forward_encoder(x, coords, timestamp)
        preds = self.unpatchify(self.head(encoded))

        if static_tokens is not None and time_tokens is not None:
            surface_features = torch.cat(
                [encoded, static_tokens, time_tokens.expand(-1, encoded.shape[1], -1)],
                dim=-1,
            )
            surface_delta = self.unpatchify(
                self.surface_refine(surface_features),
                channels=self.near_surface_channels,
            )
            preds[:, :, -self.near_surface_channels:] = (
                preds[:, :, -self.near_surface_channels:]
                + torch.sigmoid(self.surface_gate) * surface_delta
            )

        return preds
