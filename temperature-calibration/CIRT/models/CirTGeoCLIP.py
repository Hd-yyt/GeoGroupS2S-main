import torch
import torch.nn as nn
from timm.models.vision_transformer import trunc_normal_
from torch.jit import Final
from typing import Optional
from timm.layers import DropPath, use_fused_attn, Mlp
from geoclip import LocationEncoder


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
        embed_dim=256,
        depth=8,
        decoder_depth=2,
        num_heads=16,
        mlp_ratio=4.0,
        drop_path=0.1,
        drop_rate=0.1,
        output_len=2,
        geoclip_fusion="coord-mod",
        geoclip_trainable=False,
        coord_residual_ratio=0.15,
    ):
        super().__init__()

        self.img_size = img_size
        self.patch_size = img_size[1]
        self.input_size = input_size
        self.output_len = output_len
        self.geoclip_fusion = geoclip_fusion
        self.coord_residual_ratio = coord_residual_ratio

        self.token_embeds = PatchEmbed(img_size, input_size, embed_dim)
        self.coord_embeds = PatchEmbed(img_size, in_chans=2, embed_dim=embed_dim)
        self.doy_embeds = nn.Embedding(366, embed_dim)

        self.geoclip_encoder = LocationEncoder(from_pretrained=True)
        if not geoclip_trainable:
            for param in self.geoclip_encoder.parameters():
                param.requires_grad = False
        self.geoclip_proj = nn.Sequential(
            nn.LayerNorm(512),
            nn.Linear(512, embed_dim),
        )
        self.coord_geoclip_scale = nn.Linear(embed_dim, embed_dim)
        self.coord_geoclip_bias = nn.Linear(embed_dim, embed_dim)
        self.coord_geoclip_gate = nn.Parameter(torch.tensor(-1.0))
        self.register_buffer("cached_geoclip_rows", None, persistent=False)
        self.register_buffer("cached_coord_signature", None, persistent=False)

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

        self.initialize_weights()

    def initialize_weights(self):
        trunc_normal_(self.token_embeds.proj.weight.data.view(self.token_embeds.proj.weight.shape[0], -1), std=0.02)
        trunc_normal_(self.coord_embeds.proj.weight.data.view(self.coord_embeds.proj.weight.shape[0], -1), std=0.02)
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

    def _coords_signature(self, coords: torch.Tensor) -> torch.Tensor:
        sample = coords[0] if coords.dim() == 4 else coords
        return torch.stack([sample.mean(), sample.std(), sample.min(), sample.max()]).detach()

    def _build_geoclip_row_embeddings(self, coords: torch.Tensor) -> torch.Tensor:
        sample = coords[0] if coords.dim() == 4 else coords
        lat_norm = sample[0]
        lon_norm = sample[1]
        lat = lat_norm * 180.0 - 90.0
        lon = lon_norm * 360.0
        latlon = torch.stack([lat, lon], dim=-1).reshape(-1, 2)
        geoclip_tokens = self.geoclip_encoder(latlon)
        geoclip_tokens = geoclip_tokens.reshape(self.img_size[0], self.img_size[1], -1).mean(dim=1)
        return self.geoclip_proj(geoclip_tokens)

    def _get_geoclip_rows(self, coords: torch.Tensor) -> torch.Tensor:
        signature = self._coords_signature(coords)
        needs_refresh = (
            self.cached_geoclip_rows is None
            or self.cached_coord_signature is None
            or self.cached_geoclip_rows.device != coords.device
            or not torch.allclose(signature, self.cached_coord_signature.to(signature.device))
        )
        if needs_refresh:
            rows = self._build_geoclip_row_embeddings(coords).to(coords.device)
            self.cached_geoclip_rows = rows.detach()
            self.cached_coord_signature = signature.detach()
        return self.cached_geoclip_rows.unsqueeze(0)

    def unpatchify(self, x: torch.Tensor):
        patch_width = self.patch_size
        channels = self.input_size
        out_len = self.output_len
        height = self.img_size[0]
        width = self.img_size[1] // patch_width
        x = x.reshape(x.shape[0], height, width, patch_width, channels * out_len)
        x = torch.einsum("nhwpc->nchpw", x)
        return x.reshape(x.shape[0], out_len, channels, height, width * patch_width)

    def forward_encoder(self, x: torch.Tensor, coords: Optional[torch.Tensor] = None, timestamp: Optional[torch.Tensor] = None):
        x_emb = self.token_embeds(x)

        if coords is not None:
            coord_tokens = self.coord_embeds(coords)
            geoclip_rows = self._get_geoclip_rows(coords)
            geoclip_rows = geoclip_rows.expand(x_emb.shape[0], -1, -1)

            if self.geoclip_fusion == "coord-mod":
                scale = torch.tanh(self.coord_geoclip_scale(geoclip_rows))
                bias = self.coord_geoclip_bias(geoclip_rows)
                coord_tokens = coord_tokens * (1 + torch.sigmoid(self.coord_geoclip_gate) * scale)
                coord_tokens = coord_tokens + torch.sigmoid(self.coord_geoclip_gate) * bias
                x_emb = x_emb + coord_tokens
            elif self.geoclip_fusion == "coord-soft-replace":
                geoclip_tokens = geoclip_rows
                residual = self.coord_residual_ratio * coord_tokens
                x_emb = x_emb + geoclip_tokens + residual
            else:
                x_emb = x_emb + coord_tokens + torch.sigmoid(self.coord_geoclip_gate) * geoclip_rows

        if timestamp is not None:
            t_emb = self.doy_embeds(timestamp).unsqueeze(1)
            x_emb = x_emb + t_emb

        x = x_emb + self.pos_embed
        x = self.pos_drop(x)
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x)

    def forward(self, x, coords=None, timestamp=None):
        encoded = self.forward_encoder(x, coords, timestamp)
        preds = self.head(encoded)
        return self.unpatchify(preds)
