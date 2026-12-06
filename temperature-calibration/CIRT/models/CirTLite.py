import torch
import torch.nn as nn
from timm.layers import DropPath, Mlp
from timm.models.vision_transformer import trunc_normal_


class PatchEmbed(nn.Module):
    def __init__(
        self,
        img_size=(121, 240),
        in_chans=63,
        embed_dim=192,
        norm_layer=None,
        flatten=True,
        bias=True,
    ):
        super().__init__()
        self.img_size = img_size
        self.num_patches = img_size[0]
        self.flatten = flatten
        self.proj = nn.Conv2d(
            in_chans,
            embed_dim,
            kernel_size=(1, img_size[1]),
            stride=1,
            bias=bias,
        )
        self.norm = norm_layer(embed_dim) if norm_layer else nn.Identity()

    def forward(self, x):
        x = self.proj(x)
        if self.flatten:
            x = x.flatten(2).transpose(1, 2)
        return self.norm(x)


class LayerScale(nn.Module):
    def __init__(self, dim, init_values=1e-5):
        super().__init__()
        self.gamma = nn.Parameter(init_values * torch.ones(dim))

    def forward(self, x):
        return x * self.gamma


class SpectralAttentionLite(nn.Module):
    def __init__(
        self,
        dim,
        num_heads=8,
        qkv_bias=True,
        attn_drop=0.0,
        proj_drop=0.0,
    ):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError("dim should be divisible by num_heads")
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        freq_dim = (dim // 2 + 1) * 2
        self.qkv = nn.Linear(freq_dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        bsz, tokens, channels = x.shape

        x = torch.fft.rfft(x, norm="forward")
        x = torch.view_as_real(x)
        x = torch.cat((x[..., 0], -x[..., 1]), dim=-1)

        qkv = self.qkv(x)
        qkv = qkv.view(bsz, tokens, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)

        q = q * self.scale
        attn = q @ k.transpose(-2, -1)
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = attn @ v
        x = x.transpose(1, 2).reshape(bsz, tokens, channels)
        x = self.proj_drop(self.proj(x))

        real, imag = torch.chunk(x, 2, dim=-1)
        x = torch.stack([real, -imag], dim=-1)
        x = torch.view_as_complex(x.contiguous())
        return torch.fft.irfft(x, n=self.dim, norm="forward")


class LocalTokenMixer(nn.Module):
    def __init__(self, dim, kernel_size=5, drop=0.0):
        super().__init__()
        padding = kernel_size // 2
        self.norm = nn.LayerNorm(dim)
        self.depthwise = nn.Conv1d(
            dim,
            dim,
            kernel_size=kernel_size,
            padding=padding,
            groups=dim,
        )
        self.pointwise = nn.Conv1d(dim, dim, kernel_size=1)
        self.act = nn.GELU()
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        residual = x
        x = self.norm(x).transpose(1, 2)
        x = self.depthwise(x)
        x = self.act(self.pointwise(x))
        x = self.drop(x.transpose(1, 2))
        return residual + x


class LiteBlock(nn.Module):
    def __init__(
        self,
        dim,
        num_heads,
        mlp_ratio=3.0,
        drop=0.0,
        attn_drop=0.0,
        drop_path=0.0,
        init_values=1e-5,
        mixer_kernel_size=5,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = SpectralAttentionLite(
            dim=dim,
            num_heads=num_heads,
            qkv_bias=True,
            attn_drop=attn_drop,
            proj_drop=drop,
        )
        self.ls1 = LayerScale(dim, init_values=init_values)
        self.drop_path1 = DropPath(drop_path) if drop_path > 0 else nn.Identity()

        self.local_mixer = LocalTokenMixer(dim, kernel_size=mixer_kernel_size, drop=drop)

        self.norm2 = nn.LayerNorm(dim)
        self.mlp = Mlp(
            in_features=dim,
            hidden_features=int(dim * mlp_ratio),
            act_layer=nn.GELU,
            drop=drop,
        )
        self.ls2 = LayerScale(dim, init_values=init_values)
        self.drop_path2 = DropPath(drop_path) if drop_path > 0 else nn.Identity()

    def forward(self, x):
        x = x + self.drop_path1(self.ls1(self.attn(self.norm1(x))))
        x = self.local_mixer(x)
        x = x + self.drop_path2(self.ls2(self.mlp(self.norm2(x))))
        return x


class Model(nn.Module):
    def __init__(
        self,
        img_size=(121, 240),
        input_size=63,
        embed_dim=192,
        depth=6,
        decoder_depth=2,
        num_heads=8,
        mlp_ratio=3.0,
        drop_path=0.08,
        drop_rate=0.05,
        mixer_kernel_size=5,
        output_len=2,
    ):
        super().__init__()
        self.img_size = img_size
        self.patch_size = img_size[1]
        self.input_size = input_size
        self.output_len = output_len

        self.token_embeds = PatchEmbed(img_size=img_size, in_chans=input_size, embed_dim=embed_dim)
        self.coord_embeds = PatchEmbed(img_size=img_size, in_chans=2, embed_dim=embed_dim)
        self.doy_embeds = nn.Embedding(366, embed_dim)

        self.coord_gate = nn.Parameter(torch.full((1, 1, embed_dim), -0.5))
        self.time_gate = nn.Parameter(torch.full((1, 1, embed_dim), -0.5))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.token_embeds.num_patches, embed_dim))
        self.pos_drop = nn.Dropout(p=drop_rate)

        dpr = torch.linspace(0, drop_path, depth).tolist()
        self.blocks = nn.ModuleList(
            [
                LiteBlock(
                    dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    drop=drop_rate,
                    attn_drop=drop_rate,
                    drop_path=dpr[idx],
                    mixer_kernel_size=mixer_kernel_size,
                )
                for idx in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(embed_dim)

        head = []
        for _ in range(decoder_depth):
            head.extend([nn.Linear(embed_dim, embed_dim), nn.GELU()])
        head.append(nn.Linear(embed_dim, input_size * output_len * img_size[1]))
        self.head = nn.Sequential(*head)

        self.initialize_weights()

    def initialize_weights(self):
        trunc_normal_(self.token_embeds.proj.weight.view(self.token_embeds.proj.weight.shape[0], -1), std=0.02)
        trunc_normal_(self.coord_embeds.proj.weight.view(self.coord_embeds.proj.weight.shape[0], -1), std=0.02)
        nn.init.normal_(self.doy_embeds.weight, std=0.02)
        trunc_normal_(self.pos_embed, std=0.02)
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.LayerNorm):
            nn.init.constant_(module.bias, 0)
            nn.init.constant_(module.weight, 1.0)
        elif isinstance(module, nn.Conv1d):
            nn.init.kaiming_normal_(module.weight, mode="fan_out")
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)

    def unpatchify(self, x):
        patch_width = self.patch_size
        channels = self.input_size
        height = self.img_size[0]
        width = self.img_size[1] // patch_width
        x = x.reshape(x.shape[0], height, width, patch_width, channels * self.output_len)
        x = torch.einsum("nhwpc->nchpw", x)
        return x.reshape(x.shape[0], self.output_len, channels, height, width * patch_width)

    def forward_encoder(self, x, coords=None, timestamp=None):
        x = self.token_embeds(x)

        if coords is not None:
            coord_tokens = self.coord_embeds(coords)
            x = x + torch.sigmoid(self.coord_gate) * coord_tokens

        if timestamp is not None:
            time_tokens = self.doy_embeds(timestamp).unsqueeze(1)
            x = x + torch.sigmoid(self.time_gate) * time_tokens

        x = self.pos_drop(x + self.pos_embed)
        for block in self.blocks:
            x = block(x)
        return self.norm(x)

    def forward(self, x, coords=None, timestamp=None):
        x = self.forward_encoder(x, coords=coords, timestamp=timestamp)
        return self.unpatchify(self.head(x))
