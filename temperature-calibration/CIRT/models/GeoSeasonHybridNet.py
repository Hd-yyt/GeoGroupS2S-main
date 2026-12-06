import torch
import torch.nn as nn

from CIRT.models import CirTOriginal, GeoSeasonDilatedNet


class Model(nn.Module):
    def __init__(
        self,
        img_size=(121, 240),
        input_size=63,
        output_len=2,
        embed_dim=192,
        depth=6,
        decoder_depth=2,
        num_heads=12,
        mlp_ratio=4.0,
        drop_path=0.08,
        drop_rate=0.05,
        coord_in_chans=2,
        static_in_chans=2,
        **kwargs,
    ):
        super().__init__()
        token_dim = embed_dim
        grid_dim = max(embed_dim // 2, 96)

        self.token_branch = CirTOriginal.Model(
            img_size=img_size,
            input_size=input_size,
            embed_dim=token_dim,
            depth=depth,
            decoder_depth=decoder_depth,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            drop_path=drop_path,
            drop_rate=drop_rate,
            output_len=output_len,
        )
        self.grid_branch = GeoSeasonDilatedNet.Model(
            img_size=img_size,
            input_size=input_size,
            output_len=output_len,
            embed_dim=grid_dim,
            depth=8,
            decoder_depth=2,
            mlp_ratio=mlp_ratio,
            drop_rate=drop_rate,
            coord_in_chans=coord_in_chans,
            static_in_chans=static_in_chans,
        )

        self.global_gate = nn.Parameter(torch.tensor(0.0))
        self.channel_gate = nn.Parameter(torch.zeros(input_size))

    def forward(self, x, coords=None, timestamp=None):
        token_out = self.token_branch(x, coords=None, timestamp=None)
        grid_out = self.grid_branch(x, coords=coords, timestamp=timestamp)
        global_mix = torch.sigmoid(self.global_gate)
        channel_mix = torch.sigmoid(self.channel_gate).view(1, 1, -1, 1, 1)
        mix = 0.5 * global_mix + 0.5 * channel_mix
        return (1.0 - mix) * token_out + mix * grid_out
