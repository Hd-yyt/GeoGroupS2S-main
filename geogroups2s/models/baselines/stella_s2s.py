import torch
from torch import nn


class STELLAS2SBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.1, residual: bool = True):
        super().__init__()
        self.residual = residual
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        update = self.net(x)
        return x + update if self.residual else update


class STELLAS2SBaseline(nn.Module):
    """STELLA-style lightweight station model adapted to gridded S2S fields.

    Original STELLA embeds each station independently with a spatial position
    embedding and an MLP encoder.  For ERA5 S2S, each lat-lon grid point is a
    node and the 63 atmospheric channels are processed as variables with shared
    node-position context.  This keeps the comparison on the same S2S input and
    W34/W56 output protocol while avoiding the infeasible full station-variable
    tensor used by the original station-scale implementation.
    """

    def __init__(
        self,
        img_size=(121, 240),
        input_size=63,
        output_len=2,
        embed_dim=16,
        depth=2,
        drop_rate=0.1,
        coord_in_chans=2,
        **kwargs,
    ):
        super().__init__()
        self.img_size = img_size
        self.input_size = input_size
        self.output_len = output_len
        self.embed_dim = embed_dim
        self.coord_in_chans = coord_in_chans

        self.value_embed = nn.Linear(1, embed_dim)
        self.channel_embed = nn.Embedding(input_size, embed_dim)
        self.coord_embed = nn.Sequential(
            nn.Linear(coord_in_chans, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )
        self.time_embed = nn.Sequential(
            nn.Linear(4, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )
        self.encoder = nn.Sequential(*[STELLAS2SBlock(embed_dim, drop_rate, residual=True) for _ in range(depth)])
        self.output_layer = nn.Linear(embed_dim, output_len)

    def _time_features(self, timestamp: torch.Tensor, device) -> torch.Tensor:
        if timestamp is None:
            return torch.zeros(1, 4, device=device)
        doy = timestamp.float().to(device).clamp(min=0, max=365)
        phase1 = 2.0 * torch.pi * doy / 366.0
        phase2 = 4.0 * torch.pi * doy / 366.0
        return torch.stack([torch.sin(phase1), torch.cos(phase1), torch.sin(phase2), torch.cos(phase2)], dim=-1)

    def forward(self, x: torch.Tensor, coords: torch.Tensor = None, timestamp: torch.Tensor = None, return_aux: bool = False):
        bsz, channels, height, width = x.shape
        node_count = height * width

        values = x.reshape(bsz, channels, node_count, 1)
        h = self.value_embed(values)

        channel_ids = torch.arange(channels, device=x.device)
        h = h + self.channel_embed(channel_ids).view(1, channels, 1, self.embed_dim)

        if coords is not None:
            coord = coords[:, :self.coord_in_chans].reshape(bsz, self.coord_in_chans, node_count).transpose(1, 2)
            h = h + self.coord_embed(coord).unsqueeze(1)

        t = self._time_features(timestamp, x.device)
        if t.shape[0] == 1 and bsz > 1:
            t = t.expand(bsz, -1)
        h = h + self.time_embed(t).view(bsz, 1, 1, self.embed_dim)

        h = self.encoder(h)
        pred = self.output_layer(h).permute(0, 3, 1, 2).reshape(bsz, self.output_len, channels, height, width)
        if return_aux:
            return pred, None
        return pred
