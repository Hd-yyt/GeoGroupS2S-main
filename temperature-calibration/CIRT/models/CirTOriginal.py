import torch
import torch.nn as nn

from CIRT.models import CirT


class Model(CirT.Model):
    """
    A cleaner CirT reproduction baseline that keeps the original spectral
    backbone and prediction head, while disabling the later-added coordinate
    and day-of-year embeddings used by the local enhanced baseline.
    """

    def __init__(
        self,
        img_size=[121, 240],
        input_size=63,
        coord_in_chans=2,
        patch_size=124,
        embed_dim=256,
        depth=8,
        decoder_depth=2,
        num_heads=16,
        mlp_ratio=4.0,
        drop_path=0.1,
        drop_rate=0.1,
        output_len=2,
    ):
        super().__init__(
            img_size=img_size,
            input_size=input_size,
            coord_in_chans=coord_in_chans,
            patch_size=patch_size,
            embed_dim=embed_dim,
            depth=depth,
            decoder_depth=decoder_depth,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            drop_path=drop_path,
            drop_rate=drop_rate,
            output_len=output_len,
        )
        # Replace later-added auxiliary embeddings with identity/no-op logic.
        self.coord_embeds = nn.Identity()
        self.doy_embeds = None

    def forward_encoder(self, x: torch.Tensor, coords=None, timestamp=None):
        x_emb = self.token_embeds(x)
        x = x_emb + self.pos_embed
        x = self.pos_drop(x)

        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        return x

    def forward(self, x, coords=None, timestamp=None):
        out_transformers = self.forward_encoder(x)
        preds = self.head(out_transformers)
        preds = self.unpatchify(preds)
        return preds
