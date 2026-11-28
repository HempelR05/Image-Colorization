import torch
import torch.nn as nn
import torch.nn.functional as F


class TransformerBottleneck(nn.Module):
    """
    Self-attention over the U-Net's bottleneck feature map.

    This replaces the U-Net's CNN bottleneck. The CNN encoder and decoder
    stays the same, but only the lowest resolution layer changes from convolution
    to self-attention (each position
    """

    def __init__(self, in_channels=512, out_channels=1024, grid_size=8,
                 depth=4, heads=8, mlp_ratio=4, dropout=0.1):
        super().__init__()
        # Learned position embedding: one vector per grid position, added to each token.
        # Without it, attention treats the tokens as an unordered set and has no idea
        # which region is next to which. Stored as a (1, C, 8, 8) grid so it can be
        # resized for other image sizes (e.g. 4x4 in the 64x64 debug runs).
        # Starts small and random, learned during training.
        self.pos_embed = nn.Parameter(torch.randn(1, in_channels, grid_size, grid_size) * 0.02)

        # One transformer encoder layer = multi-head self-attention + a small MLP, with each wrapped with a residual connection and LayerNorm.
        layer = nn.TransformerEncoderLayer(
            d_model=in_channels,
            nhead=heads,
            dim_feedforward=in_channels * mlp_ratio,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=depth, enable_nested_tensor=False)

        # Final normalization of the tokens
        self.norm = nn.LayerNorm(in_channels)

        self.proj = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):

        B, C, H, W = x.shape

        # Position embedding, resized if the grid isn't 8x8.
        pos = self.pos_embed
        if pos.shape[-2:] != (H, W):
            pos = F.interpolate(pos, size=(H, W), mode="bilinear", align_corners=False)

        # Add positions, then grid 
        tokens = (x + pos).flatten(2).transpose(1, 2)

        # Self-attention: every token looks at all 64 tokens and mixes in information from the ones that matter to it.
        tokens = self.norm(self.encoder(tokens))

        # Reshape back to a grid of features for the decoder
        x = tokens.transpose(1, 2).reshape(B, C, H, W)

        # 512 -> 1024 channels for the decoder.
        return self.proj(x)


if __name__ == "__main__":
    # Self-test
    import os
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from models.unet import UNet, DoubleConv

    def count(m):
        return sum(p.numel() for p in m.parameters() if p.requires_grad)

    block = TransformerBottleneck()
    x = torch.randn(2, 512, 8, 8)
    print("Bottleneck output:", block(x).shape)            # expected (2, 1024, 8, 8)
    print("At 64x64 images (4x4 grid):", block(torch.randn(2, 512, 4, 4)).shape)  # (2, 1024, 4, 4)

    print(f"Transformer bottleneck params: {count(block):,}")
    print(f"CNN bottleneck params:         {count(DoubleConv(512, 1024)):,}")

    hybrid = UNet(in_channels=1, out_channels=313, bottleneck=TransformerBottleneck())
    print("Hybrid U-Net output:", hybrid(torch.randn(2, 1, 128, 128)).shape)   # (2, 313, 128, 128)
    print(f"Hybrid U-Net params: {count(hybrid):,}  vs CNN U-Net: {count(UNet(out_channels=313)):,}")
