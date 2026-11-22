import torch
import torch.nn as nn


def DoubleConv(in_channels, out_channels):

    return nn.Sequential(
        # First conv: change the number of channels, look at 3x3 neighborhoods
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),   # keep activations well-scaled -> stable, faster training
        nn.ReLU(inplace=True),          # non-linearity so the network can learn complex patterns

        # Second conv: same number of channels, refines the features further
        nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


class UNet(nn.Module):

    def __init__(self, in_channels=1, out_channels=2, features=(64, 128, 256, 512), bottleneck=None):
        super().__init__()

        self.max_pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Encoder
        self.down_conv_1 = DoubleConv(in_channels, features[0])   #   1 ->  64
        self.down_conv_2 = DoubleConv(features[0], features[1])   #  64 -> 128
        self.down_conv_3 = DoubleConv(features[1], features[2])   # 128 -> 256
        self.down_conv_4 = DoubleConv(features[2], features[3])   # 256 -> 512

        # Bottleneck
        if bottleneck is None:
            self.bottleneck = DoubleConv(features[3], features[3] * 2)
        else:
            self.bottleneck = bottleneck

        # Decoder
        self.up_trans_1 = nn.ConvTranspose2d(features[3] * 2, features[3], kernel_size=2, stride=2)
        self.up_conv_1 = DoubleConv(features[3] * 2, features[3])

        self.up_trans_2 = nn.ConvTranspose2d(features[3], features[2], kernel_size=2, stride=2)
        self.up_conv_2 = DoubleConv(features[2] * 2, features[2])

        self.up_trans_3 = nn.ConvTranspose2d(features[2], features[1], kernel_size=2, stride=2)
        self.up_conv_3 = DoubleConv(features[1] * 2, features[1])

        self.up_trans_4 = nn.ConvTranspose2d(features[1], features[0], kernel_size=2, stride=2)
        self.up_conv_4 = DoubleConv(features[0] * 2, features[0])

        # Output layer
        self.out = nn.Conv2d(features[0], out_channels, kernel_size=1)

    def forward(self, x):

        # Encoder
        # Each xN is saved for skip connection
        x1 = self.down_conv_1(x)                    # (B,   64, 128, 128)
        x2 = self.down_conv_2(self.max_pool(x1))    # (B,  128,  64,  64)
        x3 = self.down_conv_3(self.max_pool(x2))    # (B,  256,  32,  32)
        x4 = self.down_conv_4(self.max_pool(x3))    # (B,  512,  16,  16)

        # Bottleneck 
        b = self.bottleneck(self.max_pool(x4))      # (B, 1024,   8,   8)

        # Decoder
        d = self.up_trans_1(b)                      # (B,  512,  16,  16)
        d = torch.cat([x4, d], dim=1)               # (B, 1024,  16,  16)  
        d = self.up_conv_1(d)                       # (B,  512,  16,  16)

        d = self.up_trans_2(d)                      # (B,  256,  32,  32)
        d = torch.cat([x3, d], dim=1)               # (B,  512,  32,  32)
        d = self.up_conv_2(d)                       # (B,  256,  32,  32)

        d = self.up_trans_3(d)                      # (B,  128,  64,  64)
        d = torch.cat([x2, d], dim=1)               # (B,  256,  64,  64)
        d = self.up_conv_3(d)                       # (B,  128,  64,  64)

        d = self.up_trans_4(d)                      # (B,   64, 128, 128)
        d = torch.cat([x1, d], dim=1)               # (B,  128, 128, 128)
        d = self.up_conv_4(d)                       # (B,   64, 128, 128)

        # Output 
        return self.out(d)                          # (B, out_channels, 128, 128)


if __name__ == "__main__":

    x = torch.randn((3, 1, 128, 128))

    model = UNet(in_channels=1, out_channels=2)
    preds = model(x)
    print("Regression output:", preds.shape)  

    model_cls = UNet(in_channels=1, out_channels=313)
    print("Classification output:", model_cls(x).shape)  

    # Number of trainable parameters for comparing CNN vs. transformer
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {n_params:,}")
