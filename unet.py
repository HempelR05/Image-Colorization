import torch
import torch.nn as nn

def DoubleConv(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True)
    )

class UNet(nn.Module):
    def __init__(self, in_channels=1, out_channels=2, features=[64, 128, 256, 512]):
        super().__init__()   # shorter modern form, same thing
        self.max_pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.down_conv_1 = DoubleConv(in_channels, features[0])
        self.down_conv_2 = DoubleConv(features[0], features[1])
        self.down_conv_3 = DoubleConv(features[1], features[2])
        self.down_conv_4 = DoubleConv(features[2], features[3]) 

    def forward(self, x):
        x1 = self.down_conv_1(x)
        x2 = self.max_pool(x1)
        x3 = self.down_conv_2(x2)
        x4 = self.max_pool(x3)
        x5 = self.down_conv_3(x4)
        x6 = self.max_pool(x5)
        x7 = self.down_conv_4(x6)

        return x7


    if __name__ == "__main__":
        x = torch.randn((3, 1, 160, 160))
        model = UNet(in_channels=1, out_channels=2)
        preds = model(x)
        print(preds.shape)  # should be [3, 2, 10, 10]