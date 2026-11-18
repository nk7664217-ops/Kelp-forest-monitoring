"""
U-Net Model Architecture for Kelp Forest Segmentation.

This model is a lightweight, CPU-efficient convolutional neural network 
based on the classic U-Net (Ronneberger et al., 2015). It includes an 
encoder (contracting path), bottleneck, and decoder (expanding path) with 
skip connections to preserve spatial details essential for identifying kelp canopies.
"""

import torch
import torch.nn as nn


class DoubleConv(nn.Module):
    """(Convolution => [BatchNorm] => ReLU) * 2"""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.double_conv(x)


class UNet(nn.Module):
    """
    Lightweight U-Net for binary kelp segmentation.
    Channels: 3 -> 16 -> 32 -> 64 -> 128 (bottleneck) -> 64 -> 32 -> 16 -> 1
    Total parameters: ~480K, ideal for CPU inference on laptop hardware.
    """

    def __init__(self, in_channels: int = 3, out_channels: int = 1):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

        # Encoder
        self.down1 = DoubleConv(in_channels, 16)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.down2 = DoubleConv(16, 32)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.down3 = DoubleConv(32, 64)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)

        # Bottleneck
        self.bridge = DoubleConv(64, 128)

        # Decoder with skip connections
        self.up3 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.conv3 = DoubleConv(128, 64)

        self.up2 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.conv2 = DoubleConv(64, 32)

        self.up1 = nn.ConvTranspose2d(32, 16, kernel_size=2, stride=2)
        self.conv1 = DoubleConv(32, 16)

        # Final 1x1 convolution
        self.out_conv = nn.Conv2d(16, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Encoder
        x1 = self.down1(x)
        x2 = self.down2(self.pool1(x1))
        x3 = self.down3(self.pool2(x2))

        # Bottleneck
        b = self.bridge(self.pool3(x3))

        # Decoder
        d3 = self.up3(b)
        d3 = self.conv3(torch.cat([d3, x3], dim=1))

        d2 = self.up2(d3)
        d2 = self.conv2(torch.cat([d2, x2], dim=1))

        d1 = self.up1(d2)
        d1 = self.conv1(torch.cat([d1, x1], dim=1))

        return self.out_conv(d1)
