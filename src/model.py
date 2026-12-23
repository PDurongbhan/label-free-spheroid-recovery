#!/usr/bin/env python3
"""
model.py - a compact U-Net for single-channel image-to-image regression.

    brightfield (1 x H x W)  ->  predicted fluorescence (1 x H x W)

The encoder compresses the image while doubling channels, the decoder rebuilds full resolution, and skip
connections carry each encoder feature map across to the matching decoder level so spatial detail is not
lost in the bottleneck. The output is a value at every pixel, not a single label.

Two choices are not arbitrary. GroupNorm rather than
BatchNorm, because batch statistics are unreliable at this batch size and with this many images. A sigmoid
output head, because the targets are min-max normalised to [0, 1] and the prediction must share that range.
"""

import torch
import torch.nn as nn


def conv_block(cin, cout):
    """Two 3x3 convolutions, each followed by GroupNorm and ReLU. Padding keeps H, W."""
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1),
        nn.GroupNorm(8, cout),
        nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1),
        nn.GroupNorm(8, cout),
        nn.ReLU(inplace=True),
    )


class UNet(nn.Module):
    def __init__(self, base=32, depth=4, in_ch=1, out_ch=1):
        super().__init__()
        chs = [base * (2 ** i) for i in range(depth)]

        self.enc = nn.ModuleList()
        prev = in_ch
        for c in chs:
            self.enc.append(conv_block(prev, c))
            prev = c
        self.pool = nn.MaxPool2d(2)

        self.bottleneck = conv_block(chs[-1], chs[-1] * 2)

        self.up = nn.ModuleList()
        self.dec = nn.ModuleList()
        prev = chs[-1] * 2
        for c in reversed(chs):
            self.up.append(nn.ConvTranspose2d(prev, c, 2, stride=2))
            self.dec.append(conv_block(c * 2, c))          # the upsampled map and its skip, concatenated
            prev = c

        self.head = nn.Conv2d(chs[0], out_ch, 1)

    def forward(self, x):
        skips = []
        for enc in self.enc:
            x = enc(x)
            skips.append(x)
            x = self.pool(x)
        x = self.bottleneck(x)
        for up, dec, skip in zip(self.up, self.dec, reversed(skips)):
            x = up(x)
            x = torch.cat([x, skip], dim=1)
            x = dec(x)
        return torch.sigmoid(self.head(x))


if __name__ == "__main__":
    net = UNet()
    n = sum(p.numel() for p in net.parameters())
    y = net(torch.zeros(2, 1, 256, 256))
    print(f"UNet params: {n/1e6:.2f}M   output shape: {tuple(y.shape)}")
