#!/usr/bin/env python3
r"""
dilated_stack.py - the compact network of the receptive-field series: a dilated convolutional stack without
downsampling, whose receptive field is set by its maximum dilation.

A 3x3 stem, then BLOCKS single 3x3 dilated convolutions of CHANNELS channels, each with GroupNorm(8) and
ReLU, then a 1x1 convolution and a sigmoid; the output has the input's size. schedule() cycles the
dilations 1, 2, 4, ... up to the maximum across the blocks, so every cycle holds a dilation-1 layer, and the
receptive field is 1 + 2 + 2 x the sum of the schedule. The parameter count does not depend on the maximum
dilation. build_dilated() gives train_rung its model_fn.
Run directly, it builds each network of DILATIONS, runs one forward pass on 512 x 512 zeros, and prints the
schedule, receptive field and parameter count, and whether the count is the same for all.
Run:  python src/dilated_stack.py     # self-check: build each dilation, forward, report params and RF
"""

import torch
import torch.nn as nn

CHANNELS = 32                 # every layer is full size (no downsampling), so memory bounds the width
BLOCKS = 8
DILATIONS = [1, 4, 16, 64]


def schedule(max_dilation, blocks=BLOCKS):
    """Cycle [1, 2, 4, ..., max_dilation] across the blocks. The dilation-1 entry in each cycle is what
    prevents gridding."""
    cycle, d = [], 1
    while d <= max_dilation:
        cycle.append(d); d *= 2
    return [cycle[i % len(cycle)] for i in range(blocks)]


class DilatedStack(nn.Module):
    """Dilated convolutions without downsampling; the parameter count does not depend on max_dilation."""

    def __init__(self, max_dilation=1, blocks=BLOCKS, ch=CHANNELS, in_ch=1, out_ch=1):
        super().__init__()
        self.dilations = schedule(max_dilation, blocks)
        self.max_dilation = max_dilation
        self.receptive_field = 1 + 2 * 1 + 2 * sum(self.dilations)

        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, ch, 3, padding=1),
            nn.GroupNorm(8, ch),
            nn.ReLU(inplace=True),
        )
        body = []
        for d in self.dilations:
            body += [nn.Conv2d(ch, ch, 3, padding=d, dilation=d),
                     nn.GroupNorm(8, ch),
                     nn.ReLU(inplace=True)]
        self.body = nn.Sequential(*body)
        self.head = nn.Sequential(nn.Conv2d(ch, out_ch, 1), nn.Sigmoid())

    def forward(self, x):
        return self.head(self.body(self.stem(x)))


def build_dilated(max_dilation):
    """A function of no arguments that builds the network, for train_rung's model_fn."""
    def make():
        return DilatedStack(max_dilation=max_dilation)
    return make


def param_count(net):
    return sum(p.numel() for p in net.parameters())


def _self_check():
    print("DILATED STACK SELF-CHECK - builds nothing persistent, trains nothing\n")
    print(f"  channels {CHANNELS}, blocks {BLOCKS}, no downsampling\n")
    print(f"  {'max_dil':>8} {'schedule':38} {'RF (px)':>8} {'params':>9}   forward")
    base = None
    for D in DILATIONS:
        net = DilatedStack(max_dilation=D).eval()
        n = param_count(net)
        base = n if base is None else base
        with torch.no_grad():
            y = net(torch.zeros(2, 1, 512, 512))
        ok = tuple(y.shape) == (2, 1, 512, 512)
        print(f"  {D:>8} {str(net.dilations):38} {net.receptive_field:>8} {n:>9,}   "
              f"{tuple(y.shape)} {'OK' if ok else 'SHAPE MISMATCH'}")
        if n != base:
            print("    -> PARAMETER COUNT DIFFERS ACROSS THE SERIES; the comparison would be confounded")
    print(f"\n  parameter count identical across all dilations: "
          f"{len({param_count(DilatedStack(max_dilation=D)) for D in DILATIONS}) == 1}")
    try:
        from model import UNet
        u = sum(p.numel() for p in UNet(base=32).parameters())
        print(f"  reference: our UNet(base=32) {u:,}; ridge 14 hand-designed features")
        print("  the series is far smaller than the U-Net BY DESIGN - the comparison is WITHIN the series,")
        print("  where capacity is constant and only receptive field moves.")
    except Exception as e:
        print(f"  (UNet reference unavailable: {type(e).__name__})")


if __name__ == "__main__":
    _self_check()
