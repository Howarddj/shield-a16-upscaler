"""Tiny 2x luma super-resolution network: bicubic base plus a learned residual."""
import torch.nn as nn
import torch.nn.functional as F

SIZES = {"fast": (4, 3), "quality": (8, 3), "sharp": (8, 3)}  # (channels, middle layers), exported
TRIALS = {"deep": (8, 6), "large": (16, 4)}  # bigger, for comparison only


class Net(nn.Module):
    def __init__(self, size):
        super().__init__()
        c, n = {**SIZES, **TRIALS}[size]
        chans = [1] + [c] * (n + 1) + [4]
        self.convs = nn.ModuleList(
            nn.Conv2d(a, b, 3, padding=1, padding_mode="replicate")
            for a, b in zip(chans, chans[1:]))
        nn.init.zeros_(self.convs[-1].weight)  # start out as plain bicubic
        nn.init.zeros_(self.convs[-1].bias)

    def forward(self, x):
        y = x - 0.5
        for conv in self.convs[:-1]:
            y = F.leaky_relu(conv(y), 0.1)
        base = F.interpolate(x, scale_factor=2, mode="bicubic", align_corners=False)
        return base + F.pixel_shuffle(self.convs[-1](y), 2)
