"""Tiny 2x luma super-resolution network: bicubic base plus a learned residual."""
import torch
import torch.nn as nn
import torch.nn.functional as F

SIZES = {"fast": (4, 3), "quality": (8, 3), "sharp": (8, 3)}  # (channels, middle layers), exported
TRIALS = {"deep": (8, 6), "large": (16, 4), "big": (8, 8)}  # bigger, for comparison only


# Detail levels: a mix of the "quality" weights and the adversarially trained ones,
# so every level costs the same to run.
LEVELS = {"low": 1 / 3, "medium": 2 / 3, "high": 1.0}


def load(name, folder):
    """A trained network by size or detail level name."""
    def state(n):
        return torch.load(folder / f"{n}.pt", weights_only=True)
    if name in LEVELS:
        a, b, k = state("quality"), state("detail"), LEVELS[name]
        net = Net("quality")
        net.load_state_dict({key: a[key] + k * (b[key] - a[key]) for key in a})
    else:
        net = Net(name)
        net.load_state_dict(state(name))
    return net.eval()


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
