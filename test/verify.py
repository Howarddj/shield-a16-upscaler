#!/usr/bin/env python3
"""Check that the GLSL passes produce the same picture as the PyTorch model."""
import os, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train"))
from model import LEVELS, SIZES, load

torch.manual_seed(1)
env = {**os.environ, "EGL_PLATFORM": "surfaceless"}
failed = False
def run(size, x, *extra):
    with tempfile.TemporaryDirectory() as d:
        x.numpy().astype("float32").tofile(f"{d}/in")
        subprocess.run([str(ROOT / "upscaler"), str(ROOT / "shaders" / size), "67", "45",
                        "--image", f"{d}/in", f"{d}/out", *extra], check=True, env=env,
                       stderr=subprocess.DEVNULL)
        return np.fromfile(f"{d}/out", "float32")


def check(label, got, want):
    global failed
    err = np.abs(got.reshape(want.shape) - want).max() * 255
    print(f"{label}: largest difference {err:.3f} of 255 levels")
    failed |= bool(not err < 1.0)


x = torch.rand(1, 1, 45, 67)  # odd size, so edges and partial work groups are covered
for size in [*SIZES, *LEVELS]:
    with torch.no_grad():
        want = load(size, ROOT / "models")(x)
    check(size, run(size, x), want[0, 0].numpy())

# demo split: left half plain bicubic, right half upscaled, one white divider
bic = F.interpolate(x, scale_factor=2, mode="bicubic", align_corners=False)
demo = run("high", x, "--split", "0.5").reshape(90, 134)
check("demo left", demo[:, :66], bic[0, 0].numpy()[:, :66])
check("demo right", demo[:, 68:], want[0, 0].numpy()[:, 68:])

# any output size: 2x network, then a bicubic resize
for w, h in ((200, 135), (100, 68)):
    target = F.interpolate(want, size=(h, w), mode="bicubic", align_corners=False)
    check(f"to {w}x{h}", run("high", x, "--to", f"{w}x{h}"), target[0, 0].numpy())
sys.exit(int(failed))
