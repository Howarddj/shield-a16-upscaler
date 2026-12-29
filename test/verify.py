#!/usr/bin/env python3
"""Check that the GLSL passes produce the same picture as the PyTorch model."""
import os, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train"))
from model import SIZES, Net

torch.manual_seed(1)
env = {**os.environ, "EGL_PLATFORM": "surfaceless"}
failed = False
for size in SIZES:
    net = Net(size)
    net.load_state_dict(torch.load(ROOT / "models" / f"{size}.pt", weights_only=True))
    x = torch.rand(1, 1, 45, 67)  # odd size, so edges and partial work groups are covered
    with torch.no_grad():
        want = net(x)[0, 0].numpy()
    with tempfile.TemporaryDirectory() as d:
        x.numpy().astype("float32").tofile(f"{d}/in")
        subprocess.run([str(ROOT / "upscaler"), str(ROOT / "shaders" / size), "67", "45",
                        "--image", f"{d}/in", f"{d}/out"], check=True, env=env)
        got = np.fromfile(f"{d}/out", "float32").reshape(want.shape)
    err = np.abs(got - want).max() * 255
    print(f"{size}: largest difference {err:.3f} of 255 levels")
    failed |= not err < 1.0
sys.exit(failed)
