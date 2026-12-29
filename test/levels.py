#!/usr/bin/env python3
"""Check that near-lossless encoding returns the same brightness levels."""
import sys
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "train"))
import video

ramp = np.tile(np.arange(256, dtype=np.uint8), (64, 1))
failed = False
for codec in video.CODECS:
    got = video.through_codec([Image.fromarray(ramp)] * 4, codec, 1).astype(int)
    err = np.abs(got - ramp.astype(int)).mean()
    print(f"{codec}: mean level error {err:.2f}")
    failed |= err > 1.0
sys.exit(int(failed))
