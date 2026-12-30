#!/usr/bin/env python3
"""Compare bicubic with trained weights on held-out clips, per codec setting.
    evaluate.py --models models [other_models] --test frames/test-bbb"""
import argparse, sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).parent))
import video
from model import SIZES, TRIALS, Net

SETTINGS = {"clean": None, "H.264 CRF 23": ("h264", 23), "H.264 CRF 28": ("h264", 28),
            "HEVC CRF 28": ("hevc", 28)}


def psnr(a, b):
    a = (a.clamp(0, 1) * 255).round() / 255
    return (-10 * torch.log10(((a - b) ** 2).mean())).item()


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", type=Path, nargs="+", required=True)
    ap.add_argument("--test", type=Path, nargs="+", required=True)
    ap.add_argument("--fsr", type=Path, help="checkout of GPUOpen-Effects/FidelityFX-FSR")
    a = ap.parse_args()
    fsr = None
    if a.fsr:
        import fsr1
        fsr = fsr1.FSR1(a.fsr)
    nets = {}
    for d in a.models:
        for path in sorted(d.glob("*.pt")):
            size = path.stem if path.stem in {**SIZES, **TRIALS} else "quality"  # detail.pt
            net = Net(size)
            net.load_state_dict(torch.load(path, weights_only=True))
            nets[f"{d.name}/{path.stem}"] = net
    for folder in a.test:
        for label, setting in SETTINGS.items():
            fsr_names = ["FSR1 EASU", "FSR1 EASU+RCAS"] if fsr else []
            scores = {n: [] for n in ["bicubic", *fsr_names, *nets]}
            for lr, hr in video.decoded_pairs(folder, lambda _: setting):
                x, t = torch.from_numpy(lr)[None, None], torch.from_numpy(hr)[None, None]
                base = torch.nn.functional.interpolate(x, scale_factor=2, mode="bicubic",
                                                       align_corners=False)
                scores["bicubic"].append(psnr(base, t))
                if fsr:
                    for n, y in zip(fsr_names, fsr(lr)):
                        scores[n].append(psnr(torch.from_numpy(y)[None, None], t))
                for n, net in nets.items():
                    scores[n].append(psnr(net(x), t))
            print(f"{folder.name} | {label} | " +
                  " | ".join(f"{n} {np.mean(v):.2f}" for n, v in scores.items()), flush=True)


if __name__ == "__main__":
    main()
