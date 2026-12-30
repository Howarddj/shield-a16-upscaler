#!/usr/bin/env python3
"""Fine-tune a trained model with an adversarial loss, so it draws more texture.
    gan.py quality --init models/quality.pt --out detail.pt --images DIR..."""
import argparse, random, sys, time
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import spectral_norm
sys.path.insert(0, str(Path(__file__).parent))
import data
import train
from model import Net
from sharpen import Perceptual, unsharp


def discriminator():
    """Small patch judge: does this crop look like a real frame?"""
    def conv(a, b, stride):
        return [spectral_norm(nn.Conv2d(a, b, 3, stride, 1)), nn.LeakyReLU(0.2)]
    return nn.Sequential(*conv(1, 32, 1), *conv(32, 64, 2), *conv(64, 64, 2),
                         *conv(64, 128, 2), spectral_norm(nn.Conv2d(128, 1, 3, 1, 1)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("size")
    ap.add_argument("--init", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--images", type=Path, nargs="+", required=True)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--adv", type=float, default=0.1, help="weight of the adversarial loss")
    a = ap.parse_args()
    random.seed(0); torch.manual_seed(0)
    pairs = train.video_pairs(a.images) + train.pairs(data.bundled(data.TRAIN))
    net = Net(a.size)
    net.load_state_dict(torch.load(a.init, weights_only=True))
    judge, perceptual = discriminator(), Perceptual()
    opt_g = torch.optim.Adam(net.parameters(), 4e-4, betas=(0.5, 0.99))
    opt_d = torch.optim.Adam(judge.parameters(), 2e-4, betas=(0.5, 0.99))
    t0 = time.time()
    for step in range(1, a.steps + 1):
        x, y = train.batch(pairs, n=8)
        y = unsharp(y, 0.5)
        out = net(x)

        opt_d.zero_grad()
        loss_d = (F.relu(1 - judge(y - 0.5)).mean() + F.relu(1 + judge(out.detach() - 0.5)).mean())
        loss_d.backward(); opt_d.step()

        judge.requires_grad_(False)
        loss = 10 * F.l1_loss(out, y) + perceptual(out, y)
        if step > 500:  # let the judge learn something first
            loss = loss - a.adv * judge(out - 0.5).mean()
        opt_g.zero_grad(); loss.backward(); opt_g.step()
        judge.requires_grad_(True)
        if step % 500 == 0:
            print(step, f"g {loss.item():.4f} d {loss_d.item():.4f} {time.time()-t0:.0f}s", flush=True)
            torch.save(net.state_dict(), a.out)


if __name__ == "__main__":
    main()
