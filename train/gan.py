#!/usr/bin/env python3
"""Fine-tune a trained model with an adversarial loss, so it draws more texture.
    gan.py quality --init models/quality.pt --out detail.pt --images DIR..."""
import argparse, copy, random, sys, time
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


class UNetJudge(nn.Module):
    """Judges every pixel, not just patches (the discriminator design Real-ESRGAN uses)."""
    def __init__(self, c=32):
        super().__init__()
        self.first = nn.Conv2d(1, c, 3, 1, 1)
        self.down = nn.ModuleList(spectral_norm(nn.Conv2d(c * m, c * m * 2, 4, 2, 1, bias=False))
                                  for m in (1, 2, 4))
        self.up = nn.ModuleList(spectral_norm(nn.Conv2d(c * m * 2, c * m, 3, 1, 1, bias=False))
                                for m in (4, 2, 1))
        self.tail = nn.Sequential(spectral_norm(nn.Conv2d(c, c, 3, 1, 1)), nn.LeakyReLU(0.2),
                                  nn.Conv2d(c, 1, 3, 1, 1))

    def forward(self, x):
        a = F.leaky_relu(self.first(x), 0.2)
        skips = [a]
        for down in self.down:
            a = F.leaky_relu(down(a), 0.2)
            skips.append(a)
        for up, skip in zip(self.up, skips[-2::-1]):
            a = F.interpolate(a, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            a = F.leaky_relu(up(a), 0.2) + skip
        return self.tail(a)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("size")
    ap.add_argument("--init", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--images", type=Path, nargs="+", required=True)
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--adv", type=float, default=0.1, help="weight of the adversarial loss")
    ap.add_argument("--l1", type=float, default=10.0, help="weight of the pixel loss")
    ap.add_argument("--usm", type=float, default=0.5, help="target sharpening amount")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    random.seed(0); torch.manual_seed(0)
    pairs = train.video_pairs(a.images) + train.pairs(data.bundled(data.TRAIN))
    net = Net(a.size)
    net.load_state_dict(torch.load(a.init, weights_only=True))
    net.to(a.device)
    average = copy.deepcopy(net)  # running average of the weights, which is what gets saved
    judge, perceptual = UNetJudge().to(a.device), Perceptual().to(a.device)
    bce = F.binary_cross_entropy_with_logits
    opt_g = torch.optim.Adam(net.parameters(), 4e-4, betas=(0.5, 0.99))
    opt_d = torch.optim.Adam(judge.parameters(), 2e-4, betas=(0.5, 0.99))
    t0 = time.time()
    for step in range(1, a.steps + 1):
        x, y = (v.to(a.device) for v in train.batch(pairs, n=8))
        y = unsharp(y, a.usm)
        out = net(x)

        opt_d.zero_grad()
        real, fake = judge(y - 0.5), judge(out.detach() - 0.5)
        loss_d = bce(real, torch.ones_like(real)) + bce(fake, torch.zeros_like(fake))
        loss_d.backward(); opt_d.step()

        judge.requires_grad_(False)
        loss = a.l1 * F.l1_loss(out, y) + perceptual(out, y)
        if step > 500:  # let the judge learn something first
            verdict = judge(out - 0.5)
            loss = loss + a.adv * bce(verdict, torch.ones_like(verdict))
        opt_g.zero_grad(); loss.backward(); opt_g.step()
        judge.requires_grad_(True)
        with torch.no_grad():
            for avg, new in zip(average.parameters(), net.parameters()):
                avg.lerp_(new, max(0.001, 1 / step))
        if step % 500 == 0 or step == a.steps:
            spent = time.time() - t0
            print(f"step {step}/{a.steps}  g {loss.item():.4f}  d {loss_d.item():.4f}  "
                  f"{spent/60:.0f} min gone, about {spent/step*(a.steps-step)/60:.0f} min left", flush=True)
            torch.save({k: v.cpu() for k, v in average.state_dict().items()}, a.out)


if __name__ == "__main__":
    main()
