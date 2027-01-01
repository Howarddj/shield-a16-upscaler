#!/usr/bin/env python3
"""Fine-tune a trained model to favour visible detail over pixel accuracy.
    sharpen.py quality --init base.pt --out sharp.pt --usm 1.0 --images DIR..."""
import argparse, random, sys, time
from pathlib import Path
import torch
import torch.nn.functional as F
import torchvision
sys.path.insert(0, str(Path(__file__).parent))
import data
import train
from model import Net


class Perceptual(torch.nn.Module):
    """L1 distance between VGG16 feature maps (ImageNet weights)."""
    def __init__(self):
        super().__init__()
        vgg = torchvision.models.vgg16(weights="IMAGENET1K_V1").features[:16].eval()
        self.parts = torch.nn.ModuleList([vgg[:4], vgg[4:9], vgg[9:16]])
        self.requires_grad_(False)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406])[None, :, None, None])
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225])[None, :, None, None])

    def forward(self, a, b):
        a, b = ((v.expand(-1, 3, -1, -1) - self.mean) / self.std for v in (a, b))
        total = 0
        for part in self.parts:
            a, b = part(a), part(b)
            total = total + F.l1_loss(a, b)
        return total


def unsharp(x, amount):
    """Sharpen the target a little, so the model learns crisper edges."""
    k = torch.tensor([1.0, 2.0, 1.0], device=x.device) / 4
    blur = F.conv2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), torch.outer(k, k)[None, None])
    return (x + amount * (x - blur)).clamp(0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("size")
    ap.add_argument("--init", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--images", type=Path, nargs="+", required=True)
    ap.add_argument("--usm", type=float, default=0.0, help="target sharpening amount")
    ap.add_argument("--pixel", type=float, default=10.0, help="weight of the pixel loss")
    ap.add_argument("--steps", type=int, default=5000)
    a = ap.parse_args()
    random.seed(0); torch.manual_seed(0)
    pairs = train.video_pairs(a.images) + train.pairs(data.bundled(data.TRAIN))
    net = Net(a.size)
    net.load_state_dict(torch.load(a.init, weights_only=True))
    perceptual = Perceptual()
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps, 1e-5)
    t0 = time.time()
    for step in range(1, a.steps + 1):
        x, y = train.batch(pairs, n=8)
        y = unsharp(y, a.usm)
        out = net(x)
        loss = a.pixel * F.l1_loss(out, y) + perceptual(out, y)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if step % 500 == 0:
            print(step, f"loss {loss.item():.4f} {time.time()-t0:.0f}s", flush=True)
            torch.save(net.state_dict(), a.out)


if __name__ == "__main__":
    main()
