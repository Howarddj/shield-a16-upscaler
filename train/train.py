#!/usr/bin/env python3
"""Train one model size and save its weights: train.py fast|quality"""
import argparse, random, sys, time
from pathlib import Path
import numpy as np
import torch
from PIL import Image
sys.path.insert(0, str(Path(__file__).parent))
import data
from model import SIZES, Net

ROOT = Path(__file__).resolve().parent.parent


def pairs(images):
    out = []
    rng = random.Random(1)
    for hr in images:
        hr = hr.crop((0, 0, hr.width & ~1, hr.height & ~1))
        for q in (None, None, rng.randint(70, 95), rng.randint(55, 80)):
            out.append((torch.from_numpy(data.to_array(data.degrade(hr, q))),
                        torch.from_numpy(data.to_array(hr))))
    return out


def batch(ps, n=16, s=32):
    xs, ys = [], []
    for lr, hr in random.choices(ps, k=n):
        y, x = random.randrange(lr.shape[0] - s + 1), random.randrange(lr.shape[1] - s + 1)
        a, b = lr[y:y+s, x:x+s], hr[2*y:2*(y+s), 2*x:2*(x+s)]
        k = random.randrange(4)
        a, b = torch.rot90(a, k), torch.rot90(b, k)
        if random.random() < .5:
            a, b = a.flip(1), b.flip(1)
        xs.append(a); ys.append(b)
    return torch.stack(xs)[:, None], torch.stack(ys)[:, None]


def psnr(a, b):
    a = (a.clamp(0, 1) * 255).round() / 255
    return (-10 * torch.log10(((a - b) ** 2).mean())).item()


@torch.no_grad()
def evaluate(net, quality):
    base, ours = [], []
    for hr in data.bundled(data.TEST):
        hr = hr.crop((0, 0, hr.width & ~1, hr.height & ~1))
        lr = torch.from_numpy(data.to_array(data.degrade(hr, quality)))[None, None]
        t = torch.from_numpy(data.to_array(hr))[None, None]
        b = torch.nn.functional.interpolate(lr, scale_factor=2, mode="bicubic", align_corners=False)
        base.append(psnr(b, t)); ours.append(psnr(net(lr), t))
    return float(np.mean(base)), float(np.mean(ours))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("size", choices=SIZES)
    ap.add_argument("--images", type=Path, help="folder of your own HD frames")
    ap.add_argument("--steps", type=int, default=20000)
    a = ap.parse_args()
    random.seed(0); torch.manual_seed(0)
    imgs = data.bundled(data.TRAIN) + [data.drawn(i) for i in range(12)]
    if a.images:
        imgs += [data.load(p) for p in sorted(a.images.iterdir())
                 if p.suffix.lower() in (".png", ".jpg", ".jpeg")]
    ps = pairs(imgs)
    net = Net(a.size)
    opt = torch.optim.Adam(net.parameters(), 3e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps, 1e-5)
    t0 = time.time()
    for step in range(1, a.steps + 1):
        x, y = batch(ps)
        loss = torch.sqrt((net(x) - y) ** 2 + 1e-6).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        if step % 2000 == 0:
            print(step, f"loss {loss.item():.5f} {time.time()-t0:.0f}s", flush=True)
    for q in (None, 80):
        b, o = evaluate(net, q)
        print(f"{a.size} jpeg={q}: bicubic {b:.2f} dB, model {o:.2f} dB")
    torch.save(net.state_dict(), ROOT / "models" / f"{a.size}.pt")


if __name__ == "__main__":
    main()
