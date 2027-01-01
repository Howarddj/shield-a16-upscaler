#!/usr/bin/env python3
"""Train one model size and save its weights: train.py fast|quality"""
import argparse, random, sys, time
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).parent))
import data
import video
from model import SIZES, TRIALS, Net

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


def video_pairs(folders, crops=3, size=256):
    """Random crops from codec damaged video frames, so memory stays small."""
    out, rng = [], random.Random(2)
    for folder in folders:
        for lr, full in video.decoded_pairs(folder, video.mixed()):
            kept = 0
            for _ in range(crops * 4):
                y = rng.randrange(lr.shape[0] - size // 2 + 1)
                x = rng.randrange(lr.shape[1] - size // 2 + 1)
                b = full[2*y:2*y+size, 2*x:2*x+size]
                if b.std() < 0.03:  # flat or black: nothing to learn
                    continue
                out.append((torch.from_numpy(lr[y:y+size//2, x:x+size//2].copy()),
                            torch.from_numpy(b.copy())))
                kept += 1
                if kept == crops:
                    break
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("size", choices=["fast", "quality", *TRIALS])
    ap.add_argument("--images", type=Path, nargs="+", default=[], help="folders of 8-frame clips of HD video")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--out", type=Path, help="weights file, default models/SIZE.pt")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    random.seed(0); torch.manual_seed(0)
    imgs = data.bundled(data.TRAIN) + [data.drawn(i) for i in range(12)]
    ps = pairs(imgs)
    if a.images:
        crops = video_pairs(a.images)
        print(len(crops), "video crops", flush=True)
        ps = crops + ps
    net = Net(a.size)
    if a.size == "big":  # PyTorch's default start leaves a net this deep stuck at bicubic
        for c in net.convs[:-1]:
            torch.nn.init.kaiming_normal_(c.weight, a=0.1, nonlinearity="leaky_relu")
            torch.nn.init.zeros_(c.bias)
    net.to(a.device)
    opt = torch.optim.Adam(net.parameters(), 2e-3 if a.size == "big" else 3e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps, 1e-5)
    t0 = time.time()
    for step in range(1, a.steps + 1):
        x, y = (v.to(a.device) for v in batch(ps))
        loss = torch.sqrt((net(x) - y) ** 2 + 1e-6).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        if step % 2000 == 0:
            print(step, f"loss {loss.item():.5f} {time.time()-t0:.0f}s", flush=True)
    torch.save(net.cpu().state_dict(), a.out or ROOT / "models" / f"{a.size}.pt")


if __name__ == "__main__":
    main()
