#!/usr/bin/env python3
"""Score trained detail models on footage kept out of training:
    compare.py FRAMES RESULTS_DIR [ANIME4K_DIR]
Writes RESULTS_DIR/results.md. LPIPS: lower is closer to the original."""
import subprocess, sys, warnings
from pathlib import Path
import numpy as np
import torch

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train"))
import model, video

FRAMES, RESULTS = Path(sys.argv[1]), Path(sys.argv[2])
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SETTINGS = {"clean": None, "H.264 CRF 23": ("h264", 23), "HEVC CRF 28": ("hevc", 28)}


def lpips_metric():
    # lpips ships its weights in PyTorch's old pickle format, which newer torch.load refuses by
    # default. lpips is pinned to 0.1.4, whose alex.pth was checked: it holds only tensors.
    real = torch.load
    def load(path, *a, **k):
        if str(path).endswith("alex.pth"):
            k["weights_only"] = False
        return real(path, *a, **k)
    torch.load = load
    import lpips
    metric = lpips.LPIPS(net="alex", verbose=False).to(DEVICE)
    torch.load = real
    return metric


def ours(path, size):
    net = model.Net(size)
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    net.to(DEVICE)
    return lambda lr: net(torch.from_numpy(lr)[None, None].to(DEVICE))


def anime4k(shader):
    def run(lr):
        h, w = lr.shape
        out = subprocess.run(
            ["ffmpeg", "-loglevel", "error", "-init_hw_device", "vulkan=vk", "-filter_hw_device", "vk",
             "-f", "rawvideo", "-pix_fmt", "gray", "-color_range", "pc", "-s", f"{w}x{h}", "-i", "pipe:",
             "-vf", f"format=gray,libplacebo=w={2*w}:h={2*h}:custom_shader_path={shader}:format=gray:dithering=none",
             "-color_range", "pc", "-f", "rawvideo", "-pix_fmt", "gray", "pipe:"],
            input=(lr * 255).round().astype(np.uint8).tobytes(), capture_output=True, check=True).stdout
        y = np.frombuffer(out, np.uint8).reshape(2 * h, 2 * w).astype(np.float32) / 255
        return torch.from_numpy(y)[None, None].to(DEVICE)
    return run


def main():
    methods = {"shipped high": ours(ROOT / "models" / "detail.pt", "quality")}
    for path in sorted(RESULTS.glob("*.pt")):
        if path.stem != "big-base":
            methods[path.stem] = ours(path, "big" if path.stem.startswith("big") else "quality")
    if len(sys.argv) > 3:
        shader = Path(sys.argv[3]) / "glsl/Upscale/Anime4K_Upscale_GAN_x2_S.glsl"
        try:
            run = anime4k(shader)
            run(np.zeros((64, 64), np.float32))
            methods["Anime4K GAN S"] = run
        except Exception as e:
            print("Anime4K not measured (ffmpeg libplacebo/Vulkan did not run):", e)

    metric = lpips_metric()
    stock = sorted(p for p in (FRAMES / "stock" / "test").glob("*") if len(list(p.glob("*.png"))) in (8, 16))
    sets = {"camera": stock, "Big Buck Bunny": [FRAMES / "test-bbb"], "Tears of Steel": [FRAMES / "test-tos"]}
    lines = ["LPIPS / PSNR dB on footage kept out of training. Lower LPIPS is better.", "",
             "| test | " + " | ".join(methods) + " |", "|---|" + "---|" * len(methods)]
    with torch.no_grad():
        for group, folders in sets.items():
            for label, setting in SETTINGS.items():
                scores = {name: [] for name in methods}
                for folder in folders:
                    for i, (lr, hr) in enumerate(video.decoded_pairs(folder, lambda _: setting)):
                        if i % 3 != 1 or hr.std() < 0.02:  # one frame per clip, skip blank ones
                            continue
                        target = torch.from_numpy(hr)[None, None].to(DEVICE)
                        h, w = hr.shape
                        crop = lambda v: v[..., h//2-270:h//2+270, w//2-480:w//2+480].expand(-1, 3, -1, -1) * 2 - 1
                        for name, run in methods.items():
                            y = (run(lr).clamp(0, 1) * 255).round() / 255
                            psnr = (-10 * torch.log10(((y - target) ** 2).mean())).item()
                            scores[name].append((metric(crop(y), crop(target)).item(), psnr))
                cells = ["{:.3f} / {:.2f}".format(*np.mean(v, axis=0)) for v in scores.values()]
                lines.append(f"| {group}, {label} | " + " | ".join(cells) + " |")
                print(lines[-1], flush=True)
    (RESULTS / "results.md").write_text("\n".join(lines) + "\n")
    print("written", RESULTS / "results.md")


if __name__ == "__main__":
    main()
