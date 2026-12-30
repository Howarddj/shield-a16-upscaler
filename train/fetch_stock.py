#!/usr/bin/env python3
"""Fetch the camera footage listed in FOOTAGE.tsv and keep two 8-frame clips of each:
    fetch_stock.py [OUT]     (writes OUT/train and OUT/test, default frames/stock)"""
import json, subprocess, sys, tempfile, urllib.parse, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
AGENT = "shield-a16-upscaler (github.com/Howarddj/shield-a16-upscaler)"


def get(url):
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": AGENT}), timeout=600)


def main():
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "frames/stock")
    for row in (ROOT / "FOOTAGE.tsv").read_text().splitlines()[1:]:
        split, ident = row.split("\t")[:2]
        folder = out / split / ident[:60]
        if folder.is_dir() and len(list(folder.glob("*.png"))) in (8, 16):
            continue
        try:
            files = json.load(get("https://archive.org/metadata/" + urllib.parse.quote(ident)))["files"]
            hd = [f for f in files if f.get("width") == "1920" and f.get("height") in ("1080", "1088")
                  and f["name"].lower().endswith((".mp4", ".mov"))]
            name = min(hd, key=lambda f: int(f["size"]))["name"]
            with tempfile.TemporaryDirectory() as tmp:
                video = Path(tmp) / "video"
                with get(f"https://archive.org/download/{urllib.parse.quote(ident)}/{urllib.parse.quote(name)}") as r, \
                        video.open("wb") as f:
                    while block := r.read(1 << 20):
                        f.write(block)
                seconds = float(subprocess.check_output(
                    ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", video]))
                folder.mkdir(parents=True, exist_ok=True)
                for clip, at in enumerate((0.3, 0.7)):
                    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-ss", str(seconds * at),
                                    "-i", video, "-frames:v", "8", "-vf", "format=gray",
                                    folder / f"c{clip}_%02d.png"], check=True)
                    frames = list(folder.glob(f"c{clip}_*.png"))
                    if len(frames) != 8:  # too short: drop the partial clip
                        for p in frames:
                            p.unlink()
            print(split, ident, flush=True)
        except Exception as e:  # one missing item should not stop the rest
            print("failed", ident, e, flush=True)


if __name__ == "__main__":
    main()
