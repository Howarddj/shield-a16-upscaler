"""Low resolution frames as a player would see them: clips are downscaled,
encoded with a real video codec, and decoded again."""
import random, subprocess, tempfile
import numpy as np
from PIL import Image
import data

CLIP = 8          # consecutive frames per clip, as fetched by fetch_frames.sh
KEEP = (2, 5, 7)  # frames used from each clip, mostly predicted ones
CODECS = {"h264": ("libx264", "h264"), "hevc": ("libx265", "hevc")}


def clips(folder):
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
    if len(files) % CLIP:
        raise SystemExit(f"{folder}: frame count must be a multiple of {CLIP}")
    for i in range(0, len(files), CLIP):
        yield [data.load(p) for p in files[i:i + CLIP]]


def through_codec(lrs, codec, crf):
    """Encode grey frames and return the decoded ones as uint8 arrays."""
    w, h = lrs[0].size
    encoder, container = CODECS[codec]
    raw = b"".join(im.tobytes() for im in lrs)
    base = ["ffmpeg", "-nostdin", "-loglevel", "error", "-y"]
    with tempfile.TemporaryDirectory() as d:
        stream = f"{d}/clip.{container}"
        enc = base[:1] + base[2:] + ["-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{w}x{h}",
                                     "-r", "24", "-i", "pipe:",
                                     # store as ordinary limited range 4:2:0, like a real stream
                                     "-vf", "scale=in_range=full:out_range=limited,format=yuv420p",
                                     "-c:v", encoder, "-crf", str(crf), "-color_range", "tv"]
        if codec == "hevc":
            enc += ["-x265-params", "log-level=error"]
        subprocess.run(enc + [stream], input=raw, check=True)
        out = subprocess.run(base + ["-i", stream, "-vf", "scale=in_range=limited:out_range=full,format=gray",
                                     "-f", "rawvideo", "-pix_fmt", "gray", "pipe:"],
                             capture_output=True, check=True).stdout
    frames = np.frombuffer(out, np.uint8).reshape(-1, h, w)
    assert len(frames) == len(lrs), "codec dropped frames"
    return frames


def decoded_pairs(folder, setting):
    """Yield (low, full) float arrays. setting(i) gives (codec, crf), or None for clean."""
    for i, clip in enumerate(clips(folder)):
        clip = [im.crop((0, 0, im.width & ~3, im.height & ~3)) for im in clip]
        lrs = [data.degrade(im) for im in clip]
        s = setting(i)
        got = through_codec(lrs, *s) if s else [np.asarray(im) for im in lrs]
        for k in KEEP:
            yield got[k].astype(np.float32) / 255.0, data.to_array(clip[k])


def mixed(rng=random.Random(3)):
    """Training mix: mostly H.264 and HEVC at varied quality, some clean."""
    def setting(_):
        if rng.random() < 0.2:
            return None
        codec = rng.choice(list(CODECS))
        return codec, rng.randint(18, 32) if codec == "h264" else rng.randint(20, 34)
    return setting
