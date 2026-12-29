"""Training pairs from the sample images shipped with scikit-image, plus drawn
text and line art. Pass --images DIR to train.py to use your own frames."""
import io, random
from pathlib import Path
import numpy as np
import skimage.data
from PIL import Image, ImageDraw, ImageFont

TRAIN = """astronaut.png camera.png rocket.jpg hubble_deep_field.jpg
motorcycle_right.png brick.png grass.png gravel.png moon.png coins.png page.png
text.png ihc.png clock_motion.png""".split()
TEST = ["coffee.png", "chelsea.png"]  # never used for training


def load(path):
    return Image.open(path).convert("L")


def bundled(names):
    return [load(Path(skimage.data.__path__[0]) / n) for n in names]


def drawn(seed):
    r = random.Random(seed)
    im = Image.new("L", (384, 384), r.randrange(256))
    d = ImageDraw.Draw(im)
    for _ in range(60):
        v, x, y = r.randrange(256), r.randrange(384), r.randrange(384)
        kind = r.randrange(3)
        if kind == 0:
            d.line([x, y, r.randrange(384), r.randrange(384)], fill=v, width=r.randint(1, 5))
        elif kind == 1:
            d.ellipse([x, y, x + r.randint(8, 90), y + r.randint(8, 90)], outline=v, width=r.randint(1, 4))
        else:
            d.text((x, y), "Shield upscaling 0123456789", fill=v,
                   font=ImageFont.load_default(r.randint(10, 34)))
    return im


def degrade(hr, quality=None):
    """Half-size the picture, then optionally add compression damage."""
    lr = hr.resize((hr.width // 2, hr.height // 2), Image.BICUBIC)
    if quality:
        buf = io.BytesIO()
        lr.save(buf, "JPEG", quality=quality)
        lr = Image.open(buf).convert("L")
    return lr


def to_array(im):
    return np.asarray(im, np.float32) / 255.0
