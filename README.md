# shield-a16-upscaler

An open 2x video upscaler for the Nvidia Shield TV Pro 2019 (Tegra X1+) on custom
ROMs, where Nvidia's proprietary AI upscaling is not available. It is a new, much
smaller network, not a copy of Nvidia's.

Part of the Shield Android 16 project, tracked in
[Shield-mdarcy-a16](https://github.com/Howarddj/Shield-mdarcy-a16).

**Status: early prototype. Not yet run on a Shield, and not yet part of the ROM.**

## What works (checked on a PC with Mesa's software GPU)

- GLES 3.1 compute shaders match the PyTorch model to under 1 level in 255.
- mpv user shaders run in libplacebo and match the model closely.
- The benchmark tool cross-compiles for arm64 Android (NDK r27c).

## Quality so far

PSNR on two held-out photos (higher is better):

| | clean source | JPEG 80 source |
|---|---|---|
| bicubic | 31.79 dB | 30.55 dB |
| fast | 32.27 dB | 30.65 dB |
| quality | 32.15 dB | 30.71 dB |

This is a small improvement. Training 70,000 steps instead of 20,000 did not raise
it. The likely limit is the training data (a few sample photos and drawn shapes),
not proven. `quality` is not clearly better than `fast` yet, so start with `fast`.
It has not been compared with FSR1 or Nvidia's upscaler.

## Cost (estimated from the network size, not measured)

| model | multiply-adds per input pixel | 1080p24 to 4K |
|---|---|---|
| fast | about 680 | about 70 GFLOP/s |
| quality | about 2150 | about 210 GFLOP/s |

Texture reads and memory bandwidth may matter more than arithmetic. Measure.

## Benchmark on a Shield

    make android NDK=/path/to/ndk      # builds upscaler-arm64
    adb push upscaler-arm64 shaders /data/local/tmp/
    adb shell 'cd /data/local/tmp && chmod +x upscaler-arm64 && ./upscaler-arm64 shaders/fast 1920 1080'

This needs no root, so it should also run on stock firmware (untested). 24 fps
video needs under 41.7 ms per frame, with room to spare for decode and display.

## Try the picture on Linux

    mpv --vo=gpu-next --glsl-shaders=mpv/shield-upscaler_fast.glsl video.mkv

It only activates when the output is more than 1.2x the video size.

## Train on your own frames

Extract HD frames from good-quality video into a folder, then:

    python3 train/train.py fast --images frames/
    python3 train/train.py quality --images frames/
    make export test

Needs `torch`, `numpy`, `pillow`, `scikit-image`.

## Path into the ROM

1. Benchmark on stock firmware, then on the Android 16 build (mesa/nouveau, which
   may perform differently).
2. Train on real video frames and compare against FSR1.
3. Hook video layers in the system compositor (SurfaceFlinger) so every app benefits.
   Luma only is upscaled; chroma keeps normal scaling. HDR and protected buffers
   should bypass it. This part is not designed in detail or written.

Hardware video decode on the Android 16 tree is a separate, still open, requirement.

## Training data

Sample images bundled with scikit-image (see the README in `skimage/data` for each
image's licence; check these before redistributing weights) and drawn text/shapes.
