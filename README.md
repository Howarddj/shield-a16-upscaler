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

PSNR in dB on frames and photos held out from training (higher is better):

| test | bicubic | fast | quality |
|---|---|---|---|
| two photos, clean | 31.79 | 32.38 | 32.55 |
| two photos, JPEG 80 | 30.55 | 30.73 | 30.84 |
| Tears of Steel (later scenes), clean | 41.06 | 41.96 | 42.06 |
| Tears of Steel (later scenes), JPEG 80 | 38.16 | 38.38 | 38.51 |
| Big Buck Bunny (unseen film), clean | 41.26 | 42.14 | 42.25 |
| Big Buck Bunny (unseen film), JPEG 80 | 38.56 | 38.82 | 38.95 |

The gains over bicubic are real but modest, and small on compressed sources. It is compared with FSR1 below, not with Nvidia's upscaler, and not judged on a TV.
These models were trained with JPEG damage; see below for real video codecs.

## With real video compression

Clips downscaled, encoded and decoded again (PSNR in dB). "codec" models are the
same networks trained on H.264/HEVC damage instead of JPEG.

| Big Buck Bunny clips | bicubic | quality (shipped) | quality (codec) |
|---|---|---|---|
| clean | 38.73 | 39.70 | 39.60 |
| H.264 CRF 23 | 35.18 | 35.54 | 35.60 |
| H.264 CRF 28 | 33.45 | 33.61 | 33.65 |
| HEVC CRF 28 | 34.91 | 35.25 | 35.29 |

Gains on compressed video are small (0 to 0.4 dB over bicubic across both test
films), and codec training did not meaningfully change that: it was up to 0.07 dB
better on compressed clips and up to 0.33 dB worse on clean ones. So the JPEG
trained weights stay. A likely limit is the network size, not yet tested.

## FSR1 and larger models

Same clips, all our models trained on H.264/HEVC damage. `deep` is 8 channels with
6 middle layers, `large` is 16 channels with 4 (about 5x the arithmetic of
`quality`). PSNR in dB:

| Big Buck Bunny clips | FSR1 (EASU+RCAS) | fast | quality | deep | large |
|---|---|---|---|---|---|
| clean | 37.24 | 39.53 | 39.60 | 39.62 | 39.63 |
| H.264 CRF 23 | 34.56 | 35.46 | 35.60 | 35.60 | 35.71 |
| HEVC CRF 28 | 34.40 | 35.17 | 35.29 | 35.29 | 35.38 |

- A larger network gains about 0.1 dB on compressed clips, so size alone is not
  the fix. `large` at 1080p24 would need about 1 TFLOP/s, too much for the X1+.
- PSNR penalises sharpening. In enlarged crops FSR1 looks clearly crisper than our
  models, which look close to bicubic. It also sharpens compression noise. A few
  crops judged on a PC screen are not a viewing test.
- Likely next step, untried: train with a loss that rewards sharp detail, not just
  pixel accuracy.

FSR1 was run from AMD's official headers:

    git clone https://github.com/GPUOpen-Effects/FidelityFX-FSR
    python3 train/evaluate.py --models models --test frames/test-bbb --fsr FidelityFX-FSR

(needs `moderngl`; RCAS sharpness 0.2)

## The `sharp` model

The same size as `quality`, then fine-tuned with a VGG16 perceptual loss and
sharpened targets. Scores are LPIPS (AlexNet), where **lower** looks closer to the
original, on a third of the test frames:

| test clips | FSR1 | quality | sharp |
|---|---|---|---|
| Big Buck Bunny, clean | 0.055 | 0.075 | 0.073 |
| Big Buck Bunny, H.264 CRF 23 | 0.137 | 0.148 | 0.159 |
| Big Buck Bunny, HEVC CRF 28 | 0.131 | 0.162 | 0.166 |
| Tears of Steel, clean | 0.071 | 0.113 | 0.065 |
| Tears of Steel, H.264 CRF 23 | 0.171 | 0.205 | 0.163 |
| Tears of Steel, HEVC CRF 28 | 0.171 | 0.224 | 0.181 |

`sharp` is visibly crisper than `quality` and scores lower in PSNR, but it does not
clearly beat FSR1: FSR1 scores better in four of these six cases. Its gains show on
Tears of Steel (live action) and not on Big Buck Bunny.

To reproduce, after training `quality` as below:

    python3 train/sharpen.py quality --init models/quality.pt --out models/sharp.pt --usm 1.0 --images frames/train-tos frames/train-sintel

(needs `torchvision`; downloads VGG16 weights, about 530 MB)

## Detail levels, demo mode, any size

Modelled on the controls of Nvidia's upscaler. `low`, `medium` and `high` mix the
`quality` weights with a copy fine-tuned with an adversarial (GAN) loss, so each
level costs the same to run. Nothing here uses Nvidia code, weights or output.

    mpv --vo=gpu-next --fs --glsl-shaders=mpv/shield-upscaler_high.glsl video.mkv
    # demo mode: plain bicubic on the left half, the model on the right
    mpv --vo=gpu-next --fs --glsl-shaders=mpv/shield-upscaler_high.glsl --glsl-shader-opts=split=0.5 video.mkv
    # benchmark tool: any output size, and demo mode
    ./upscaler-arm64 shaders/high 1280 720 --to 3840x2160 --split 0.5

The network doubles the picture, then a bicubic pass fits it to the screen.

Perceptual score (LPIPS, **lower** is closer to the original), and in brackets how
much the error changes from frame to frame (lower is steadier). Every second test
clip, four frames each:

| test clips | FSR1 | low | medium | high |
|---|---|---|---|---|
| Big Buck Bunny, clean | 0.053 (1.15) | 0.069 (0.78) | 0.062 (0.83) | 0.068 (0.99) |
| Big Buck Bunny, H.264 CRF 23 | 0.135 (1.48) | 0.153 (1.33) | 0.150 (1.35) | 0.159 (1.40) |
| Big Buck Bunny, HEVC CRF 28 | 0.131 (1.55) | 0.165 (1.37) | 0.160 (1.39) | 0.166 (1.45) |
| Tears of Steel, clean | 0.093 (2.97) | 0.137 (2.31) | 0.099 (2.36) | 0.069 (2.56) |
| Tears of Steel, H.264 CRF 23 | 0.216 (4.41) | 0.253 (4.11) | 0.225 (4.15) | 0.201 (4.24) |
| Tears of Steel, HEVC CRF 28 | 0.221 (4.70) | 0.275 (4.41) | 0.244 (4.44) | 0.220 (4.52) |

On the two films, `high` beats FSR1 on the live-action one (narrowly on HEVC) and
loses on the animated one. It has not been watched in motion or on a TV.

## Wider camera footage

`detail.pt` was retrained with 141 CC BY camera clips added (see `FOOTAGE.tsv`).
Tested on camera clips kept out of training, 125 frames, LPIPS / PSNR:

| camera clips | FSR1 | previous high | high |
|---|---|---|---|
| clean | 0.034 / 43.83 | 0.028 / 45.28 | 0.026 / 45.83 |
| H.264 CRF 23 | 0.075 / 39.89 | 0.070 / 40.35 | 0.068 / 40.49 |
| H.264 CRF 28 | 0.103 / 37.99 | 0.102 / 38.17 | 0.100 / 38.25 |
| HEVC CRF 28 | 0.083 / 39.47 | 0.091 / 39.91 | 0.088 / 40.04 |

This is a small step: slightly better scores on camera footage, no real change on
the two films, and no difference that is easy to see in enlarged crops. `high`
beats FSR1 on LPIPS in three of the four cases and loses on HEVC. All the camera
clips come from one stock library, so they are not very representative of films
or TV.

`quality` was also retrained for 200,000 steps with the same clips. It gained 0.1
to 0.4 dB on unseen camera clips and scored worse on LPIPS (softer), so the
shipped `quality` weights were not replaced.

To reproduce the detail model:

    sh train/fetch_frames.sh
    python3 train/fetch_stock.py frames/stock
    python3 train/gan.py quality --init models/quality.pt --out models/detail.pt --steps 12000 --images frames/train-tos frames/train-sintel frames/stock/train/*
    make export test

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

## Train

    sh train/fetch_frames.sh        # 8-frame clips, about 1.9 GB
    python3 train/train.py fast --steps 40000 --images frames/train-tos frames/train-sintel
    python3 train/train.py quality --steps 40000 --images frames/train-tos frames/train-sintel
    python3 train/evaluate.py --models models --test frames/test-bbb frames/test-tos
    make export test

This trains on H.264/HEVC damage and overwrites `models/`. The shipped weights came
from the JPEG pipeline in commit bc1d738. Needs `torch`, `numpy`, `pillow`,
`scikit-image` and `ffmpeg` with libx264 and libx265.

## Path into the ROM

1. Benchmark on stock firmware, then on the Android 16 build (mesa/nouveau, which
   may perform differently).
2. Benchmark FSR1 and our models on the Shield. FSR1 is the fallback for the ROM.
3. Hook video layers in the system compositor (SurfaceFlinger) so every app benefits.
   Luma only is upscaled; chroma keeps normal scaling. HDR and protected buffers
   should bypass it. This part is not designed in detail or written.

Hardware video decode on the Android 16 tree is a separate, still open, requirement.

## Training data and attribution

Frames from the Blender open movies, via media.xiph.org, under Creative Commons
Attribution 3.0:

- Tears of Steel, (CC) Blender Foundation, mango.blender.org
- Sintel, (c) Blender Foundation, durian.blender.org

Big Buck Bunny ((c) Blender Foundation, peach.blender.org) is used for testing only.
Camera clips from Beachfront Productions (Jeffrey Beach) stock footage on
archive.org, under Creative Commons Attribution 3.0 or 4.0; each item, title and
licence is listed in `FOOTAGE.tsv`.

Also used: sample images bundled with scikit-image (see `skimage/data/README.txt`
for each licence) and drawn text/shapes. No video frames are stored in this repo.
