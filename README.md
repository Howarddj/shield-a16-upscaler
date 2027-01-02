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
| Big Buck Bunny, clean | 0.053 (1.15) | 0.064 (0.78) | 0.055 (0.82) | 0.061 (0.92) |
| Big Buck Bunny, H.264 CRF 23 | 0.135 (1.48) | 0.149 (1.34) | 0.146 (1.35) | 0.157 (1.38) |
| Big Buck Bunny, HEVC CRF 28 | 0.131 (1.55) | 0.160 (1.37) | 0.154 (1.39) | 0.160 (1.43) |
| Tears of Steel, clean | 0.093 (2.97) | 0.130 (2.32) | 0.095 (2.36) | 0.066 (2.49) |
| Tears of Steel, H.264 CRF 23 | 0.216 (4.41) | 0.248 (4.11) | 0.223 (4.15) | 0.201 (4.22) |
| Tears of Steel, HEVC CRF 28 | 0.221 (4.70) | 0.269 (4.41) | 0.241 (4.44) | 0.219 (4.50) |

On the two films, `high` beats FSR1 on the live-action one (narrowly on HEVC) and
loses on the animated one. It has not been watched in motion or on a TV.

## Wider camera footage

141 CC BY camera clips (see `FOOTAGE.tsv`) were added to the training data. All
come from one stock library, so they are not very representative of films or TV.
`quality` was also retrained for 200,000 steps with them: 0.1 to 0.4 dB better on
unseen camera clips but softer by LPIPS, so the shipped `quality` weights stayed.

## Compared with other open upscalers

Studied: Real-ESRGAN, Anime4K, waifu2x, ArtCNN, ECBSR and the ncnn-vulkan ports.
Those that run as real-time video shaders were measured on the same unseen clips,
each with their published weights. LPIPS (lower is better) / PSNR in dB, one frame
from each of 42 camera and 20 film clips:

| test | FSR1 | Anime4K CNN S | Anime4K GAN S | ArtCNN C4F16 | our high |
|---|---|---|---|---|---|
| camera, clean | 0.035 / 44.02 | 0.042 / 46.71 | 0.025 / 45.12 | 0.031 / 48.08 | 0.025 / 46.40 |
| camera, H.264 CRF 23 | 0.082 / 40.06 | 0.084 / 40.79 | 0.076 / 40.24 | 0.076 / 40.90 | 0.076 / 40.68 |
| camera, HEVC CRF 28 | 0.088 / 39.55 | 0.100 / 40.20 | 0.087 / 39.78 | 0.091 / 40.32 | 0.094 / 40.13 |
| Big Buck Bunny, clean | 0.051 / 37.22 | 0.060 / 39.29 | 0.040 / 38.22 | 0.049 / 40.02 | 0.059 / 39.14 |
| Big Buck Bunny, H.264 CRF 23 | 0.148 / 34.59 | 0.150 / 35.35 | 0.152 / 34.81 | 0.144 / 35.46 | 0.165 / 35.22 |
| Big Buck Bunny, HEVC CRF 28 | 0.152 / 34.38 | 0.170 / 35.03 | 0.160 / 34.65 | 0.164 / 35.13 | 0.180 / 34.96 |
| Tears of Steel, clean | 0.073 / 38.64 | 0.098 / 41.53 | 0.042 / 40.33 | 0.081 / 42.55 | 0.049 / 41.35 |
| Tears of Steel, H.264 CRF 23 | 0.176 / 34.74 | 0.193 / 35.36 | 0.160 / 34.97 | 0.179 / 35.39 | 0.167 / 35.17 |
| Tears of Steel, HEVC CRF 28 | 0.183 / 34.15 | 0.215 / 34.68 | 0.173 / 34.39 | 0.199 / 34.70 | 0.186 / 34.55 |

Approximate arithmetic per input pixel, counted from the shaders: Anime4K CNN S
about 1000 multiply-adds, our models about 2150, Anime4K GAN S about 4300, ArtCNN
C4F16 about 12000. Anime4K and ArtCNN are made for anime; these are not anime.

- `high` is still behind Anime4K GAN S on the two films, and about level on camera
  clips with H.264. FSR1 is beaten by several of these on LPIPS.
- Ideas tried at our size, each against an identically trained control: ECBSR's
  reparameterised blocks and Anime4K's dense CReLU layout. Neither helped.
- Real-ESRGAN's per-pixel U-Net discriminator and weight averaging helped `high` a
  little (0.2 to 0.4 dB and slightly better LPIPS on clean clips, level on
  compressed ones). This is the shipped `high`.
- A model with about twice our arithmetic (8 channels, 8 middle layers), detail
  trained for 3500 steps, gained 0.2 to 0.5 dB over `high` with about the same
  LPIPS. So size alone does not explain Anime4K GAN S's lead. Not shipped.
- waifu2x, Real-ESRGAN's own models and the ncnn-vulkan tools were read, not
  measured: they are built for much heavier work than real-time video on this chip.

The detail model is trained with `train/gan.py`, which now uses that method:

    sh train/fetch_frames.sh
    python3 train/fetch_stock.py frames/stock
    python3 train/gan.py quality --init models/quality.pt --out models/detail.pt --steps 5000 --images frames/train-tos frames/train-sintel frames/stock/train/*
    make export test

## Training on a PC with an NVIDIA GPU

    pc/run.sh WORK_DIR

Sets up Python packages, downloads the training footage, trains five variants of
`high` and writes `WORK_DIR/results/results.md`, comparing them with the shipped
level and Anime4K GAN S. Nothing in the repo is changed. The variants are picked on
the same clips they are reported on, so treat small differences as noise.

Run on an RTX 4060 (2027-01-02), no variant beat the shipped `high`; training it ten
times longer made it worse. A rerun of the short recipe scored at stages from 500 to
5000 steps showed 3000 only about 0.001 mean LPIPS better than the shipped weights,
which is within the spread between reruns. Quality tuning is paused here; the next
open question is speed on a Shield.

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
