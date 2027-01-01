#!/bin/bash
# Train variants of the "high" level on an NVIDIA GPU and compare them.
#   pc/run.sh [WORK_DIR]      (default: this repo's parent folder)
# Safe to stop with Ctrl-C and run again: finished stages are skipped (a stage cut short starts over).
# STEPS and BIG_STEPS can be lowered for a quick trial.
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
work=$(mkdir -p "${1:-$repo/..}" && cd "${1:-$repo/..}" && pwd)
frames=$work/frames results=$work/results venv=$work/venv
STEPS=${STEPS:-50000} BIG_STEPS=${BIG_STEPS:-100000}
mkdir -p "$frames" "$results"
exec > >(tee -a "$results/run.log") 2>&1
echo "=== $(date) ==="

for tool in python3 ffmpeg ffprobe curl git; do
    command -v $tool >/dev/null || { echo "Missing: $tool. On Arch: sudo pacman -S python ffmpeg curl git"; exit 1; }
done

if [ ! -f "$venv/ready" ]; then
    echo "--- Installing PyTorch and friends into $venv (several GB)"
    python3 -m venv "$venv"
    "$venv/bin/pip" install -q torch torchvision numpy scikit-image pillow lpips==0.1.4
    touch "$venv/ready"
fi
py=$venv/bin/python
if [ -z "${ALLOW_CPU:-}" ]; then
    $py -c 'import torch,sys; ok=torch.cuda.is_available(); print("GPU:", torch.cuda.get_device_name(0) if ok else "none"); sys.exit(0 if ok else 1)' \
        || { echo "PyTorch cannot see the NVIDIA GPU. Check that nvidia-smi works, then run this again."; exit 1; }
fi

if [ ! -f "$frames/films.done" ]; then
    echo "--- Downloading film frames (about 2 GB)"
    sh "$repo/train/fetch_frames.sh" "$frames"
    touch "$frames/films.done"
fi
if [ ! -f "$frames/stock.done" ]; then
    echo "--- Downloading camera clips from archive.org"
    $py "$repo/train/fetch_stock.py" "$frames/stock"
    touch "$frames/stock.done"
fi

train=("$frames/train-tos" "$frames/train-sintel")
for d in "$frames"/stock/train/*; do
    [ -d "$d" ] || continue
    n=$(find "$d" -name "*.png" | wc -l)
    if [ "$n" = 8 ] || [ "$n" = 16 ]; then train+=("$d"); fi
done

if [ ${#train[@]} -lt ${MIN_FOLDERS:-100} ]; then
    echo "Only ${#train[@]} folders of training frames: the downloads did not complete. Run this again."
    rm -f "$frames/stock.done"
    exit 1
fi

detail() {  # name size init [extra gan.py options]
    local name=$1 size=$2 init=$3
    shift 3
    [ -f "$results/$name.done" ] && return
    echo "--- Training $name"
    $py "$repo/train/gan.py" "$size" --init "$init" --out "$results/$name.pt" --steps "$STEPS" "$@" --images "${train[@]}"
    touch "$results/$name.done"
}

shipped=$repo/models/quality.pt
detail control quality "$shipped"                 # today's recipe, just trained much longer
detail less-pixel quality "$shipped" --l1 1       # Real-ESRGAN weighs the pixel loss far less
detail sharper quality "$shipped" --usm 1.0       # sharper training targets
detail more-gan quality "$shipped" --adv 0.3      # stronger adversarial push
if [ ! -f "$results/big-base.done" ]; then
    echo "--- Training the larger base model"
    $py "$repo/train/train.py" big --steps "$BIG_STEPS" --out "$results/big-base.pt" --images "${train[@]}"
    touch "$results/big-base.done"
fi
detail big big "$results/big-base.pt"             # twice the arithmetic

echo "--- Comparing on footage kept out of training"
[ -d "$work/Anime4K" ] || git clone -q --depth 1 https://github.com/bloc97/Anime4K "$work/Anime4K" || true
$py "$repo/pc/compare.py" "$frames" "$results" "$work/Anime4K"
echo "=== finished $(date) ==="
