#!/bin/sh
# Download the training and test frames (about 460 MB) into ./frames
# Sources: Blender open movies hosted by Xiph. See README for attribution.
set -e
here=$(dirname "$0"); out=${1:-frames}; B=https://media.xiph.org
tos="$B/tearsofsteel/tearsofsteel-1080-png/graded_edit_final_%05d.png"
sh "$here/fetch.sh" "$out/train-tos" "$tos" 400 80 10000
sh "$here/fetch.sh" "$out/train-sintel" "$B/sintel/sintel-1080-png/%08d.png" 1000 130 17000
sh "$here/fetch.sh" "$out/test-tos" "$tos" 11000 130 13340
sh "$here/fetch.sh" "$out/test-bbb" "$B/BBB/BBB-1080-png/big_buck_bunny_%05d.png" 1000 550 11500
