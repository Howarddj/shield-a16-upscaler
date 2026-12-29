#!/bin/sh
# Download training and test clips (8 consecutive frames each) into ./frames
# Sources: Blender open movies hosted by Xiph. See README for attribution.
set -e
here=$(dirname "$0"); out=${1:-frames}; B=https://media.xiph.org
tos="$B/tearsofsteel/tearsofsteel-1080-png/graded_edit_final_%05d.png"
sh "$here/fetch.sh" "$out/train-tos" "$tos" 400 160 10000 8
sh "$here/fetch.sh" "$out/train-sintel" "$B/sintel/sintel-1080-png/%08d.png" 1000 260 17000 8
sh "$here/fetch.sh" "$out/test-tos" "$tos" 11000 260 13340 8
sh "$here/fetch.sh" "$out/test-bbb" "$B/BBB/BBB-1080-png/big_buck_bunny_%05d.png" 1000 1100 11500 8
