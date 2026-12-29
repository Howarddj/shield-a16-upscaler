#!/bin/sh
# usage: fetch.sh DIR URL_PATTERN FIRST STEP LAST RUN
# Downloads RUN consecutive frames starting at FIRST, FIRST+STEP, ... up to LAST.
set -e
mkdir -p "$1"; cd "$1"
for start in $(seq $3 $4 $5); do
  for i in $(seq $start $((start + $6 - 1))); do
    n=$(printf "$2" $i)
    printf 'url = "%s"\noutput = "%s"\n' "$n" "${n##*/}"
  done
done | curl -sSf --retry 3 -Z --parallel-max 4 -K -
