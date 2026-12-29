#!/bin/sh
# usage: fetch.sh DIR URL_PATTERN FIRST STEP LAST
set -e
mkdir -p "$1"; cd "$1"
for i in $(seq $3 $4 $5); do n=$(printf "$2" $i); printf 'url = "%s"\noutput = "%s"\n' "$n" "${n##*/}"; done | curl -sSf --retry 3 -Z --parallel-max 4 -K -
