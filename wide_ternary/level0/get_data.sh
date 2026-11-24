#!/bin/bash
# Download linrock's published training data (the Primer-filtered sets his configs use):
#   S1: UHO.pdist.iter-{1..10}                                    (Stockfish 5k-node scores, 10 B positions)
#   S2: test77nov-unfilt-test79-maraprmay-v6-dd.skip-see-ge0.wdl-pdist.iter-{1..12}  (lc0 T77/T79, 12 B)
# from https://huggingface.co/datasets/linrock/bullet-training-data  (~350 GB as .zst).
#
#   level0/get_data.sh <data_dir> [--decompress]
#
# Bot A's PyTorch trainer reads the .zst files directly (streamed), so ~350 GB of disk is
# enough for it. bullet (Level 0) needs plain .bin files: --decompress writes them
# (~700 GB) and deletes each .zst after it is decompressed. Downloads resume (curl -C -).
set -eu
DIR="${1:?usage: get_data.sh <data_dir> [--decompress]}"
DECOMP="${2:-}"
BASE="https://huggingface.co/datasets/linrock/bullet-training-data/resolve/main"
mkdir -p "$DIR/S1" "$DIR/S2"
files=()
for i in $(seq 1 10); do files+=("S1/UHO.pdist.iter-$i.bullet.bin.zst"); done
for i in $(seq 1 12); do
  files+=("S2/test77nov-unfilt-test79-maraprmay-v6-dd.skip-see-ge0.wdl-pdist.iter-$i.bullet.bin.zst")
done
for f in "${files[@]}"; do
  bin="$DIR/${f%.zst}"
  if [ -s "$bin" ]; then echo "have $bin"; continue; fi
  echo "downloading $f"
  curl -fL -C - --retry 5 -o "$DIR/$f" "$BASE/$f"
  if [ "$DECOMP" = --decompress ]; then
    zstd -d --rm -f "$DIR/$f" -o "$bin"
  fi
done
df -h "$DIR" | tail -1
