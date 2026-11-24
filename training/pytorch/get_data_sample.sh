#!/bin/bash
# Download a slice of linrock's published training data for scaled-down runs.
# Full files are 9-20 GB each (350 GB total); we take the first SLICE_MB of
# one S1 and one S2 file. A truncated .zst stream decompresses its prefix
# fine (zstd exits nonzero at the cut -- expected); we then trim the raw
# output to a whole number of 32-byte records.
# Usage: ./get_data_sample.sh [data_dir] [slice_mb]
set -u
DATA_DIR="${1:-$(dirname "$0")/../data}"
SLICE_MB="${2:-150}"
BASE="https://huggingface.co/datasets/linrock/bullet-training-data/resolve/main"
S1_FILE="S1/UHO.pdist.iter-1.bullet.bin.zst"
S2_FILE="S2/test77nov-unfilt-test79-maraprmay-v6-dd.skip-see-ge0.wdl-pdist.iter-1.bullet.bin.zst"

mkdir -p "$DATA_DIR"
for f in "$S1_FILE" "$S2_FILE"; do
  name=$(basename "$f" .bullet.bin.zst)
  out="$DATA_DIR/${name}.sample.bullet.bin"
  if [ -s "$out" ]; then echo "exists: $out"; continue; fi
  echo "downloading first ${SLICE_MB}MB of $f ..."
  curl -sL -r "0-$((SLICE_MB * 1024 * 1024 - 1))" "$BASE/$f" -o "$out.zst"
  zstd -d -f --stdout "$out.zst" > "$out.raw" 2>/dev/null || true  # truncation error expected
  size=$(stat -c%s "$out.raw")
  trunc=$(( size / 32 * 32 ))
  head -c "$trunc" "$out.raw" > "$out"
  rm -f "$out.zst" "$out.raw"
  echo "  -> $out : $(( trunc / 32 )) positions"
done
