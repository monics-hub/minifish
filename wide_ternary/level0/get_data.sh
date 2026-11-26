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
# (~700 GB) and deletes each .zst after it is decompressed.
#
# JOBS files download at the same time (default 6). Downloads resume (curl -C -): rerun the
# same command after an interruption. A file counts as done once "<file>.ok" exists next to it.
# HF_TOKEN, if set, is sent to Hugging Face (not needed: the dataset is public).
# ONLY="S1/UHO.pdist.iter-1 S2/..." downloads only the files whose path starts with one of these
# (the Bot A droplet fetches the pilot's file first, at full bandwidth, then everything else).
set -eu
DIR="${1:?usage: get_data.sh <data_dir> [--decompress]}"
DECOMP="${2:-}"
JOBS="${JOBS:-6}"
BASE="${HF_DATA_BASE:-https://huggingface.co/datasets/linrock/bullet-training-data/resolve/main}"
mkdir -p "$DIR/S1" "$DIR/S2"
files=()
for i in $(seq 1 10); do files+=("S1/UHO.pdist.iter-$i.bullet.bin.zst"); done
for i in $(seq 1 12); do
  files+=("S2/test77nov-unfilt-test79-maraprmay-v6-dd.skip-see-ge0.wdl-pdist.iter-$i.bullet.bin.zst")
done

if [ -n "${ONLY:-}" ]; then
  keep=()
  for f in "${files[@]}"; do for o in $ONLY; do case "$f" in "$o"*) keep+=("$f") ;; esac; done; done
  files=("${keep[@]}")
fi

fetch() {   # <relative path of one .zst file>
  local f="$1" bin="$DIR/${1%.zst}" auth=()
  if [ -s "$bin" ] || [ -e "$DIR/$f.ok" ]; then echo "have $f"; return 0; fi
  [ -n "${HF_TOKEN:-}" ] && auth=(-H "Authorization: Bearer $HF_TOKEN")
  echo "downloading $f"
  curl -fsSL -C - --retry 10 --retry-delay 5 --retry-all-errors "${auth[@]}" -o "$DIR/$f" "$BASE/$f" ||
    { echo "FAILED $f" >&2; return 1; }
  if [ "$DECOMP" = --decompress ]; then
    zstd -q -d --rm -f "$DIR/$f" -o "$bin"
  else
    touch "$DIR/$f.ok"
  fi
  echo "done $f"
}
export -f fetch
export DIR DECOMP BASE HF_TOKEN="${HF_TOKEN:-}"

# xargs exits non-zero if any file failed; the others still finish.
if printf '%s\n' "${files[@]}" | xargs -P "$JOBS" -I{} bash -c 'fetch "$1"' _ {}; then
  df -h "$DIR" | tail -1
else
  echo "some downloads failed: rerun the same command to resume them" >&2
  exit 1
fi
