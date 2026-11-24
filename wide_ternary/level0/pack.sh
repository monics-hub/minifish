#!/bin/bash
# Pack a bullet-quantised HL64 network (QA=101, QB=160, save_quantised layout):
#   <name>.rearranged.8-bit.nnue : linrock's submission format, made by src/compress_nnue.py
#                                  (bit-identical to his shipped file for his network)
#   <name>.nnue16                : the TRUE 16-bit weights in the engine's -DEVAL_16BIT layout
#                                  ([pt][pov][neuron][square], unused weights zeroed), for
#                                  strength tests. (compress_nnue.py's own ".rearranged.16-bit"
#                                  output holds the remapped 8-bit CODES of the extreme
#                                  weights, not the weights: do not use it with -DEVAL_16BIT.)
# Runs in the build container:  wide_ternary/run.sh build bash level0/pack.sh <net.nnue> <out_dir>
set -eu
NET="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"
OUT="$2"; mkdir -p "$OUT"; OUT="$(cd "$OUT" && pwd)"
SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../src" && pwd)"
B=$(mktemp -d)
cp "$SRC/compress_nnue.py" "$SRC/nnue.h" "$B/"
cp "$NET" "$B/net.nnue"
cd "$B"
python3 compress_nnue.py net.nnue > pack.log
base="$(basename "${NET%.nnue}")"
cp net.rearranged.8-bit.nnue "$OUT/$base.rearranged.8-bit.nnue"
python3 - "$NET" "$OUT/$base.nnue16" <<'PY'
import sys
import numpy as np
HL = 64
raw = np.fromfile(sys.argv[1], dtype="<i2")
n = 768 * HL
ftW = raw[:n].reshape(2, 6, 64, HL).transpose(1, 0, 3, 2).copy()   # [pt][pov][neuron][sq]
ftW[0, :, :, :8] = 0                                               # pawns on rank 1
ftW[0, :, :, 56:] = 0                                              # pawns on rank 8
ftW[5, 0, :, [s for s in range(64) if s % 8 > 3]] = 0              # our king on E-H (mirrored away)
rest = raw[n:n + HL + 2 * HL + 1]                                  # ftB, oW, oB
np.concatenate([ftW.reshape(-1), rest]).astype("<i2").tofile(sys.argv[2])
PY
cp pack.log "$OUT/$base.pack.log"
ls -l "$OUT/$base".rearranged.* "$OUT/$base.nnue16" | awk '{print $5, $9}'
rm -rf "$B"
