"""Export a trained PyTorch checkpoint to bullet's quantised .nnue layout,
byte-compatible with what src/compress_nnue.py / rearrange_nnue.py consume:

  int16 ftW[768][HL]   feature-major (ours pawn a1..h8 ... theirs king h8),
                       hidden-neuron contiguous; values = round(w * QA)
  int16 ftB[HL]        round(b * QA)
  int16 oW[2*HL]       round(w * QB)       (stm half, then nstm half)
  int16 oB             round(b * QA * QB)
  padded to a 64-byte multiple with the ASCII cycle "bullet"

Usage: python3 export.py checkpoint.pt out.nnue [--qa 101] [--qb 160]
"""
import argparse
import struct
import sys

import numpy as np
import torch


def rust_round(x):
    """f32::round() semantics: half away from zero (numpy rounds half-to-even)."""
    return np.where(x >= 0, np.floor(x + 0.5), np.ceil(x - 0.5))


def quantise(arr, q, name):
    v = rust_round(arr.astype(np.float64) * q)
    if v.max() > 32767 or v.min() < -32768:
        sys.exit(f"{name}: quantised values exceed int16 range "
                 f"[{v.min()}, {v.max()}] at q={q}")
    return v.astype("<i2")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("output")
    p.add_argument("--qa", type=int, default=101)
    p.add_argument("--qb", type=int, default=160)
    args = p.parse_args()

    state = torch.load(args.checkpoint, map_location="cpu")
    if "model" in state:
        state = state["model"]

    ftW = state["ft.weight"].numpy()     # (HL, 768) torch Linear layout
    ftB = state["ft.bias"].numpy()       # (HL,)
    oW = state["out.weight"].numpy()     # (1, 2*HL)
    oB = state["out.bias"].numpy()       # (1,)

    hl = ftW.shape[0]
    buf = bytearray()
    # feature-major, neuron-contiguous: transpose (HL, 768) -> (768, HL)
    buf += quantise(ftW.T.reshape(-1), args.qa, "ftW").tobytes()
    buf += quantise(ftB, args.qa, "ftB").tobytes()
    buf += quantise(oW.reshape(-1), args.qb, "oW").tobytes()
    buf += quantise(oB, args.qa * args.qb, "oB").tobytes()

    pad = (-len(buf)) % 64
    buf += bytes(b"bullet"[i % 6] for i in range(pad))

    with open(args.output, "wb") as f:
        f.write(buf)
    print(f"wrote {args.output}: {len(buf)} bytes (HL={hl}, QA={args.qa}, QB={args.qb})")


if __name__ == "__main__":
    main()
