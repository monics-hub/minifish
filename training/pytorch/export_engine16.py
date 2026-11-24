"""Export a PyTorch checkpoint directly to the ENGINE's rearranged 16-bit
.nnue layout (for dev builds compiled with -DEVAL_16BIT; skips the 8-bit
unused-code packing trick, which is only needed for final submissions).

Layout consumed by nnue_init.c's EVAL_16BIT branch (all int16 LE):
  ftW: [piece_type 0..5][pov 0..1][neuron 0..HL-1][square 0..63]  * QA
  ftB: [HL]                                                       * QA
  oW:  [2*HL]  (stm half, nstm half)                              * QB
  oB:  scalar                                                     * QA*QB

Also zeroes unused weights like rearrange_nnue.py (pawns on ranks 1/8, and
"our king" on files E-H which is unreachable due to horizontal mirroring).

Usage: python3 export_engine16.py checkpoint.pt out.nnue [--qa 101] [--qb 160]
"""
import argparse
import sys

import numpy as np
import torch


def rust_round(x):
    return np.where(x >= 0, np.floor(x + 0.5), np.ceil(x - 0.5))


def quantise(arr, q, name):
    v = rust_round(arr.astype(np.float64) * q)
    if v.max() > 32767 or v.min() < -32768:
        sys.exit(f"{name}: exceeds int16 range [{v.min()}, {v.max()}] at q={q}")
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

    hl = state["ft.weight"].shape[0]
    # (HL, 768) -> (768, HL) feature-major, then index features as
    # [pov][pt][sq] (feature = pov*384 + pt*64 + sq)
    ftW = state["ft.weight"].numpy().T.reshape(2, 6, 64, hl)
    ftB = state["ft.bias"].numpy()
    oW = state["out.weight"].numpy().reshape(-1)
    oB = state["out.bias"].numpy().reshape(-1)

    # engine order: [pt][pov][neuron][sq]
    ftW_engine = ftW.transpose(1, 0, 3, 2).copy()  # (6, 2, HL, 64)

    # zero unused weights (compressibility + parity with linrock's packing)
    ftW_engine[0, :, :, 0:8] = 0.0    # pawns rank 1
    ftW_engine[0, :, :, 56:64] = 0.0  # pawns rank 8
    for sq in range(64):
        if (sq % 8) > 3:              # our king on E-H files: mirrored away
            ftW_engine[5, 0, :, sq] = 0.0

    buf = bytearray()
    buf += quantise(ftW_engine.reshape(-1), args.qa, "ftW").tobytes()
    buf += quantise(ftB, args.qa, "ftB").tobytes()
    buf += quantise(oW, args.qb, "oW").tobytes()
    buf += quantise(oB, args.qa * args.qb, "oB").tobytes()

    with open(args.output, "wb") as f:
        f.write(buf)
    print(f"wrote {args.output}: {len(buf)} bytes (HL={hl}, QA={args.qa}, QB={args.qb})")


if __name__ == "__main__":
    main()
