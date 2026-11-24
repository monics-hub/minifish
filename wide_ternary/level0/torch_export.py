"""
Level 0 without bullet (e.g. on a Mac, where bullet's CUDA backend does not exist): export a
float network trained by Bot A's trainer with linrock's recipe
    train/train.py --quant none --hidden 64 --lr-mult 1 --wd-s2 0.01
to bullet's quantised .nnue layout (QA = 101, QB = 160, the layout of linrock's shipped
HL64-qa101-qb160 file and of level0/requant_l0.rs), which level0/pack.sh turns into the engine's
8-bit submission file and its 16-bit match file:
    int16 ftW[768][HL] (feature-major) = round(w * QA), int16 ftB[HL] = round(b * QA),
    int16 oW[2 HL] = round(w * QB), int16 oB = round(b * QA * QB), padded to 64 bytes with "bullet"
(the same as training/pytorch/export.py; rounding half away from zero like Rust).

    python3 level0/torch_export.py results/level0/torch-run1/stage2-final.pt [--out ...nnue]
"""
import argparse
import os

import numpy as np
import torch

QA, QB = 101, 160


def q(arr, scale, name):
    v = np.asarray(arr, np.float64) * scale
    v = np.where(v >= 0, np.floor(v + 0.5), np.ceil(v - 0.5))
    if v.max() > 32767 or v.min() < -32768:
        raise SystemExit(f"{name} exceeds int16 at scale {scale}")
    return v.astype("<i2")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint")
    ap.add_argument("--out")
    args = ap.parse_args()
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if ck.get("args", {}).get("quant") != "none":
        raise SystemExit("expected a float network (train.py --quant none)")
    s = ck["model"]
    W = s["ft_weight"].numpy()                      # [HL, 768]
    hl = W.shape[0]
    buf = (q(W.T.reshape(-1), QA, "ftW").tobytes() + q(s["ft_bias"].numpy(), QA, "ftB").tobytes()
           + q(s["out.weight"].numpy().reshape(-1), QB, "oW").tobytes()
           + q(s["out.bias"].numpy(), QA * QB, "oB").tobytes())
    buf += bytes(b"bullet"[i % 6] for i in range((-len(buf)) % 64))
    out = args.out or os.path.join(os.path.dirname(args.checkpoint), f"HL{hl}-qa{QA}-qb{QB}-L0torch.nnue")
    with open(out, "wb") as f:
        f.write(buf)
    print(f"wrote {out}: {len(buf)} bytes (HL {hl}); next, on the Linux machine: level0/pack.sh {out} <dir>")


if __name__ == "__main__":
    main()
