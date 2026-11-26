"""
Export a Bot A checkpoint to the engine's ternary network file (.wtn) and
provide the bit-exact integer reference of the C inference.

Folding (spec item 3). With s_i = beta_i + sum of the ternary column entries of
the active inputs (an int16 accumulator), the float accumulator is
a_i ~= gamma_i * s_i, so
    clamp(a_i, 0, 1)            = gamma_i * clamp(s_i, 0, T_i),   T_i    = round(1 / gamma_i)
    beta_i                      = round(b_i / gamma_i)
    SCReLU: out = sum_i (w_i * gamma_i^2) * c_i^2 + b      (CReLU: (w_i * gamma_i) * c_i)
The folded output weights v_i are stored as int8 q_i = round(S * v_i) with one
scale S = 127 / max|v| per network, the bias as int32 Bq = round(S * b), and
    eval (cp) = ((sum_i q_i c_i^(2 or 1) + Bq) * M) >> SH,   M = round(340 * 2^SH / S)
so inference needs no multiply by gamma. T_i <= 255 keeps q_i * c_i inside int16
(the mullo/madd SCReLU kernel); a network that would need more is clamped (reported).

File layout (.wtn, little-endian):
    "WTN1" | u16 HL | u8 activation (1 SCReLU, 0 CReLU) | u8 layout | i32 Bq | i32 M | u8 SH | 3 pad
    int16 T[HL] | int16 beta[HL] | int8 q[2*HL] (stm half, then nstm half)
    bit planes, grouped by piece type like linrock's [pt][pov][neuron][square] layout:
      layout 0: for pt, pov (0 ours / 1 theirs), sign (+1, -1), neuron: u64 square mask
      layout 1: for pt, pov, neuron, sign: u64 square mask
      layout 2: for pt, pov, neuron: u64 mask of the NONZERO weights, then one sign bit
                (1 = -1) per nonzero weight in the same order (pt, pov, neuron, square),
                LSB first. Lossless, same +1/-1 bitmaps after loading, but ~12% smaller
                after 7z: the +1 and -1 planes of layouts 0/1 never overlap, which LZMA
                cannot exploit (measured: 1.84 vs 1.62 bits/weight, entropy 1.58).
    (a square-mask word is a column-transposed bitmap: for each input column the
     two HL-bit bitmaps of spec item 5 are its bits across the neuron words).
Unreachable inputs (pawns on ranks 1/8, our king on E-H) are zero.

    python3 export.py runs/hl256-s1/stage2-final.pt [--out net.wtn] [--layout 0]
"""
import argparse
import json
import math
import os
import shutil
import struct
import subprocess
import tempfile

import numpy as np
import torch

from model import BotA, entropy_bits

MAGIC = b"WTN1"
EVAL_SCALE = 340
T_MAX = 255


def rround(x):
    """round half away from zero (deterministic, same as bullet / C lround)."""
    x = np.asarray(x, dtype=np.float64)
    return np.where(x >= 0, np.floor(x + 0.5), np.ceil(x - 0.5)).astype(np.int64)


def load_model(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    a = ck.get("args", {})
    m = BotA(a.get("hidden", ck["model"]["ft_weight"].shape[0]), a.get("quant", "ternary"),
             a.get("activation", "screlu"), a.get("delta_factor", 0.75), a.get("export_aware", False),
             a.get("ft_clip", 0.0))   # checkpoints from before ft_clip existed were trained without it
    m.load_state_dict(ck["model"])
    return m.eval()


@torch.no_grad()
def integerize(model):
    """All integer parameters of the exported network (dict of numpy arrays / ints)."""
    if model.quant != "ternary":
        raise SystemExit("export.py exports ternary networks (quant=none: use training/pytorch/export_engine16.py)")
    Wq, gamma, _ = model.ternary_parts()
    Wq = Wq.cpu().numpy().astype(np.int8)                     # [HL, 768]
    gamma = gamma.cpu().double().numpy()
    hl = model.hidden
    info = {}
    inv = 1.0 / np.maximum(gamma, 1e-12)
    T = rround(inv)
    info["T_clamped"] = int((T > T_MAX).sum() + (T < 1).sum())
    T = np.clip(T, 1, T_MAX)
    beta = rround(model.ft_bias.cpu().double().numpy() * inv)
    info["beta_clamped"] = int((np.abs(beta) > 32000).sum())
    beta = np.clip(beta, -32000, 32000)
    w = model.out.weight.cpu().double().numpy().reshape(-1)  # [2HL]
    # One integer step of c_i is worth gamma_i, but the activation saturates at 1: when
    # gamma_i > 1 (T_i clamped to 1) a firing neuron is worth 1, not gamma_i.
    unit = np.minimum(gamma, 1.0)
    g2 = np.concatenate([unit, unit])
    v = w * (g2 * g2 if model.activation == "screlu" else g2)
    S = 127.0 / max(np.abs(v).max(), 1e-12)
    q = np.clip(rround(v * S), -127, 127)
    Bq = int(rround(model.out.bias.item() * S))
    SH = 16
    while SH < 40 and EVAL_SCALE * 2.0 ** (SH + 1) / S < (1 << 20):
        SH += 1
    M = int(rround(EVAL_SCALE * 2.0 ** SH / S))
    return dict(hl=hl, act=1 if model.activation == "screlu" else 0, Wq=Wq, T=T.astype(np.int16),
                beta=beta.astype(np.int16), q=q.astype(np.int8), Bq=Bq, M=M, SH=SH, S=S, gamma=gamma, info=info)


def bitplanes(Wq, layout):
    """[HL, 768] ternary -> bytes of u64 square masks in the chosen grouping."""
    hl = Wq.shape[0]
    W = Wq.reshape(hl, 2, 6, 64)                               # [neuron][pov][pt][sq]
    weights = (1 << np.arange(64, dtype=np.uint64))

    def word(sign_mask):                                       # [..., 64] bool -> u64
        return (sign_mask.astype(np.uint64) * weights).sum(-1, dtype=np.uint64)

    if layout == 2:
        nz = word(W != 0).transpose(2, 1, 0)                    # [pt][pov][neuron]
        Wp = W.transpose(2, 1, 0, 3)                            # [pt][pov][neuron][sq]
        signs = (Wp[Wp != 0] < 0)                               # C order = pt, pov, neuron, sq
        return np.ascontiguousarray(nz).astype("<u8").tobytes() + np.packbits(signs, bitorder="little").tobytes()
    plus = word(W == 1)                                         # [neuron][pov][pt]
    minus = word(W == -1)
    pm = np.stack([plus, minus], 0)                             # [sign][neuron][pov][pt]
    if layout == 0:
        arr = pm.transpose(3, 2, 0, 1)                          # [pt][pov][sign][neuron]
    elif layout == 1:
        arr = pm.transpose(3, 2, 1, 0)                          # [pt][pov][neuron][sign]
    else:
        raise ValueError("layout must be 0, 1 or 2")
    return np.ascontiguousarray(arr).astype("<u8").tobytes()


def write_wtn(p, path, layout=0):
    head = MAGIC + struct.pack("<HBBiiB3x", p["hl"], p["act"], layout, p["Bq"], p["M"], p["SH"])
    body = (p["T"].astype("<i2").tobytes() + p["beta"].astype("<i2").tobytes() + p["q"].astype("i1").tobytes()
            + bitplanes(p["Wq"], layout))
    with open(path, "wb") as f:
        f.write(head + body)
    return len(head) + len(body)


def read_wtn(path):
    raw = open(path, "rb").read()
    if raw[:4] != MAGIC:
        raise ValueError(f"{path}: not a WTN1 file")
    hl, act, layout, Bq, M, SH = struct.unpack_from("<HBBiiB", raw, 4)
    pos = 4 + struct.calcsize("<HBBiiB3x")
    T = np.frombuffer(raw, "<i2", hl, pos).astype(np.int64); pos += 2 * hl
    beta = np.frombuffer(raw, "<i2", hl, pos).astype(np.int64); pos += 2 * hl
    q = np.frombuffer(raw, "i1", 2 * hl, pos).astype(np.int64); pos += 2 * hl
    sqbits = lambda w: ((w[..., None] >> np.arange(64, dtype=np.uint64)) & np.uint64(1)).astype(np.int64)
    if layout == 2:
        nz = sqbits(np.frombuffer(raw, "<u8", 6 * 2 * hl, pos).reshape(6, 2, hl))      # [pt][pov][n][sq]
        signs = np.unpackbits(np.frombuffer(raw, np.uint8, offset=pos + 8 * 12 * hl), bitorder="little")
        tern = nz.copy()
        tern[nz == 1] = 1 - 2 * signs[:int(nz.sum())].astype(np.int64)
    else:
        words = np.frombuffer(raw, "<u8", 2 * 6 * 2 * hl, pos)
        if layout == 0:
            w = words.reshape(6, 2, 2, hl)                      # [pt][pov][sign][neuron]
        else:
            w = words.reshape(6, 2, hl, 2).transpose(0, 1, 3, 2)
        bits = sqbits(w)                                        # [pt][pov][sign][n][sq]
        tern = bits[:, :, 0] - bits[:, :, 1]                    # [pt][pov][neuron][sq]
    Wq = tern.transpose(2, 1, 0, 3).reshape(hl, 768)            # feature = pov*384 + pt*64 + sq
    return dict(hl=hl, act=act, layout=layout, Bq=Bq, M=M, SH=SH, T=T, beta=beta, q=q, Wq=Wq)


def eval_int(p, us, them):
    """Bit-exact integer reference of the C engine's nnue_evaluate (raw network eval, cp)."""
    hl = p["hl"]
    Wq = p["Wq"].astype(np.int64)
    T = np.asarray(p["T"], dtype=np.int64)
    beta = np.asarray(p["beta"], dtype=np.int64)
    q = np.asarray(p["q"], dtype=np.int64)
    s_us = beta + Wq[:, us].sum(1)
    s_them = beta + Wq[:, them].sum(1)
    c_us = np.minimum(np.maximum(s_us, 0), T)
    c_them = np.minimum(np.maximum(s_them, 0), T)
    if p["act"] == 1:
        total = int((q[:hl] * c_us * c_us).sum() + (q[hl:] * c_them * c_them).sum())
    else:
        total = int((q[:hl] * c_us).sum() + (q[hl:] * c_them).sum())
    return ((total + int(p["Bq"])) * int(p["M"])) >> int(p["SH"])


@torch.no_grad()
def torch_int_forward(model, f_us, f_them, p=None):
    """The fake-quantized PyTorch forward with every export rounding applied (beta, T,
    int8 output, final scale), in exact int64 arithmetic: what the C engine computes.
    p: integerize(model), if already computed."""
    p = integerize(model) if p is None else p
    dev = f_us.device
    Wq = torch.from_numpy(p["Wq"].astype(np.int64)).to(dev)
    table = torch.cat([Wq.t(), torch.zeros(1, p["hl"], dtype=torch.int64, device=dev)])
    T = torch.from_numpy(p["T"].astype(np.int64)).to(dev)
    beta = torch.from_numpy(p["beta"].astype(np.int64)).to(dev)
    q = torch.from_numpy(p["q"].astype(np.int64)).to(dev)
    s_us = table[f_us].sum(1) + beta
    s_them = table[f_them].sum(1) + beta
    c_us = torch.minimum(s_us.clamp(min=0), T)
    c_them = torch.minimum(s_them.clamp(min=0), T)
    hl = p["hl"]
    if p["act"] == 1:
        total = (q[:hl] * c_us * c_us).sum(1) + (q[hl:] * c_them * c_them).sum(1)
    else:
        total = (q[:hl] * c_us).sum(1) + (q[hl:] * c_them).sum(1)
    return ((total + p["Bq"]) * p["M"]) >> p["SH"]


def compressed_size(path):
    """7z (LZMA, as in the submission) size of one file; xz if 7z is missing."""
    with tempfile.TemporaryDirectory() as d:
        if shutil.which("7z"):
            out = os.path.join(d, "x.7z")
            subprocess.run(["7z", "a", "-t7z", "-m0=lzma:fb=273", "-mx=9", out, path],
                           check=True, stdout=subprocess.DEVNULL)
            return os.path.getsize(out), "7z"
        if shutil.which("xz"):
            data = subprocess.run(["xz", "-9e", "-c", path], check=True, capture_output=True).stdout
            return len(data), "xz"
    import lzma
    with open(path, "rb") as f:
        return len(lzma.compress(f.read(), preset=9 | lzma.PRESET_EXTREME)), "xz"


def stats(p, path):
    hl = p["hl"]
    from data import reachable_mask
    valid = reachable_mask()
    Wv = p["Wq"][:, valid]
    n = Wv.size
    z = float((Wv == 0).mean())
    size, tool = compressed_size(path)
    s = {"hidden": hl, "activation": "screlu" if p["act"] == 1 else "crelu", "file_bytes": os.path.getsize(path),
         "reachable_weights": int(n), "zero_fraction": z, "entropy_bits_per_weight": entropy_bits(z),
         "entropy_bytes": entropy_bits(z) * n / 8,
         "T_min": int(p["T"].min()), "T_max": int(p["T"].max()), "beta_min": int(p["beta"].min()),
         "beta_max": int(p["beta"].max()), "out_scale_S": p.get("S"), "M": p["M"], "SH": p["SH"]}
    if size:
        s[f"{tool}_bytes"] = size
        s[f"{tool}_bits_per_weight"] = size * 8 / n
    s.update(p.get("info", {}))
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint")
    ap.add_argument("--out", help="output .wtn (default: next to the checkpoint)")
    ap.add_argument("--layout", type=int, default=0, choices=[0, 1, 2],
                    help="0 (spec: +1/-1 bitmaps), 1 (interleaved), 2 (nonzero bitmap + signs, smaller)")
    args = ap.parse_args()
    model = load_model(args.checkpoint)
    p = integerize(model)
    out = args.out or os.path.splitext(args.checkpoint)[0] + ".wtn"
    write_wtn(p, out, args.layout)
    back = read_wtn(out)
    assert np.array_equal(back["Wq"], p["Wq"].astype(np.int64)), "bit planes do not round-trip"
    s = stats(p, out)
    with open(os.path.splitext(out)[0] + ".json", "w") as f:
        json.dump(s, f, indent=2)
    for k, v in s.items():
        print(f"{k:28s} {v}")
    if p["info"]["T_clamped"]:
        print(f"WARNING: {p['info']['T_clamped']} neurons had T = round(1/gamma) outside [1, {T_MAX}] (clamped)")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
