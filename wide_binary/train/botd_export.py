"""
Export of Bot D networks (.wtb) and the bit-exact integer reference of the C engine.

Integer network (per side; acc_j = sum over active inputs of s_j in {-1, +1}, int16):
    pre_i = (acc_{2i} * m_{2i} + acc_{2i+1} * m_{2i+1} + B_i) >> F        (int32, floor)
    c_i   = clamp(pre_i, 0, T_i)
    eval  = ((sum_i q_i c_i^2 [stm half, then nstm half] + Bq) * M) >> SH  (CReLU: q_i c_i)
Folding from the float network (a_i = g_{i,1} S_1 + g_{i,2} S_2 + b_i): the scales live in m and
B with 2^F precision, so the activation can use the finest grid that keeps q * c in int16,
c_i in units E = 1/255 for every neuron:
    T_i = 255,  m_{i,h} = round(g_{i,h} 2^F / E),  B_i = round(b_i 2^F / E)   (F = 10, lowered
    while some |m| > 32767), v_i = w_i E^2 (SCReLU) or w_i E (CReLU) -> int8 q with one scale S,
    M and SH as Bot A. (Bot A's unit is gamma_i, i.e. T_i = 1/gamma_i, often only 10-20 steps.)
Right after TWS the network is exported from the MOTHER's integers instead (split_params):
    m = 2^(F-1) for both halves, B_i = beta_i 2^F, T, q, Bq, M, SH unchanged, so that
    pre_i = (acc_{2i} + acc_{2i+1}) / 2 + beta_i = beta_i + sum of the ternary weights   (the sum
    of the two halves is always even) and the split network is the mother bit for bit.

File (.wtb, little-endian):
    "WTB1" | u16 W (= 2 HLm) | u8 activation | u8 layout | i32 Bq | i32 M | u8 SH | u8 F | 2 pad
    int16 T[HLm] | int32 B[HLm] | int16 m[W] (pairs) | int8 q[W] (stm half, nstm half)
    sign bitmaps, grouped by piece type like linrock: for pt, pov (ours, theirs), binary row j:
    u64 square mask of the +1 weights (0 = -1). Layout 0: rows as they are (the spec's one
    W-bit bitmap per input column, transposed). Layout 1: row 2i+1 is stored as (row 2i XOR
    row 2i+1), which is the ternary zero mask right after the split and compresses better
    while the halves stay correlated. Unreachable inputs are 0 bits.

    python3 train/botd_export.py results/runs/botd-hl288-seed1/final.pt [--layout 1]
"""
import argparse
import importlib.util
import json
import os
import struct

import numpy as np
import torch

from botd_model import BOTA_TRAIN, BotA, BotD, reachable_mask


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


bota = _load("bota_export", os.path.join(BOTA_TRAIN, "export.py"))
rround = bota.rround

MAGIC = b"WTB1"
HEADER = "<HBBiiBB2x"
F_SHIFT = 10
T_MAX = 255
VALID = reachable_mask()


def load_model(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    a = ck.get("args", {})
    m = BotD(a.get("mother_hidden", ck["model"]["ft_bias"].shape[0]), a.get("activation", "screlu"),
             a.get("center", "learned"), a.get("clipped_ste", True))
    m.load_state_dict(ck["model"])
    return m.eval()


def load_mother(path, device="cpu"):
    return bota.load_model(path, device)


def file_signs(s):
    """[W, 768] +-1 with unreachable inputs set to -1 (0 bits in the file)."""
    s = np.where(np.asarray(s) > 0, 1, -1).astype(np.int64)
    s[:, ~VALID] = -1
    return s


def output_fold(w, E, act, out_bias):
    """Bot A's int8 output folding with per-neuron units E (both sides)."""
    E2 = np.concatenate([E, E])
    v = w * (E2 * E2 if act == 1 else E2)
    S = 127.0 / max(np.abs(v).max(), 1e-12)
    q = np.clip(rround(v * S), -127, 127)
    Bq = int(rround(out_bias * S))
    SH = 16
    while SH < 40 and bota.EVAL_SCALE * 2.0 ** (SH + 1) / S < (1 << 20):
        SH += 1
    M = int(rround(bota.EVAL_SCALE * 2.0 ** SH / S))
    return q.astype(np.int64), Bq, M, SH, S


@torch.no_grad()
def integerize(model, F=F_SHIFT):
    """Integer parameters of a (fine-tuned) Bot D network."""
    s, g, _ = model.binary_parts()
    g = g.detach().cpu().double().numpy()
    E = np.full(model.mother_hidden, 1.0 / T_MAX)
    T = np.full(model.mother_hidden, T_MAX, dtype=np.int64)
    while F > 0 and np.abs(g).max() * 2 ** F * T_MAX > 32767:
        F -= 1
    m = rround(g * 2 ** F * T_MAX)                       # rows 2i, 2i+1 interleaved like g
    B = rround(model.ft_bias.detach().cpu().double().numpy() * 2 ** F * T_MAX)
    info = {"T_clamped": 0}
    act = 1 if model.activation == "screlu" else 0
    q, Bq, M, SH, S = output_fold(model.out.weight.detach().cpu().double().numpy().reshape(-1), E, act, model.out.bias.item())
    return dict(width=model.width, mh=model.mother_hidden, act=act, F=F, T=T, B=B, m=m, q=q, Bq=Bq, M=M, SH=SH,
                S=file_signs(s.cpu().numpy()), info=info, out_scale=S)


@torch.no_grad()
def split_params(mother, split_model, F=F_SHIFT):
    """The split network's integers, from the mother's (bit-exact to the mother)."""
    pm = bota.integerize(mother)
    s = torch.where(split_model.ft_weight >= 0, 1, -1)          # TWS signs: sign(w1), sign(w2)
    w = split_model.width
    return dict(width=w, mh=w // 2, act=pm["act"], F=F, T=np.asarray(pm["T"], np.int64),
                B=np.asarray(pm["beta"], np.int64) * 2 ** F, m=np.full(w, 2 ** (F - 1), np.int64),
                q=np.asarray(pm["q"], np.int64), Bq=pm["Bq"], M=pm["M"], SH=pm["SH"],
                S=file_signs(s.cpu().numpy()), info={"from": "mother integers"}, out_scale=pm["S"])


# ---- file -------------------------------------------------------------------------------------
def _words(S):
    bits = (S.reshape(S.shape[0], 2, 6, 64) > 0).astype(np.uint64)          # [row][pov][pt][sq]
    return (bits << np.arange(64, dtype=np.uint64)).sum(-1, dtype=np.uint64)  # [row][pov][pt]


def write_wtb(p, path, layout=0):
    words = _words(p["S"])
    if layout == 1:
        words = words.copy()
        words[1::2] ^= words[0::2]
    elif layout != 0:
        raise ValueError("layout must be 0 or 1")
    planes = np.ascontiguousarray(words.transpose(2, 1, 0)).astype("<u8").tobytes()     # [pt][pov][row]
    head = MAGIC + struct.pack(HEADER, p["width"], p["act"], layout, p["Bq"], p["M"], p["SH"], p["F"])
    for name, lo, hi in (("T", 1, T_MAX), ("B", -2 ** 31, 2 ** 31 - 1), ("m", -32768, 32767), ("q", -127, 127)):
        if np.min(p[name]) < lo or np.max(p[name]) > hi:
            raise ValueError(f"{name} out of range")
    body = (np.asarray(p["T"]).astype("<i2").tobytes() + np.asarray(p["B"]).astype("<i4").tobytes()
            + np.asarray(p["m"]).astype("<i2").tobytes() + np.asarray(p["q"]).astype("i1").tobytes() + planes)
    with open(path, "wb") as f:
        f.write(head + body)
    return len(head) + len(body)


def read_wtb(path):
    raw = open(path, "rb").read()
    if raw[:4] != MAGIC:
        raise ValueError(f"{path}: not a WTB1 file")
    w, act, layout, Bq, M, SH, F = struct.unpack_from("<HBBiiBB", raw, 4)
    mh = w // 2
    pos = 4 + struct.calcsize(HEADER)
    T = np.frombuffer(raw, "<i2", mh, pos).astype(np.int64); pos += 2 * mh
    B = np.frombuffer(raw, "<i4", mh, pos).astype(np.int64); pos += 4 * mh
    m = np.frombuffer(raw, "<i2", w, pos).astype(np.int64); pos += 2 * w
    q = np.frombuffer(raw, "i1", w, pos).astype(np.int64); pos += w
    words = np.frombuffer(raw, "<u8", 6 * 2 * w, pos).reshape(6, 2, w).transpose(2, 1, 0).copy()  # [row][pov][pt]
    if layout == 1:
        words[1::2] ^= words[0::2]
    bits = (words[..., None] >> np.arange(64, dtype=np.uint64)) & np.uint64(1)
    S = np.where(bits.reshape(w, 768) == 1, 1, -1).astype(np.int64)
    return dict(width=w, mh=mh, act=act, layout=layout, F=F, T=T, B=B, m=m, q=q, Bq=Bq, M=M, SH=SH, S=S)


# ---- integer references ---------------------------------------------------------------------------
def eval_int(p, us, them):
    """Bit-exact integer reference of the C engine (raw network eval, cp)."""
    S, mh = p["S"], p["mh"]
    m = np.asarray(p["m"], np.int64)

    def side(feats):
        acc = S[:, feats].sum(1)
        pre = (acc[0::2] * m[0::2] + acc[1::2] * m[1::2] + p["B"]) >> p["F"]
        return np.minimum(np.maximum(pre, 0), p["T"])

    c_us, c_them = side(us), side(them)
    q = np.asarray(p["q"], np.int64)
    if p["act"] == 1:
        total = int((q[:mh] * c_us * c_us).sum() + (q[mh:] * c_them * c_them).sum())
    else:
        total = int((q[:mh] * c_us).sum() + (q[mh:] * c_them).sum())
    return ((total + int(p["Bq"])) * int(p["M"])) >> int(p["SH"])


def torch_int_forward(p, f_us, f_them):
    """The same in int64 PyTorch on batches of 768-space features (PAD = 768)."""
    dev = f_us.device
    S = torch.from_numpy(np.asarray(p["S"], np.int64)).to(dev)
    table = torch.cat([S.t(), torch.zeros(1, p["width"], dtype=torch.int64, device=dev)])
    m = torch.from_numpy(np.asarray(p["m"], np.int64)).to(dev)
    B = torch.from_numpy(np.asarray(p["B"], np.int64)).to(dev)
    T = torch.from_numpy(np.asarray(p["T"], np.int64)).to(dev)
    q = torch.from_numpy(np.asarray(p["q"], np.int64)).to(dev)
    mh = p["mh"]

    def side(f):
        acc = table[f].sum(1)
        pre = (acc[:, 0::2] * m[0::2] + acc[:, 1::2] * m[1::2] + B) >> p["F"]
        return torch.minimum(pre.clamp(min=0), T)

    c_us, c_them = side(f_us), side(f_them)
    if p["act"] == 1:
        total = (q[:mh] * c_us * c_us).sum(1) + (q[mh:] * c_them * c_them).sum(1)
    else:
        total = (q[:mh] * c_us).sum(1) + (q[mh:] * c_them).sum(1)
    return ((total + p["Bq"]) * p["M"]) >> p["SH"]


def stats(p, path):
    S = p["S"][:, VALID]
    n = S.size
    cancel = (S[0::2] != S[1::2]).mean()
    size, tool = bota.compressed_size(path)
    s = {"binary_width": p["width"], "mother_hidden": p["mh"], "file_bytes": os.path.getsize(path),
         "reachable_weights": int(n), "raw_sign_bytes": n // 8, "halves_cancel_frac": float(cancel),
         "plus_fraction": float((S > 0).mean()), "T_min": int(np.min(p["T"])), "T_max": int(np.max(p["T"])),
         "m_min": int(np.min(p["m"])), "m_max": int(np.max(p["m"])), "F": p["F"], "M": p["M"], "SH": p["SH"]}
    if size:
        s[f"{tool}_bytes"] = size
        s[f"{tool}_bits_per_weight"] = size * 8 / n
    s.update(p.get("info", {}))
    return s


def export(p, out, layout=0):
    write_wtb(p, out, layout)
    back = read_wtb(out)
    for k in ("S", "T", "B", "m", "q"):
        assert np.array_equal(back[k], np.asarray(p[k], np.int64)), f"{k} does not round-trip"
    return stats(p, out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint", help="Bot D checkpoint (train_botd.py / split.py)")
    ap.add_argument("--out", help="output .wtb (default: next to the checkpoint)")
    ap.add_argument("--layout", type=int, default=0, choices=[0, 1])
    args = ap.parse_args()
    model = load_model(args.checkpoint)
    out = args.out or os.path.splitext(args.checkpoint)[0] + ".wtb"
    p = integerize(model)
    s = export(p, out, args.layout)
    s["layout"] = args.layout
    with open(os.path.splitext(out)[0] + ".json", "w") as f:
        json.dump(s, f, indent=2)
    for k, v in s.items():
        print(f"{k:24s} {v}")
    if p["info"]["T_clamped"]:
        print(f"WARNING: {p['info']['T_clamped']} neurons had 1/E outside 1..{T_MAX} (clamped)")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
