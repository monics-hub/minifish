"""
Export a Bot B checkpoint and provide the bit-exact integer reference of the C engine.

The integer folding is Bot A's, unchanged (wide_ternary/train/export.py, spec item 5:
"plus T_i, beta_i, folded int8 output weights as in Bot A"):
    T_i = round(1/gamma_i), beta_i = round(b_i/gamma_i), int8 output q_i = round(S * w_i * gamma_i^2),
    eval = ((sum_i q_i c_i^2 + Bq) * M) >> SH,  c_i = clamp(beta_i + sum of active Wq, 0, T_i)
It works on 768-space ternary weights, so the 736 columns are placed back into a
[HL, 768] matrix (the 32 removed pawn columns are zero and never active).

quant = sherry (Bot B, ablation a) -> .wts ("WTS1"), the 3:4 format of spec item 5:
    "WTS1" | u16 HL | u8 activation (1 SCReLU, 0 CReLU) | u8 0 | i32 Bq | i32 M | u8 SH | 3 pad
    int16 T[HL] | int16 beta[HL] | int8 q[2*HL]            (same 20-byte header and fields as WTN1)
    for each of the 184 blocks in file order (piece type P N B R Q K, side ours/theirs, 4
    consecutive squares; pawns a2..h7 only), for each group of 8 consecutive neurons:
        5 bytes = eight 5-bit codes, code k in bits 5k..5k+4 (little-endian 40-bit word)
        code = zero position (bits 0-1) | sign of the 3 other entries in square order
               (bits 2, 3, 4; 1 = -1)
    -> exactly 5 bits per 4 weights = 1.25 bits/weight before 7z.
    The 8 never-active blocks (our king on e..h) hold code 0 (zero bytes).
quant = atmost3 (ablation B') -> .wtn, Bot A's 2-bit file (layout 0 = two bitmaps,
    2 bits/weight before 7z; --layout 2 for the nonzero-bitmap + signs variant), which
    Bot A's engine (wide_ternary/engine) reads as is.

    python3 train/sherry_export.py results/runs/B-hl240-seed1/stage2-final.pt [--out net.wts]
"""
import argparse
import importlib.util
import json
import os
import struct
import types

import numpy as np
import torch

from sherry_model import (BOTA_TRAIN, N_BLOCKS, N_IN, BotB, block_reachable, file_block_order,
                          index768, latent_histogram)


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


bota = _load("bota_export", os.path.join(BOTA_TRAIN, "export.py"))     # Bot A's export.py

MAGIC = b"WTS1"
HEADER = "<HBBiiB3x"
IDX768 = index768()
FILE_ORDER = file_block_order()


def load_model(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    a = ck.get("args", {})
    m = BotB(a.get("hidden", ck["model"]["ft_weight"].shape[0]), a.get("quant", "sherry"),
             a.get("activation", "screlu"), a.get("ste", "identity"), a.get("delta_factor", 0.75))
    m.load_state_dict(ck["model"])
    m.set_lambda(0.0)
    return m.eval()


def to768(W736):
    """[HL, 736] -> [HL, 768] (removed pawn columns = 0)."""
    out = W736.new_zeros(W736.shape[0], 768)
    out[:, torch.from_numpy(IDX768).to(W736.device)] = W736
    return out


def adapter(model):
    """Duck-typed Bot A model for wide_ternary's integerize / torch_int_forward."""
    def ternary_parts():
        Wq, gamma, mask, _ = model.quant_parts()
        return to768(Wq), gamma, to768(mask.to(Wq.dtype)).bool()
    return types.SimpleNamespace(quant="ternary", hidden=model.hidden, activation=model.activation,
                                 ft_bias=model.ft_bias, out=model.out, ternary_parts=ternary_parts)


@torch.no_grad()
def integerize(model):
    if model.quant == "none":
        raise SystemExit("quant=none is a float network: nothing to export here")
    p = bota.integerize(adapter(model))
    p["Wq736"] = p["Wq"][:, IDX768]
    return p


def torch_int_forward(model, f_us, f_them):
    """Exact integer forward (export roundings) from 768-space features: what the C engine computes."""
    return bota.torch_int_forward(adapter(model), f_us, f_them)


eval_int = bota.eval_int


# ---- 3:4 codes ------------------------------------------------------------------------------
def codes_from_wq(Wq736):
    """[HL, 736] ternary with exactly one zero per block -> [HL, 184] 5-bit codes."""
    b = np.asarray(Wq736, dtype=np.int64).reshape(-1, N_BLOCKS, 4)
    zeros = (b == 0).sum(-1)
    if not (zeros == 1).all():
        bad = np.argwhere(zeros != 1)[:5]
        raise ValueError(f"blocks without exactly one zero (neuron, block): {bad.tolist()}")
    zpos = np.argmax(b == 0, -1)
    codes = zpos.copy()
    k = np.zeros_like(zpos)
    for j in range(4):
        here = zpos != j
        codes |= np.where(here & (b[..., j] < 0), 1 << (2 + k), 0)
        k += here
    return codes


def decode_table():
    """32 entries: code -> (+1 nibble, -1 nibble), as the C loader builds it."""
    plus, minus = np.zeros(32, np.int64), np.zeros(32, np.int64)
    for code in range(32):
        k = 2
        for j in range(4):
            if j == (code & 3):
                continue
            if code >> k & 1:
                minus[code] |= 1 << j
            else:
                plus[code] |= 1 << j
            k += 1
    return plus, minus


def wq_from_codes(codes):
    plus, minus = decode_table()
    j = np.arange(4)
    tern = ((plus[codes][..., None] >> j) & 1) - ((minus[codes][..., None] >> j) & 1)   # [HL, 184, 4]
    return tern.reshape(codes.shape[0], N_IN)


def pack_codes(codes):
    """[HL, 184] -> bytes in file order: block-major, 8 neurons per 5 bytes."""
    hl = codes.shape[0]
    if hl % 8:
        raise ValueError("HL must be a multiple of 8 (16 for the engine)")
    c = codes[:, FILE_ORDER].T.reshape(N_BLOCKS, hl // 8, 8).astype(np.uint64)     # [block][group][k]
    word = (c << (5 * np.arange(8, dtype=np.uint64))).sum(-1, dtype=np.uint64)
    return np.ascontiguousarray(word.astype("<u8").view(np.uint8).reshape(N_BLOCKS, hl // 8, 8)[..., :5]).tobytes()


def unpack_codes(raw, hl):
    b = np.frombuffer(raw, np.uint8, N_BLOCKS * hl // 8 * 5).reshape(N_BLOCKS, hl // 8, 5).astype(np.uint64)
    word = (b << (8 * np.arange(5, dtype=np.uint64))).sum(-1, dtype=np.uint64)
    c = (word[..., None] >> (5 * np.arange(8, dtype=np.uint64))) & np.uint64(31)     # [block][group][k]
    codes = np.zeros((hl, N_BLOCKS), np.int64)
    codes[:, FILE_ORDER] = c.reshape(N_BLOCKS, hl).T.astype(np.int64)
    return codes


def write_wts(p, path):
    hl = p["hl"]
    codes = codes_from_wq(p["Wq736"])
    head = MAGIC + struct.pack(HEADER, hl, p["act"], 0, p["Bq"], p["M"], p["SH"])
    body = (p["T"].astype("<i2").tobytes() + p["beta"].astype("<i2").tobytes() + p["q"].astype("i1").tobytes()
            + pack_codes(codes))
    with open(path, "wb") as f:
        f.write(head + body)
    return len(head) + len(body)


def read_wts(path):
    raw = open(path, "rb").read()
    if raw[:4] != MAGIC:
        raise ValueError(f"{path}: not a WTS1 file")
    hl, act, _, Bq, M, SH = struct.unpack_from("<HBBiiB", raw, 4)
    pos = 4 + struct.calcsize(HEADER)
    T = np.frombuffer(raw, "<i2", hl, pos).astype(np.int64); pos += 2 * hl
    beta = np.frombuffer(raw, "<i2", hl, pos).astype(np.int64); pos += 2 * hl
    q = np.frombuffer(raw, "i1", 2 * hl, pos).astype(np.int64); pos += 2 * hl
    codes = unpack_codes(raw[pos:], hl)
    Wq736 = wq_from_codes(codes)
    Wq = np.zeros((hl, 768), np.int64)
    Wq[:, IDX768] = Wq736
    return dict(hl=hl, act=act, layout="wts", Bq=Bq, M=M, SH=SH, T=T, beta=beta, q=q, Wq=Wq, Wq736=Wq736,
                codes=codes)


def read_net(path):
    """.wts (Bot B) or .wtn (B', Bot A's format) -> integer parameters."""
    with open(path, "rb") as f:
        magic = f.read(4)
    return read_wts(path) if magic == MAGIC else bota.read_wtn(path)


def check_blocks(p):
    """Spec item 7: every (reachable) block has exactly one zero."""
    b = np.asarray(p["Wq736"]).reshape(p["hl"], N_BLOCKS, 4)[:, block_reachable()]
    zeros = (b == 0).sum(-1)
    return {"blocks_checked": int(zeros.size), "blocks_with_one_zero": int((zeros == 1).sum()),
            "every_block_one_zero": bool((zeros == 1).all())}


def export(model, out, layout=0):
    p = integerize(model)
    if model.quant == "sherry":
        write_wts(p, out)
        back = read_wts(out)
    else:
        bota.write_wtn(p, out, layout)
        back = bota.read_wtn(out)
    assert np.array_equal(back["Wq"], p["Wq"].astype(np.int64)), "network does not round-trip"
    for k in ("T", "beta", "q"):
        assert np.array_equal(np.asarray(back[k]), np.asarray(p[k]).astype(np.int64)), k
    s = bota.stats(p, out)
    s["format"] = "wts (5 bits / 4 weights)" if model.quant == "sherry" else f"wtn layout {layout}"
    s["quant"] = model.quant
    if model.quant == "sherry":
        s.update(check_blocks(p))                     # the trained network itself, before packing
        s["entropy_bits_per_weight"] = 1.25           # 3:4 code: log2(4 * 8) / 4
    return p, s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint")
    ap.add_argument("--out", help="output network (default: next to the checkpoint, .wts or .wtn)")
    ap.add_argument("--layout", type=int, default=0, choices=[0, 1, 2], help="B' only: Bot A file layout")
    args = ap.parse_args()
    model = load_model(args.checkpoint)
    ext = ".wts" if model.quant == "sherry" else ".wtn"
    out = args.out or os.path.splitext(args.checkpoint)[0] + ext
    p, s = export(model, out, args.layout)
    s["latent"] = {k: v for k, v in latent_histogram(model).items() if k in ("bc_u", "bc_abs_u", "near_gamma")}
    with open(os.path.splitext(out)[0] + ".json", "w") as f:
        json.dump(s, f, indent=2)
    for k, v in s.items():
        print(f"{k:28s} {v}")
    if p["info"]["T_clamped"]:
        print(f"WARNING: {p['info']['T_clamped']} neurons had 1/gamma > {bota.T_MAX} (clamped)")
    if s.get("every_block_one_zero") is False:
        raise SystemExit("FAIL: a block does not have exactly one zero")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
