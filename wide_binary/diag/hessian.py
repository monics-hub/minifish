"""
Spec item 0: top Hessian eigenvalue lambda_max of linrock's training loss for
    (a) the float network,
    (b) the same network with the feature transformer ternarized per row (TWN, Bot A's quantizer:
        delta_i = 0.75 mean|w|, w_q = sign(w) (|w| > delta_i), gamma_i = mean of the surviving |w|),
    (c) the same network with the feature transformer binarized per row: g_i sign(w - mean_i),
        g_i = mean |w - mean_i|  (Bot D's quantizer with mean centering)
(reachable inputs only; output layer float in all three). The Hessian is taken with respect to
all parameters (--params ft: feature transformer only) AT the quantized weights, by the power
method on Hessian-vector products (double backprop), on a fixed batch of positions.
BinaryBERT found lambda_max about 15x larger for (c) than for (a).

    python3 diag/hessian.py --data "/data/S2/*.bullet.bin*" [--net ../src/HL64-qa101-qb160-...nnue]
        [--positions 1000000] [--iters 20] [--wdl 0.1] [--out results/hessian.json]

--net: a bullet-quantised int16 .nnue (default: linrock's shipped 16-bit network, dequantized
with QA = 101, QB = 160; Level 0's HL64-qa101-qb160-L0.nnue has the same layout).
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "train"))
from botd_model import PAD, loss_fn, reachable_mask  # noqa: E402
from data import RECORD_BYTES, decode  # noqa: E402
from devices import default_device, to_device  # noqa: E402
import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location("bota_train", os.path.join(HERE, "..", "..", "wide_ternary", "train", "train.py"))
bota_train = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bota_train)

DEFAULT_NET = os.path.join(HERE, "..", "..", "src", "HL64-qa101-qb160-S2-T77novT79maraprmay.nnue")


def load_bullet_nnue(path, hl=64, qa=101, qb=160):
    raw = np.fromfile(path, dtype="<i2").astype(np.float64)
    n = 768 * hl
    W = raw[:n].reshape(768, hl).T / qa
    b = raw[n:n + hl] / qa
    wo = raw[n + hl:n + 3 * hl] / qb
    bo = raw[n + 3 * hl:n + 3 * hl + 1] / (qa * qb)
    return [torch.tensor(x, dtype=torch.float32) for x in (W, b, wo, bo)]


def quantize(W, mode, valid):
    if mode == "float":
        return W.clone(), {}
    v = valid.to(W.dtype)
    n = v.sum()
    if mode == "ternary":
        A = W.abs() * v
        delta = 0.75 * A.sum(1, keepdim=True) / n
        mask = (A > delta)
        gamma = (A * mask).sum(1, keepdim=True) / mask.sum(1, keepdim=True).clamp(min=1)
        return torch.sign(W) * mask * gamma, {"zero_fraction": float(1 - mask[:, valid].float().mean())}
    mean = (W * v).sum(1, keepdim=True) / n
    D = W - mean
    g = (D.abs() * v).sum(1, keepdim=True) / n
    return torch.where(D >= 0, 1.0, -1.0) * g * v, {}


def one_hot(f, dtype):
    """[B, S] feature indices (PAD = empty) -> dense [B, 768] input counts. Dense, because
    embedding_bag has no second derivative (needed for Hessian-vector products)."""
    x = torch.zeros(f.shape[0], PAD + 1, dtype=dtype, device=f.device)
    x.scatter_add_(1, f, torch.ones_like(f, dtype=dtype))
    return x[:, :PAD]


def forward(params, f_us, f_them):
    W, b, wo, bo = params
    a_us = one_hot(f_us, W.dtype) @ W.t() + b
    a_th = one_hot(f_them, W.dtype) @ W.t() + b
    h = torch.cat([a_us.clamp(0, 1) ** 2, a_th.clamp(0, 1) ** 2], 1)
    return h @ wo + bo


class Batch:
    def __init__(self, raw, chunk, dev):
        self.raw, self.chunk, self.dev = raw, chunk, dev

    def chunks(self):
        for s in range(0, self.raw.shape[0], self.chunk):
            yield to_device(decode(self.raw[s:s + self.chunk]), self.dev), min(self.chunk, self.raw.shape[0] - s)


def loss_of(params, batch, wdl):
    total, n = 0.0, batch.raw.shape[0]
    for (f_us, f_them, score, result), k in batch.chunks():
        total = total + loss_fn(forward(params, f_us, f_them), score, result, wdl) * (k / n)
    return total


def hvp(params, trainable, batch, wdl, vec):
    """H v for the mean loss over the whole batch, accumulated chunk by chunk."""
    out = [torch.zeros_like(p) for p in trainable]
    n = batch.raw.shape[0]
    for (f_us, f_them, score, result), k in batch.chunks():
        loss = loss_fn(forward(params, f_us, f_them), score, result, wdl) * (k / n)
        grads = torch.autograd.grad(loss, trainable, create_graph=True)
        dot = sum((g * v).sum() for g, v in zip(grads, vec))
        hv = torch.autograd.grad(dot, trainable)
        for o, h in zip(out, hv):
            o += h.detach()
    return out


def power_method(params, trainable, batch, wdl, iters, seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    vec = [torch.randn(p.shape, generator=g).to(p.device) for p in trainable]
    norm = math.sqrt(sum((v * v).sum().item() for v in vec))
    vec = [v / norm for v in vec]
    history, lam = [], 0.0
    for _ in range(iters):
        hv = hvp(params, trainable, batch, wdl, vec)
        lam = sum((h * v).sum().item() for h, v in zip(hv, vec))       # Rayleigh quotient
        history.append(lam)
        norm = math.sqrt(sum((h * h).sum().item() for h in hv))
        if norm == 0:
            break
        vec = [h / norm for h in hv]
    return lam, history


def lambda_max(base, mode, batch, wdl, iters, which, valid, seed=0):
    Wq, info = quantize(base[0], mode, valid)
    params = [Wq.clone().requires_grad_(True)] + [p.clone().requires_grad_(which == "all") for p in base[1:]]
    trainable = params if which == "all" else params[:1]
    lam, hist = power_method(params, trainable, batch, wdl, iters, seed)
    with torch.no_grad():
        loss = loss_of(params, batch, wdl).item()
    return {"lambda_max": lam, "history": hist, "loss": loss, **info}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--net", default=DEFAULT_NET)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--qa", type=int, default=101)
    ap.add_argument("--qb", type=int, default=160)
    ap.add_argument("--data", nargs="+", required=True, help="training data files (first --positions are used)")
    ap.add_argument("--positions", type=int, default=1_000_000)
    ap.add_argument("--chunk", type=int, default=16384)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--wdl", type=float, default=0.1, help="loss blend (linrock's final stage-2 value)")
    ap.add_argument("--params", default="all", choices=["all", "ft"])
    ap.add_argument("--device", default=default_device())
    ap.add_argument("--out", default=os.path.join(HERE, "..", "results", "hessian.json"))
    args = ap.parse_args()
    dev = torch.device(args.device)

    files = bota_train.expand(args.data)
    raw, need = [], args.positions * RECORD_BYTES
    for path in files:                                   # the first --positions records, in file order
        if need <= 0:
            break
        if path.endswith(".zst"):
            import subprocess
            data = subprocess.run(f"zstd -dc '{path}' | head -c {need}", shell=True, capture_output=True).stdout
        else:
            with open(path, "rb") as f:
                data = f.read(need)
        raw.append(np.frombuffer(data, np.uint8))
        need -= len(data)
    raw = torch.from_numpy(np.concatenate(raw)[: args.positions * RECORD_BYTES].copy()).view(-1, RECORD_BYTES)
    batch = Batch(raw, args.chunk, dev)
    base = [p.to(dev) for p in load_bullet_nnue(args.net, args.hidden, args.qa, args.qb)]
    valid = torch.from_numpy(reachable_mask()).to(dev)
    with torch.no_grad():
        base[0][:, ~valid] = 0.0
    print(f"network {args.net} (HL {args.hidden}), {raw.shape[0]:,} positions, wdl {args.wdl}, "
          f"{args.iters} power iterations, Hessian w.r.t. {args.params} parameters, {dev}", flush=True)
    res = {"net": args.net, "positions": raw.shape[0], "wdl": args.wdl, "iters": args.iters, "params": args.params}
    for mode in ("float", "ternary", "binary"):
        t0 = time.time()
        res[mode] = lambda_max(base, mode, batch, args.wdl, args.iters, args.params, valid)
        conv = res[mode]["history"]
        rel = abs(conv[-1] - conv[-2]) / max(abs(conv[-1]), 1e-30) if len(conv) > 1 else float("nan")
        res[mode]["last_relative_change"] = rel
        print(f"{mode:8s} lambda_max {res[mode]['lambda_max']:.6g}  loss {res[mode]['loss']:.6f}  "
              f"(last iteration changed it by {rel:.1e}; {time.time() - t0:.0f} s)", flush=True)
    for mode in ("ternary", "binary"):
        res[f"ratio_{mode}_to_float"] = res[mode]["lambda_max"] / res["float"]["lambda_max"]
    print(f"\nratio ternary / float {res['ratio_ternary_to_float']:.2f}, binary / float "
          f"{res['ratio_binary_to_float']:.2f}  (BinaryBERT: binary / float ~ 15)")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    print(f"written {args.out}")


if __name__ == "__main__":
    main()
