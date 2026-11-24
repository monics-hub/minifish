"""
Unit tests of the training pieces (no training is run):
  1. quantizer forward: Wq in {-1,0,+1}, delta = 0.75 mean|W|, gamma = mean surviving |W|,
     unreachable inputs zero
  2. quantizer backward: autograd gradient == the analytic straight-through gradient
     plus the magnitude-aware term through gamma (spec item 2)
  3. data decoding on the GPU path == training/pytorch/bulletdata.py (the reader that
     was fidelity-verified against linrock's shipped network), on real data
  4. export-aware forward is closer to the integer network than the plain forward

    python3 tests/test_train_parts.py [--data ../training/data/*.bullet.bin]
"""
import argparse
import glob
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "train"))
sys.path.append(os.path.join(HERE, "..", "..", "training", "pytorch"))   # bulletdata.py only

import numpy as np  # noqa: E402
import torch  # noqa: E402

from data import PAD, decode, reachable_mask  # noqa: E402
from export import torch_int_forward  # noqa: E402
from model import EVAL_SCALE, BotA  # noqa: E402

failures = 0


def check(cond, msg):
    global failures
    print(("  ok    " if cond else "  FAIL  ") + msg)
    failures += 0 if cond else 1


def test_quantizer():
    print("quantizer")
    torch.manual_seed(0)
    m = BotA(64, "ternary")
    with torch.no_grad():
        m.ft_weight.normal_(0, 0.1)
        m.clip_weights()
    Wq, gamma, mask = m.ternary_parts()
    W = m.ft_weight.detach()
    valid = torch.from_numpy(reachable_mask())
    check(set(Wq.unique().tolist()) <= {-1.0, 0.0, 1.0}, "weights are ternary")
    absW = W.abs()[:, valid]
    delta = 0.75 * absW.mean(1, keepdim=True)
    check(torch.equal(mask[:, valid], absW > delta), "surviving set = |W| > 0.75 mean|W| (reachable inputs)")
    g_ref = (absW * (absW > delta)).sum(1) / (absW > delta).sum(1)
    check(torch.allclose(gamma, g_ref, rtol=1e-6), "gamma = mean |W| over survivors")
    check(bool((Wq[:, ~valid] == 0).all()) and bool((W[:, ~valid] == 0).all()), "unreachable inputs are zero")
    z = 1 - mask[:, valid].float().mean().item()
    check(0.2 < z < 0.8, f"zero fraction z = {z:.3f} for Gaussian weights")

    # gradient: L = sum(C * W_eff)
    C = torch.randn(64, 768)
    m.ft_weight.grad = None
    (C * m.effective_ft()).sum().backward()
    got = m.ft_weight.grad
    maskf = mask.float()
    through_gamma = (C * Wq).sum(1, keepdim=True) * torch.sign(W) * maskf / maskf.sum(1, keepdim=True)
    expect = C * gamma.unsqueeze(1).detach() + through_gamma
    check(torch.allclose(got, expect, atol=1e-6), "gradient = straight-through (C * gamma) + magnitude term via gamma")
    check(not torch.allclose(through_gamma, torch.zeros_like(through_gamma)), "the gamma term is not zero (not detached)")


def test_data(paths):
    print("data decoding")
    if not paths:
        print("  skip  no .bullet.bin files given")
        return
    from bulletdata import BulletData
    for path in paths:
        ref = BulletData(path)
        idx = np.arange(min(4096, len(ref)))
        stm, nstm, score, result = ref.batch(idx)
        raw = torch.from_numpy(np.fromfile(path, dtype=np.uint8, count=len(idx) * 32).reshape(-1, 32))
        f_us, f_them, s2, r2 = decode(raw)
        dense_us = torch.zeros(len(idx), 769)
        dense_us.scatter_(1, f_us, 1.0)
        dense_them = torch.zeros(len(idx), 769)
        dense_them.scatter_(1, f_them, 1.0)
        ok = (torch.equal(dense_us[:, :768], stm) and torch.equal(dense_them[:, :768], nstm)
              and torch.equal(s2, score) and torch.equal(r2, result))
        check(ok, f"{os.path.basename(path)}: {len(idx)} positions identical to bulletdata.py")


def test_export_aware():
    print("export-aware training forward")
    torch.manual_seed(3)
    errs = {}
    for aware in (False, True):
        torch.manual_seed(3)
        m = BotA(128, "ternary", export_aware=aware)
        with torch.no_grad():
            m.ft_weight.mul_(3)
            m.clip_weights()
            m.ft_bias.uniform_(-0.6, 0.6)
            m.out.weight.uniform_(-1.98, 1.98)
        f = torch.randint(0, 768, (512, 30))
        f[:, 25:] = PAD
        g = torch.randint(0, 768, (512, 30))
        g[:, 25:] = PAD
        with torch.no_grad():
            fl = m(f, g) * EVAL_SCALE
        it = torch_int_forward(m, f, g).double()
        errs[aware] = (fl.double() - it).abs().mean().item()
    check(errs[True] < errs[False], f"mean |float - integer| {errs[False]:.2f} cp -> {errs[True]:.2f} cp")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="*",
                    default=sorted(glob.glob(os.path.join(HERE, "..", "..", "training", "data", "*.bullet.bin"))))
    args = ap.parse_args()
    test_quantizer()
    test_data(args.data)
    test_export_aware()
    print("ALL PASS" if not failures else f"{failures} FAILURES")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
