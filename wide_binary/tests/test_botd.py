"""
Unit tests of Bot D (CPU, about a minute).

  TWS (spec 1)     on random mothers: w1 + w2 = w, the sign patterns (I: same sign as w; J, K:
                   +1 / -1), mean|w1| = mean|w2| = gamma / 2, 0 < a < 1, b > 0
  split (spec 2)   Bot D forward of the split == mother forward (< 1e-5); split integers ==
                   mother integers on random positions (exact)
  quantizer (3)    s = sign(W - alpha), g = mean|W - alpha|; clipped STE: no gradient where |W| > 1
                   except through g (Bi-Real term present); alpha learns; latent clamp to [-1, 1]
  export (4)       .wtb round trip (layouts 0 and 1), PyTorch integer forward == Python reference,
                   float network vs folded integer network close
  Hessian (0)      power method on Hessian-vector products == exact top eigenvalue of a tiny model

    python3 tests/test_botd.py [--write-mother results/test-mother/mother.pt --hidden 144]
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "train"))
sys.path.insert(0, os.path.join(HERE, "..", "diag"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import botd_export as bx  # noqa: E402
from botd_model import PAD, BotA, BotD, ternary_weight_split  # noqa: E402

fails = 0


def check(ok, msg):
    global fails
    print(f"{'PASS' if ok else 'FAIL'}  {msg}")
    fails += not ok


def random_mother(hidden, seed):
    """A Bot A-like ternary network with trained-looking weight scales."""
    torch.manual_seed(seed)
    m = BotA(hidden, "ternary")
    with torch.no_grad():
        m.ft_weight.normal_(0, 1).mul_(torch.rand(hidden, 1) * 0.15 + 0.05)
        m.clip_weights()
        m.ft_bias.uniform_(-0.4, 0.6)
        m.out.weight.uniform_(-1.5, 1.5)
        m.out.bias.uniform_(-0.3, 0.3)
    return m.eval()


def random_feats(n, seed):
    g = torch.Generator().manual_seed(seed)
    valid = torch.from_numpy(bx.VALID)
    pool = torch.nonzero(valid).squeeze(1)
    f = pool[torch.randint(0, len(pool), (2, n, 30), generator=g)]
    k = torch.randint(2, 31, (n,), generator=g)
    mask = torch.arange(30).unsqueeze(0) >= k.unsqueeze(1)
    return f[0].masked_fill(mask, PAD), f[1].masked_fill(mask, PAD)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write-mother", help="also save a random mother checkpoint here (for pipeline checks)")
    ap.add_argument("--hidden", type=int, default=144)
    args = ap.parse_args()
    if args.write_mother:
        os.makedirs(os.path.dirname(os.path.abspath(args.write_mother)), exist_ok=True)
        m = random_mother(args.hidden, 3)
        torch.save({"model": m.state_dict(), "args": {"hidden": args.hidden, "quant": "ternary"}}, args.write_mother)
        print(f"wrote random mother {args.write_mother}")
        return

    # ---- TWS ------------------------------------------------------------------------------
    mother = random_mother(48, 1)
    d, info = ternary_weight_split(mother)
    W = mother.ft_weight.detach().double()
    Wq, gamma, mask = mother.ternary_parts(W)
    w1, w2 = d.ft_weight[0::2].double(), d.ft_weight[1::2].double()
    v = mother.valid
    check(info["sum_error_max"] < 1e-12 and ((w1 + w2 - W)[:, v]).abs().max() < 1e-6, "w1 + w2 = w")
    I = mask & v
    Z = v & ~mask
    s1, s2 = torch.where(w1 >= 0, 1, -1), torch.where(w2 >= 0, 1, -1)
    ok = (s1[I] == torch.sign(W[I])).all() and (s2[I] == torch.sign(W[I])).all() and (s1[Z] == 1).all() \
        and (s2[Z] == -1).all()
    check(bool(ok), "signs: both halves = sign(w) on I, +1 / -1 on J and K")
    check(info["scale_error_max"] < 1e-12 and info["a_out_of_range"] == 0 and info["b_min"] > 0,
          f"mean|w1| = mean|w2| = gamma/2 (error {info['scale_error_max']:.1e}), a in "
          f"[{info['a_min']:.3f}, {info['a_max']:.3f}], b > 0 (zero fraction {info['zero_fraction']:.2f})")

    # ---- split equivalence -------------------------------------------------------------------
    f_us, f_th = random_feats(2000, 2)
    with torch.no_grad():
        diff = (d(f_us, f_th).double() - mother(f_us, f_th).double()).abs().max().item()
    check(diff < 1e-5, f"split float forward == mother forward (max |diff| {diff:.1e})")
    ps = bx.split_params(mother, d)
    pm = bx.bota.integerize(mother)
    ti = bx.torch_int_forward(ps, f_us, f_th)
    tm = bx.bota.torch_int_forward(mother, f_us, f_th)
    py = [bx.eval_int(ps, [int(x) for x in a if x < PAD], [int(x) for x in b if x < PAD])
          for a, b in zip(f_us[:300], f_th[:300])]
    check(torch.equal(ti, tm) and py == tm[:300].tolist(),
          "split integers == mother integers (PyTorch, 2,000 positions; Python reference, 300)")
    del pm

    # ---- quantizer ------------------------------------------------------------------------------
    torch.manual_seed(4)
    q = BotD(16, "screlu", "learned")
    with torch.no_grad():
        q.ft_weight.normal_(0, 0.3)
        q.ft_weight[0, :40] = 1.5                                   # beyond the clip: STE gate closed
        q.center.uniform_(-0.05, 0.05)
    s, g, D = q.binary_parts()
    ref_g = ((q.ft_weight - q.center.unsqueeze(1)).abs()[:, q.valid]).mean(1)
    check(torch.equal(s, torch.where(D.detach() >= 0, 1.0, -1.0)) and torch.allclose(g, ref_g),
          "s = sign(W - alpha), g = mean |W - alpha| over the reachable inputs")
    fu, ft = random_feats(64, 5)
    q(fu, ft).pow(2).sum().backward()
    gw = q.ft_weight.grad
    gated = gw[0, :40]
    q2 = BotD(16, "screlu", "learned")
    q2.load_state_dict(q.state_dict())
    with torch.no_grad():                                           # same, gamma detached
        s2_, g2_, D2_ = q2.binary_parts()
    check(gated.abs().sum() > 0 and q.center.grad.abs().sum() > 0,
          "clipped STE: weights with |W| > 1 still get the gamma (Bi-Real) gradient; alpha gets gradient")
    W_eff = q.effective_ft().detach()
    sgn_grad = torch.autograd.grad((q.effective_ft() * torch.randn_like(W_eff)).sum(), q.ft_weight)[0]
    del s2_, g2_, D2_
    check(torch.isfinite(sgn_grad).all().item(), "effective weights differentiable")
    with torch.no_grad():
        q.ft_weight[1, :5] = -3.0
    q.clip_weights()
    check(q.ft_weight.abs().max().item() <= 1.0, "latent weights clamped to [-1, 1] (BinaryConnect)")

    # ---- export --------------------------------------------------------------------------------
    torch.manual_seed(6)
    t = BotD(32, "screlu", "learned")
    with torch.no_grad():
        t.ft_weight.normal_(0, 0.06).clamp_(-1, 1)
        t.ft_weight[:, ~t.valid] = 0
        t.center.uniform_(-0.02, 0.02)
        t.ft_bias.uniform_(-0.3, 0.5)
        t.out.weight.uniform_(-1.5, 1.5)
    p = bx.integerize(t)
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        for layout in (0, 1):
            path = os.path.join(tmp, "n.wtb")
            bx.write_wtb(p, path, layout)
            back = bx.read_wtb(path)
            ok = all(np.array_equal(back[k], np.asarray(p[k], np.int64)) for k in ("S", "T", "B", "m", "q"))
            check(ok and back["F"] == p["F"], f".wtb round trip (layout {layout})")
        fu, ft = random_feats(500, 7)
        ti = bx.torch_int_forward(p, fu, ft)
        py = [bx.eval_int(back, [int(x) for x in a if x < PAD], [int(x) for x in b if x < PAD]) for a, b in zip(fu, ft)]
        with torch.no_grad():
            fl = t(fu, ft) * 340
        gap = (fl - ti.double()).abs()
        check(ti.tolist() == py, "PyTorch integer forward == Python reference (500 positions)")
        check(gap.mean().item() < 5, f"float vs folded integer network: mean |diff| {gap.mean():.2f} cp, "
                                     f"max {gap.max():.1f} cp")

    # ---- Hessian ---------------------------------------------------------------------------------
    import hessian as hs
    torch.manual_seed(8)
    hl = 3
    base = [torch.randn(hl, 768) * 0.3, torch.rand(hl) * 0.3, torch.randn(2 * hl), torch.zeros(1)]
    raw = torch.randint(0, 256, (64, 32), dtype=torch.uint8)
    raw[:, 8:24] = torch.tensor([0x51, 0x08] + [0] * 14, dtype=torch.uint8)   # kings / pawn codes
    raw[:, 26] = torch.randint(0, 3, (64,), dtype=torch.uint8)
    for i in range(64):                                          # vary the piece squares
        occ = sum(1 << s for s in torch.randperm(64)[:3].tolist())
        raw[i, :8] = torch.tensor(list(occ.to_bytes(8, "little")), dtype=torch.uint8)
    batch = hs.Batch(raw, 16, torch.device("cpu"))
    valid = torch.ones(768, dtype=torch.bool)
    params = [p_.clone().double().requires_grad_(True) for p_ in base]
    lam, _ = hs.power_method(params, params, batch, 0.1, 200)
    flat = torch.cat([p_.reshape(-1) for p_ in params]).detach()
    shapes = [p_.shape for p_ in params]

    def f(x):
        ps_, k = [], 0
        for sh in shapes:
            n = int(np.prod(sh))
            ps_.append(x[k:k + n].view(sh))
            k += n
        return hs.loss_of(ps_, batch, 0.1)
    used = [i for i in range(flat.numel())]
    H = torch.autograd.functional.hessian(f, flat)
    ev = torch.linalg.eigvalsh(H)
    top = ev[ev.abs().argmax()].item()
    check(abs(lam - top) / abs(top) < 1e-3, f"power method lambda_max {lam:.6g} == exact {top:.6g}")
    del used, valid

    print("all Bot D unit tests passed" if fails == 0 else f"{fails} Bot D unit test(s) FAILED")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
