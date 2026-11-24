"""
Unit tests of the Bot B training pieces (CPU, seconds):

  quantizer (spec item 3)
    - exact 3:4: every reachable block has exactly one zero, at the smallest |w|
    - signs of the other three = sign of the latent weight
    - gamma_i = mean |w| of the surviving entries (reachable blocks only)
    - the mask follows the latent weights (quant-then-mask): changing one weight's
      magnitude moves the zero
  dual STE: the gradient reaches every latent weight, masked ones included, and equals
    the gradient w.r.t. the effective weights (identity estimator)
  Arenas (spec item 4): output = x @ (Wq gamma)^T + lambda x @ W^T + b, and the
    schedule: 1 -> 0 in stage 1, 0.3 -> 0 in stage 2, exactly 0 on the last batch
  B' (ablation b): at most 3 nonzero per block, never more than the 3:4 mask keeps,
    below-threshold entries zeroed
  file formats (spec item 5): .wts round trip (codes, T, beta, q), exactly 1.25 bits per
    weight in the block section, decode table = the C loader's, B' .wtn round trip

    python3 tests/test_quantizer.py
"""
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "train"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from sherry_model import N_BLOCKS, N_IN, PAD768, BotB, block_reachable, remap_table  # noqa: E402
import sherry_export as sx  # noqa: E402
from train_sherry import lambda_at  # noqa: E402

fails = 0


def check(ok, msg):
    global fails
    print(f"{'PASS' if ok else 'FAIL'}  {msg}")
    fails += not ok


def random_model(hl=32, quant="sherry", seed=0):
    torch.manual_seed(seed)
    m = BotB(hl, quant)
    with torch.no_grad():
        m.ft_weight.normal_(0, 0.05)
        m.clip_weights()
        m.ft_bias.uniform_(-0.3, 0.3)
        m.out.weight.uniform_(-1.5, 1.5)
    return m


def batch(n=64, seed=0):
    g = torch.Generator().manual_seed(seed)
    f_us = torch.randint(0, 768, (n, 30), generator=g)
    f_them = torch.randint(0, 768, (n, 30), generator=g)
    f_us[:, 20:] = PAD768
    f_them[:, 20:] = PAD768
    return f_us, f_them


def main():
    br = torch.from_numpy(block_reachable())

    # ---- quantizer -------------------------------------------------------------------
    m = random_model()
    Wq, gamma, mask, zpos = m.quant_parts()
    W = m.ft_weight.detach()
    hl = m.hidden
    blocks = Wq.view(hl, N_BLOCKS, 4)[:, br]
    check(((blocks == 0).sum(-1) == 1).all().item(), "3:4: exactly one zero in every reachable block")
    a = W.abs().view(hl, N_BLOCKS, 4)[:, br]
    zeroed = torch.gather(a, -1, zpos[:, br].unsqueeze(-1)).squeeze(-1)
    check(torch.equal(zeroed, a.min(-1).values), "the zero is at the smallest |w| of the block")
    nz = Wq != 0
    check(torch.equal(Wq[nz], torch.where(W[nz] >= 0, 1.0, -1.0)), "surviving entries = sign(latent)")
    g_ref = torch.stack([W[i][mask[i]].abs().mean() for i in range(hl)])
    check(torch.allclose(gamma, g_ref) and mask[:, ~m.valid].sum() == 0,
          "gamma = mean |w| of the surviving reachable entries")
    with torch.no_grad():                                  # quant-then-mask: the zero follows the weights
        i, b = 3, 10
        j_old = int(zpos[i, b])
        j_new = (j_old + 1) % 4
        m.ft_weight[i, 4 * b + j_new] = 1e-6
    check(int(m.quant_parts()[3][i, b]) == j_new, "the mask is recomputed from the latent weights")

    # ---- dual STE ----------------------------------------------------------------------
    m = random_model(seed=1)
    m.set_lambda(0.0)
    f_us, f_them = batch()
    W_eff = m.effective_ft()
    W_eff.retain_grad()
    table = torch.cat([W_eff.t(), W_eff.new_zeros(1, hl)], 0)
    a_us = F.embedding_bag(m.remap[f_us], table, mode="sum", padding_idx=N_IN) + m.ft_bias
    a_th = F.embedding_bag(m.remap[f_them], table, mode="sum", padding_idx=N_IN) + m.ft_bias
    out = m.out(torch.cat([m.act(a_us), m.act(a_th)], 1)).squeeze(1)
    out.pow(2).sum().backward()
    g = m.ft_weight.grad
    _, _, mask, _ = m.quant_parts()
    masked_with_grad = ((g != 0) & ~mask & m.valid).sum().item()
    check(torch.allclose(g, W_eff.grad), "identity STE: dL/dW (latent) == dL/dW_eff")
    check(masked_with_grad > 0, f"masked (zeroed) latent weights receive gradient ({masked_with_grad} of them here)")
    check(torch.allclose(out, m(f_us, f_them)), "model forward == explicit forward")

    # ---- Arenas --------------------------------------------------------------------------
    m = random_model(seed=2)
    lam = 0.37
    m.set_lambda(lam)
    with torch.no_grad():
        Wq, gamma, _, _ = m.quant_parts()
        x = torch.zeros(64, N_IN)
        f_us, f_them = batch(seed=3)
        idx = m.remap[f_us]
        for r in range(64):
            for c in idx[r]:
                if c < N_IN:
                    x[r, c] += 1
        acc_ref = x @ (Wq * gamma.unsqueeze(1)).t() + lam * x @ m.ft_weight.t() + m.ft_bias
        W = m.effective_ft()
        table = torch.cat([W.t(), W.new_zeros(1, hl)], 0)
        acc = F.embedding_bag(idx, table, mode="sum", padding_idx=N_IN) + m.ft_bias
    check(torch.allclose(acc, acc_ref, atol=1e-5), "Arenas: acc = x (Wq gamma)^T + lambda x W^T + b")
    n = 1000
    s1 = [lambda_at(t, n, 1.0, "cosine") for t in range(1, n + 1)]
    s2 = [lambda_at(t, n, 0.3, "cosine") for t in range(1, n + 1)]
    check(abs(s1[0] - 1.0) < 1e-4 and s1[-1] == 0.0 and abs(s2[0] - 0.3) < 1e-4 and s2[-1] == 0.0
          and all(x >= y for x, y in zip(s1, s1[1:])),
          "lambda schedule: cosine 1 -> 0 (stage 1), 0.3 -> 0 (stage 2), exactly 0 on the last batch")

    # ---- B' -------------------------------------------------------------------------------
    mb = random_model(quant="atmost3", seed=4)
    ms = random_model(quant="sherry", seed=4)
    Wq_b, _, mask_b, _ = mb.quant_parts()
    _, _, mask_s, _ = ms.quant_parts()
    per_block = (Wq_b.view(hl, N_BLOCKS, 4) != 0).sum(-1)
    absW = mb.ft_weight.detach().abs()
    delta = 0.75 * (absW * mb.valid).sum(1) / mb.valid.sum()
    check(per_block.max().item() <= 3 and (mask_b & ~mask_s).sum().item() == 0,
          "B': at most 3 of 4, and only entries the 3:4 mask keeps")
    check(((absW <= delta.unsqueeze(1)) & mask_b).sum().item() == 0 and (per_block[:, br] < 3).any().item(),
          f"B': entries at or below 0.75 * mean|w| are zeroed (z = {1 - mask_b[:, mb.valid].float().mean():.3f})")

    # ---- file formats -----------------------------------------------------------------------
    with tempfile.TemporaryDirectory() as d:
        m = random_model(hl=48, seed=5)
        p = sx.integerize(m)
        path = os.path.join(d, "n.wts")
        size = sx.write_wts(p, path)
        back = sx.read_wts(path)
        ok = (np.array_equal(back["Wq"], p["Wq"].astype(np.int64)) and np.array_equal(back["T"], p["T"])
              and np.array_equal(back["beta"], p["beta"]) and np.array_equal(back["q"], p["q"])
              and (back["Bq"], back["M"], back["SH"]) == (p["Bq"], p["M"], p["SH"]))
        check(ok, ".wts round trip (ternary weights, T, beta, q, output scale)")
        block_bytes = size - 20 - 6 * 48
        check(block_bytes * 8 == N_IN * 48 * 1.25, f"block section = exactly 1.25 bits/weight ({block_bytes} B)")
        codes = np.arange(32)
        plus, minus = sx.decode_table()
        ok = all(bin(int(plus[c] | minus[c])).count("1") == 3 and plus[c] & minus[c] == 0
                 and not (plus[c] | minus[c]) >> (c & 3) & 1 for c in codes)
        check(ok, "32-entry decode table: 3 nonzero, disjoint +/- nibbles, zero at the coded position")
        check(np.array_equal(sx.codes_from_wq(sx.wq_from_codes(np.tile(codes, (8, 6))[:, :N_BLOCKS])),
                             np.tile(codes, (8, 6))[:, :N_BLOCKS]), "all 32 codes encode/decode")
        check(sx.check_blocks(p)["every_block_one_zero"], "exported network: every block has exactly one zero")
        mb = random_model(hl=48, quant="atmost3", seed=6)
        pb = sx.integerize(mb)
        path = os.path.join(d, "b.wtn")
        for layout in (0, 2):
            sx.bota.write_wtn(pb, path, layout)
            check(np.array_equal(sx.bota.read_wtn(path)["Wq"], pb["Wq"].astype(np.int64)),
                  f"B' .wtn round trip (Bot A layout {layout})")
        f_us, f_them = batch(seed=7)
        possible = torch.from_numpy(remap_table() >= 0)              # [769], removed inputs -> PAD
        f_us = torch.where(possible[f_us], f_us, PAD768)
        f_them = torch.where(possible[f_them], f_them, PAD768)
        ti = sx.torch_int_forward(m, f_us, f_them).tolist()
        py = []
        for r in range(f_us.shape[0]):
            us = [int(v) for v in f_us[r] if v < 768]
            th = [int(v) for v in f_them[r] if v < 768]
            py.append(sx.eval_int(back, us, th))
        check(ti == py, "PyTorch integer forward == Python reference read back from the .wts")

    print("all unit tests passed" if fails == 0 else f"{fails} unit test(s) FAILED")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
