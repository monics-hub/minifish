"""
Spec item 6: diagnostics of a fine-tuned Bot D (optionally next to its split starting point).

  weights    fraction of the inputs where the two halves of a neuron have opposite signs
             (= still cancel; right after the split this is the mother's zero fraction),
             per neuron: mean, min, max and a histogram
  positions  on real positions: for every (position, neuron) the two half contributions
             g1 S1 and g2 S2 (S = sum of the half's signs over the active inputs);
             fraction where they have opposite signs (still cancel), and the mean over neurons
             of the correlation between S1 and S2 across positions
  latent     histogram of the latent weights W - alpha (reachable inputs), share at the clamp
             +-1 and near 0 (weights that flip easily)

    python3 diag/halves.py results/runs/botd-hl288-seed1/final.pt [--split results/split/x/split.pt]
        [--data /data/S2/...bullet.bin] [--positions 20000] [--out <dir>/halves.json]
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "train"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import botd_export as bx  # noqa: E402
from botd_model import ascii_histogram  # noqa: E402
from data import RECORD_BYTES, decode  # noqa: E402


@torch.no_grad()
def analyse(model, feats):
    s, g, D = model.binary_parts()
    v = model.valid
    w_cancel = (s[0::2][:, v] != s[1::2][:, v]).float().mean(1).numpy()
    out = {"weights_cancel_mean": float(w_cancel.mean()), "weights_cancel_min": float(w_cancel.min()),
           "weights_cancel_max": float(w_cancel.max()),
           "weights_cancel_hist": np.histogram(w_cancel, bins=20, range=(0, 1))[0].tolist()}
    if feats is not None:
        f_us = feats
        table = torch.cat([s.t(), s.new_zeros(1, s.shape[0])], 0)               # [769, W]
        S = torch.nn.functional.embedding_bag(f_us, table, mode="sum", padding_idx=768)   # [B, W]
        c1, c2 = S[:, 0::2] * g[0::2], S[:, 1::2] * g[1::2]
        opposite = ((c1 * c2) < 0).float().mean().item()
        x, y = S[:, 0::2], S[:, 1::2]
        xc, yc = x - x.mean(0), y - y.mean(0)
        corr = (xc * yc).mean(0) / (xc.std(0, unbiased=False) * yc.std(0, unbiased=False)).clamp(min=1e-9)
        out.update({"positions": int(f_us.shape[0]), "positions_cancel_frac": opposite,
                    "half_correlation_mean": corr.mean().item(), "half_correlation_min": corr.min().item(),
                    "half_correlation_max": corr.max().item()})
    lat = D[:, v].numpy().reshape(-1)
    lim = float(max(np.percentile(np.abs(lat), 99.9), 1e-3))
    text, counts, edges = ascii_histogram(lat, -lim, lim)
    out.update({"latent_hist": {"counts": counts, "edges": edges}, "latent_at_clamp": float((np.abs(
        model.ft_weight[:, v].numpy()) >= 1 - 1e-6).mean()), "latent_near_zero": float((np.abs(lat) < 0.01).mean()),
        "latent_absmean": float(np.abs(lat).mean())})
    return out, text


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint")
    ap.add_argument("--split", help="the split.pt it started from (for comparison)")
    ap.add_argument("--data", help="a .bullet.bin file for the position statistics")
    ap.add_argument("--positions", type=int, default=20000)
    ap.add_argument("--out")
    args = ap.parse_args()
    feats = None
    if args.data:
        need = args.positions * RECORD_BYTES
        if args.data.endswith(".zst"):
            import subprocess
            raw = subprocess.run(f"zstd -dc '{args.data}' | head -c {need}", shell=True, capture_output=True).stdout
        else:
            with open(args.data, "rb") as f:
                raw = f.read(need)
        feats = decode(torch.frombuffer(bytearray(raw), dtype=torch.uint8).view(-1, RECORD_BYTES))[0]
    res = {}
    for name, path in (("split", args.split), ("finetuned", args.checkpoint)):
        if not path:
            continue
        r, text = analyse(bx.load_model(path), feats)
        res[name] = r
        print(f"== {name}: {path}")
        print(f"weights where the halves cancel: mean {r['weights_cancel_mean']:.3f} "
              f"(min {r['weights_cancel_min']:.3f}, max {r['weights_cancel_max']:.3f})")
        if feats is not None:
            print(f"positions x neurons where the half contributions cancel: {r['positions_cancel_frac']:.3f}; "
                  f"correlation of the half sums S1, S2: mean {r['half_correlation_mean']:.3f} "
                  f"(min {r['half_correlation_min']:.3f}, max {r['half_correlation_max']:.3f})")
        print(f"latent W - alpha: mean |.| {r['latent_absmean']:.4f}, at the clamp {r['latent_at_clamp']:.4f}, "
              f"|.| < 0.01 {r['latent_near_zero']:.4f}")
        print(text)
    out = args.out or os.path.join(os.path.dirname(os.path.abspath(args.checkpoint)), "halves.json")
    with open(out, "w") as f:
        json.dump(res, f, indent=2)
    print(f"written {out}")


if __name__ == "__main__":
    main()
