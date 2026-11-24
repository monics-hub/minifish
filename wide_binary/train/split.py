"""
Spec item 1: ternary weight splitting of a trained Bot A ("mother") into Bot D's
binary starting point.

    python3 train/split.py <mother stage2-final.pt> --out results/split/<name> [--center learned]

Writes to --out:
    split.pt     Bot D checkpoint (latent halves w1, w2 per Eqs. 6-8, mother biases and output layer)
    split.wtb    the split network, exported from the MOTHER's integers (bit-exact to the mother)
    mother.wtn   the mother itself (Bot A format), for the equivalence test and matches
    split.json   TWS statistics (a, b ranges, scale and sum errors, zero fraction, sizes)
"""
import argparse
import json
import os

import torch

import botd_export as bx
from botd_model import ternary_weight_split

WB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mother", help="Bot A checkpoint (ternary)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--center", default="learned", choices=["learned", "mean", "none"])
    ap.add_argument("--layout", type=int, default=0, choices=[0, 1], help="layout of split.wtb")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    mother = bx.load_mother(args.mother)
    d, info = ternary_weight_split(mother, args.center)
    torch.save({"model": d.state_dict(), "args": {"mother_hidden": d.mother_hidden, "activation": d.activation,
                                                  "center": args.center, "clipped_ste": True,
                                                  "mother": os.path.relpath(os.path.abspath(args.mother), WB)}, "tws": info},
               os.path.join(args.out, "split.pt"))
    pm = bx.bota.integerize(mother)
    bx.bota.write_wtn(pm, os.path.join(args.out, "mother.wtn"), 0)
    info["split_wtb"] = bx.export(bx.split_params(mother, d), os.path.join(args.out, "split.wtb"), args.layout)
    info["mother_wtn"] = bx.bota.stats(pm, os.path.join(args.out, "mother.wtn"))
    with open(os.path.join(args.out, "split.json"), "w") as f:
        json.dump(info, f, indent=2)
    for k, v in info.items():
        if not isinstance(v, dict):
            print(f"{k:20s} {v}")
    print(f"split.wtb: {info['split_wtb']['file_bytes']:,} B, halves cancel on "
          f"{info['split_wtb']['halves_cancel_frac']:.3f} of the weights (= mother zero fraction)")
    if info["a_out_of_range"]:
        print(f"WARNING: {info['a_out_of_range']} rows had a outside (0, 1); clamped (their latent halves "
              f"do not reproduce the mother exactly)")
    print(f"wrote {args.out}/split.pt, split.wtb, mother.wtn, split.json")


if __name__ == "__main__":
    main()
