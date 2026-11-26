"""
Remove neurons from a trained Bot A checkpoint so its submission fits 64 KiB, without retraining.
A removed neuron keeps its slot (HL does not change) but all its weights become zero, so its
bit planes compress to almost nothing and it adds nothing to the eval.

    python3 train/prune.py CK --out CK2 --val-data FILE [--drop-dead] [--drop N] [--val 65536]

--drop-dead   remove the neurons whose int8 output weights are 0 in both halves. The engine
              multiplies their activation by 0, so this is LOSSLESS (same integer eval).
--drop N      also remove the N least important live neurons. Importance of neuron i =
              |v_us,i| * mean(c_us,i^2) + |v_them,i| * mean(c_them,i^2) on the validation
              positions (v = folded output weight, c = activation): its average share of the eval.
              Lossy: the report gives the validation loss before and after.
Writes CK2 (same format, args kept) and CK2's .prune.json report.
"""
import argparse
import json
import os

import numpy as np
import torch

from export import integerize, load_model
from health import int_forward, read_positions
from data import decode
from model import EVAL_SCALE, LOSS_POW


@torch.no_grad()
def val_loss(model, val, p=None):
    f_us, f_them, score, _ = val
    target = torch.sigmoid(score.double() / EVAL_SCALE)
    if p is None:
        pred = torch.cat([model(f_us[i:i + 8192], f_them[i:i + 8192]).double() for i in range(0, len(score), 8192)])
        sp = torch.sigmoid(pred)
    else:
        iv = torch.cat([int_forward(p, f_us[i:i + 8192], f_them[i:i + 8192]).double() for i in range(0, len(score), 8192)])
        sp = torch.sigmoid(iv / EVAL_SCALE)
    return (sp - target).abs().pow(LOSS_POW).mean().item()


@torch.no_grad()
def importance(model, val):
    f_us, f_them, _, _ = val
    hl = model.hidden
    c2_us = torch.zeros(hl, dtype=torch.float64)
    c2_them = torch.zeros(hl, dtype=torch.float64)
    for i in range(0, f_us.shape[0], 8192):
        a_us, a_them, ceil = model.accumulators(f_us[i:i + 8192], f_them[i:i + 8192])
        c2_us += model.act(a_us, ceil).double().sum(0)
        c2_them += model.act(a_them, ceil).double().sum(0)
    w = model.out.weight.reshape(-1).double()
    return (w[:hl].abs() * c2_us + w[hl:].abs() * c2_them) / f_us.shape[0]


@torch.no_grad()
def remove(model, idx):
    hl = model.hidden
    for i in idx:
        model.ft_weight[i] = 0.0
        model.ft_bias[i] = 0.0
        model.out.weight[0, i] = 0.0
        model.out.weight[0, hl + i] = 0.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint")
    ap.add_argument("--out", required=True)
    ap.add_argument("--val-data", required=True, help="a .bullet.bin(.zst) file: its first --val positions")
    ap.add_argument("--val", type=int, default=65536)
    ap.add_argument("--drop-dead", action="store_true")
    ap.add_argument("--drop", type=int, default=0)
    args = ap.parse_args()

    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = load_model(args.checkpoint)
    val = decode(read_positions(args.val_data, args.val))
    p0 = integerize(model)
    before = {"val_loss_float": val_loss(model, val), "val_loss_int": val_loss(model, val, p0)}
    hl = model.hidden
    q = p0["q"].astype(np.int64)
    already = [i for i in range(hl) if not model.ft_weight[i].any() and model.out.weight[0, i] == 0
               and model.out.weight[0, hl + i] == 0]
    dead = [i for i in range(hl) if q[i] == 0 and q[hl + i] == 0 and i not in already] if args.drop_dead else []
    remove(model, dead)
    imp = importance(model, val)
    gone = set(already) | set(dead)
    live = [i for i in np.argsort(imp.numpy()) if i not in gone]
    lossy = [int(i) for i in live[:args.drop]]
    remove(model, lossy)
    p1 = integerize(model)
    after = {"val_loss_float": val_loss(model, val), "val_loss_int": val_loss(model, val, p1)}
    if dead and not lossy:                     # lossless by construction: check it
        f_us, f_them, _, _ = val
        a = int_forward(p0, f_us[:8192], f_them[:8192])
        b = int_forward(p1, f_us[:8192], f_them[:8192])
        assert torch.equal(a, b), "removing zero-output neurons changed the integer eval"
    ck["model"] = model.state_dict()
    torch.save(ck, args.out)
    rep = {"checkpoint": args.checkpoint, "out": args.out, "hidden": hl, "already_removed": len(already),
           "removed_dead": len(dead), "removed_lossy": len(lossy), "lossy_neurons": lossy,
           "live_neurons": hl - len(gone) - len(lossy), "before": before, "after": after}
    with open(os.path.splitext(args.out)[0] + ".prune.json", "w") as f:
        json.dump(rep, f, indent=2)
    print(json.dumps({k: v for k, v in rep.items() if k != "lossy_neurons"}, indent=1))


if __name__ == "__main__":
    main()
