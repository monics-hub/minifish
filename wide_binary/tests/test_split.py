"""
Spec item 2 (mandatory, before any fine-tuning): the split binary network evaluates
exactly like the mother ternary network.

On >= N positions (Bot A's random legal games from tricky FENs):
    integer : Bot D integer reference of split.wtb == Bot A integer reference of mother.wtn
              (bit for bit)
    float   : Bot D float forward of split.pt == Bot A float forward of the mother checkpoint
              (|difference| < 1e-5 in network output units)
    C       : with --engines, the Bot D engine built with split.wtb and the Bot A engine built with
              mother.wtn print identical evaluations at every ply (incremental and refreshed)

    python3 tests/test_split.py results/split/<name> [--engines <botd trace engine> <bota trace engine>]
"""
import argparse
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "train"))

import chess  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import botd_export as bx  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "bota_test_bitexact", os.path.join(HERE, "..", "..", "wide_ternary", "tests", "test_bitexact.py"))
bota_test = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bota_test)
from data import PAD, features_from_board  # noqa: E402


def positions(n, seed):
    games = bota_test.random_games(n, seed)
    feats = []
    for fen, moves in games:
        b = chess.Board(fen)
        feats.append(features_from_board(b))
        for u in moves:
            b.push_uci(u)
            feats.append(features_from_board(b))
    return games, feats


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("split_dir")
    ap.add_argument("--engines", nargs=2, metavar=("BOTD_TRACE", "BOTA_TRACE"))
    ap.add_argument("--positions", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    d = args.split_dir
    mother_ck = torch.load(os.path.join(d, "split.pt"), weights_only=False)["args"]["mother"]
    mother = bx.load_mother(os.path.join(HERE, "..", mother_ck))      # stored relative to wide_binary/
    split = bx.load_model(os.path.join(d, "split.pt"))
    pw = bx.read_wtb(os.path.join(d, "split.wtb"))
    pm = bx.bota.read_wtn(os.path.join(d, "mother.wtn"))
    games, feats = positions(args.positions, args.seed)
    fails = 0

    ints = [(bx.eval_int(pw, us, th), bx.bota.eval_int(pm, us, th)) for us, th in feats]
    bad = sum(a != b for a, b in ints)
    print(f"{'PASS' if bad == 0 else 'FAIL'}  integer: split.wtb == mother.wtn on {len(ints):,} positions "
          f"({bad} differ)")
    fails += bad > 0

    f_us = torch.full((len(feats), 64), PAD, dtype=torch.int64)
    f_th = torch.full((len(feats), 64), PAD, dtype=torch.int64)
    for i, (us, th) in enumerate(feats):
        f_us[i, :len(us)] = torch.tensor(us)
        f_th[i, :len(th)] = torch.tensor(th)
    with torch.no_grad():
        diff = (split(f_us, f_th).double() - mother(f_us, f_th).double()).abs().max().item()
        ti = bx.torch_int_forward(pw, f_us, f_th).tolist()
    ok = diff < 1e-5
    print(f"{'PASS' if ok else 'FAIL'}  float: Bot D forward of split.pt vs mother forward, max |diff| "
          f"{diff:.2e} (output units; x340 = {diff * 340:.2e} cp)")
    fails += not ok
    ok = ti == [a for a, _ in ints]
    print(f"{'PASS' if ok else 'FAIL'}  PyTorch integer forward of split.wtb == Python reference")
    fails += not ok

    if args.engines:
        td = bota_test.run_engine(args.engines[0], games)
        ta = bota_test.run_engine(args.engines[1], games)
        flat_d = [x for t in td for x in t]
        flat_a = [x for t in ta for x in t]
        ok = len(flat_d) == len(flat_a) == len(feats) and flat_d == flat_a and \
            all(inc == ref for inc, ref in flat_d) and [inc for inc, _ in flat_d] == [a for a, _ in ints]
        print(f"{'PASS' if ok else 'FAIL'}  C: Bot D engine (split.wtb) == Bot A engine (mother.wtn), incremental "
              f"and refreshed, {len(flat_d):,} positions")
        fails += not ok
    print("split equivalence: PASS" if fails == 0 else f"split equivalence: FAIL ({fails})")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
