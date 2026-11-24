"""
Spec item 5 (i): trainer vs C, bit-exact, for a Bot D network.

For >= N positions (Bot A's random legal games) at every ply:
    C incremental == C refreshed == Python reference of the .wtb == PyTorch integer forward of
    the checkpoint (integerized the same way as the export)
and the gap between the float network and the integer one.

    python3 tests/test_bitexact.py --engine <run>/stockfish-trace --net <run>/final.wtb --checkpoint <run>/final.pt
    python3 tests/test_bitexact.py --perturb results/split/x/split.pt --out results/test-ft
        (writes a "fine-tuned-like" checkpoint: the split with every latent weight moved a little, and
         its .wtb, for testing the export path before any training)
"""
import argparse
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "train"))

import chess  # noqa: E402
import torch  # noqa: E402

import botd_export as bx  # noqa: E402
from botd_model import EVAL_SCALE, PAD  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "bota_test_bitexact", os.path.join(HERE, "..", "..", "wide_ternary", "tests", "test_bitexact.py"))
bota_test = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bota_test)
from data import features_from_board  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine")
    ap.add_argument("--net")
    ap.add_argument("--checkpoint")
    ap.add_argument("--perturb", metavar="SPLIT_PT")
    ap.add_argument("--out")
    ap.add_argument("--layout", type=int, default=0, choices=[0, 1])
    ap.add_argument("--positions", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    if args.perturb:
        ck = torch.load(args.perturb, weights_only=False)
        m = bx.load_model(args.perturb)
        torch.manual_seed(args.seed)
        with torch.no_grad():
            m.ft_weight.add_(torch.randn_like(m.ft_weight) * 0.02)
            if m.center is not None:
                m.center.uniform_(-0.01, 0.01)
            m.clip_weights()
        os.makedirs(args.out, exist_ok=True)
        torch.save({"model": m.state_dict(), "args": ck["args"]}, os.path.join(args.out, "final.pt"))
        s = bx.export(bx.integerize(m), os.path.join(args.out, "final.wtb"), args.layout)
        print(f"wrote {args.out}/final.pt and final.wtb (halves cancel on {s['halves_cancel_frac']:.3f} of weights)")
        return

    model = bx.load_model(args.checkpoint)
    net = bx.read_wtb(args.net)
    p = bx.integerize(model)
    same = all((net[k] == p[k]).all() for k in ("S", "T", "B", "m", "q"))
    print(f"{'PASS' if same else 'FAIL'}  the .wtb holds the checkpoint's integerized network")
    games = bota_test.random_games(args.positions, args.seed)
    traces = bota_test.run_engine(args.engine, games)
    if len(traces) != len(games):
        sys.exit(f"engine answered {len(traces)} of {len(games)} traces")
    total = mismatches = 0
    worst = 0.0
    for (fen, moves), trace in zip(games, traces):
        b = chess.Board(fen)
        boards = [b.copy()]
        for u in moves[:len(trace) - 1]:
            b.push_uci(u)
            boards.append(b.copy())
        feats = [features_from_board(x) for x in boards]
        py = [bx.eval_int(net, us, th) for us, th in feats]
        f_us = torch.full((len(feats), 64), PAD, dtype=torch.int64)
        f_th = torch.full((len(feats), 64), PAD, dtype=torch.int64)
        for i, (us, th) in enumerate(feats):
            f_us[i, :len(us)] = torch.tensor(us)
            f_th[i, :len(th)] = torch.tensor(th)
        tq = bx.torch_int_forward(p, f_us, f_th).tolist()
        with torch.no_grad():
            fl = (model(f_us, f_th) * EVAL_SCALE).tolist()
        worst = max(worst, max(abs(a - c) for a, c in zip(fl, tq)))
        for k, (inc, ref) in enumerate(trace):
            total += 1
            if not (inc == ref == py[k] == tq[k]):
                mismatches += 1
                if mismatches <= 10:
                    print(f"MISMATCH ply {k} of {fen}: C incremental {inc}, C refresh {ref}, python {py[k]}, "
                          f"torch {tq[k]}")
    print(f"{'PASS' if mismatches == 0 else 'FAIL'}  {total} positions: C incremental == C refresh == python "
          f"reference == PyTorch integer forward" + ("" if mismatches == 0 else f" ({mismatches} mismatches)"))
    print(f"float network vs integer network: max difference {worst:.1f} cp")
    sys.exit(1 if mismatches or not same or total < args.positions else 0)


if __name__ == "__main__":
    main()
