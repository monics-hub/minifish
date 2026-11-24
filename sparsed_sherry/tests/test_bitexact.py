"""
Spec item 7: the trainer and the C engine agree bit-exactly, and every block has
exactly one zero.

For >= N positions (Bot A's random games from tricky FENs) it compares, at every ply:
    C, accumulator updated incrementally   (engine `nnuetrace`)
    C, accumulator refreshed from scratch
    Python integer reference read back from the network file (.wts, or .wtn for B')
    PyTorch forward of the checkpoint with the export roundings
All four must be identical integers. For a .wts it also checks that every reachable block
of the file and of the checkpoint has exactly one zero.

    python3 tests/test_bitexact.py --engine <run>/stockfish-trace --net <run>/stage2-final.wts \
        --checkpoint <run>/stage2-final.pt
    python3 tests/test_bitexact.py --random-net 240 --net results/random/hl240.wts   (writes a stress
        network + checkpoint; build the engine with it, then rerun with --engine/--checkpoint)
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

import sherry_export as sx  # noqa: E402
from sherry_model import EVAL_SCALE, PAD768, BotB  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "bota_test_bitexact", os.path.join(HERE, "..", "..", "wide_ternary", "tests", "test_bitexact.py"))
bota_test = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bota_test)
from data import features_from_board  # noqa: E402  (Bot A, 768-space features)


def stress_model(hidden, seed, quant, activation):
    """Random weights, scaled so accumulators reach both ReLU edges."""
    torch.manual_seed(seed)
    m = BotB(hidden, quant, activation)
    with torch.no_grad():
        m.ft_weight.normal_(0, 1.0)
        m.ft_weight.mul_(torch.rand(hidden, 1) * 0.15 + 0.03)
        m.clip_weights()
        m.ft_bias.uniform_(-0.6, 0.6)
        m.out.weight.uniform_(-1.98, 1.98)
        m.out.bias.uniform_(-0.5, 0.5)
    m.set_lambda(0.0)
    return m.eval()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", help="engine built in trace mode (has nnuetrace)")
    ap.add_argument("--net", help="network embedded in that engine (written here with --random-net)")
    ap.add_argument("--checkpoint", help="checkpoint the network was exported from")
    ap.add_argument("--random-net", type=int, metavar="HL", help="write a random stress network of width HL")
    ap.add_argument("--quant", default="sherry", choices=["sherry", "atmost3"], help="for --random-net")
    ap.add_argument("--activation", default="screlu", choices=["screlu", "crelu"])
    ap.add_argument("--positions", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    if args.random_net:
        model = stress_model(args.random_net, args.seed, args.quant, args.activation)
        os.makedirs(os.path.dirname(os.path.abspath(args.net)), exist_ok=True)
        sx.export(model, args.net)
        ck = os.path.splitext(args.net)[0] + ".pt"
        torch.save({"model": model.state_dict(), "args": {"hidden": args.random_net, "quant": args.quant,
                                                          "activation": args.activation}}, ck)
        print(f"wrote random network {args.net} and {ck}")
        return

    model = sx.load_model(args.checkpoint) if args.checkpoint else None
    net = sx.read_net(args.net)
    fails = 0
    if net.get("layout") == "wts":
        r = sx.check_blocks(net)
        ok = r["every_block_one_zero"]
        if model is not None:
            p = sx.integerize(model)
            ok = ok and sx.check_blocks(p)["every_block_one_zero"] and np.array_equal(p["Wq"], net["Wq"])
        print(f"{r['blocks_checked']:,} blocks: exactly one zero in every block"
              f"{' (file and checkpoint, identical weights)' if model is not None else ''}: {'PASS' if ok else 'FAIL'}")
        fails += not ok

    games = bota_test.random_games(args.positions, args.seed)
    traces = bota_test.run_engine(args.engine, games)
    if len(traces) != len(games):
        sys.exit(f"engine answered {len(traces)} of {len(games)} traces")
    total = mismatches = 0
    worst_float = 0.0
    for (fen, moves), trace in zip(games, traces):
        b = chess.Board(fen)
        boards = [b.copy()]
        for u in moves[:len(trace) - 1]:
            b.push_uci(u)
            boards.append(b.copy())
        feats = [features_from_board(x) for x in boards]
        py = [sx.eval_int(net, us, them) for us, them in feats]
        if model is not None:
            f_us = torch.full((len(feats), 64), PAD768, dtype=torch.int64)
            f_them = torch.full((len(feats), 64), PAD768, dtype=torch.int64)
            for i, (us, them) in enumerate(feats):
                f_us[i, :len(us)] = torch.tensor(us)
                f_them[i, :len(them)] = torch.tensor(them)
            tq = sx.torch_int_forward(model, f_us, f_them).tolist()
            with torch.no_grad():
                fl = (model(f_us, f_them) * EVAL_SCALE).tolist()
            worst_float = max(worst_float, max(abs(a - c) for a, c in zip(fl, tq)))
        else:
            tq = py
        for k, (inc, ref) in enumerate(trace):
            total += 1
            if not (inc == ref == py[k] == tq[k]):
                mismatches += 1
                if mismatches <= 10:
                    print(f"MISMATCH ply {k} of {fen} {' '.join(moves[:k])}: C incremental {inc}, "
                          f"C refresh {ref}, python {py[k]}, torch {tq[k]}")
    print(f"{total} positions: C incremental == C refresh == python reference"
          f"{' == PyTorch integer forward' if model is not None else ''}: "
          f"{'PASS' if mismatches == 0 else f'FAIL ({mismatches} mismatches)'}")
    if model is not None:
        print(f"float network (lambda = 0) vs integer network: max difference {worst_float:.1f} cp "
              f"(rounding of beta, T and the int8 output layer)")
    sys.exit(1 if mismatches or fails or total < args.positions else 0)


if __name__ == "__main__":
    main()
