"""
Test (i): the fake-quantized PyTorch forward and the C engine agree bit-exactly.

For >= N positions (random games from the start position and from tricky FENs:
castling, en passant, promotions, kings crossing the D/E files) it compares, at
every ply:
    C, accumulator updated incrementally by do_move()   (engine `nnuetrace`)
    C, accumulator refreshed from scratch
    Python integer reference read back from the .wtn file (export.eval_int)
    PyTorch forward of the checkpoint with the export roundings (export.torch_int_forward)
All four must be identical integers. It also reports how far the plain float
fake-quantized forward (training-time network) is from the integer one.

    python3 tests/test_bitexact.py --engine engine/stockfish-trace --net net.wtn --checkpoint ck.pt
    python3 tests/test_bitexact.py --engine ... --random-net 256   (no checkpoint: random weights)
"""
import argparse
import os
import random
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "train"))

import chess  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from data import PAD, features_from_board  # noqa: E402
from export import eval_int, integerize, load_model, read_wtn, torch_int_forward, write_wtn  # noqa: E402
from model import EVAL_SCALE, BotA  # noqa: E402

START_FENS = [
    chess.STARTING_FEN,
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    "4k3/1P6/8/8/8/8/6p1/4K3 w - - 0 1",
    "r1bq1rk1/pppp1ppp/2n2n2/2b1p3/2B1P3/2N2N2/PPPP1PPP/R1BQ1RK1 b - - 6 5",
]


def random_games(n_positions, seed):
    rnd = random.Random(seed)
    games, count = [], 0
    while count < n_positions:
        fen = rnd.choice(START_FENS)
        b = chess.Board(fen)
        moves = []
        for _ in range(rnd.randint(10, 80)):
            legal = list(b.legal_moves)
            if not legal:
                break
            m = rnd.choice(legal)
            moves.append(m.uci())
            b.push(m)
        games.append((fen, moves))
        count += len(moves) + 1
    return games


def run_engine(engine, games):
    cmds = "".join(f"nnuetrace fen {fen}" + (" moves " + " ".join(m) if m else "") + "\n" for fen, m in games)
    out = subprocess.run([engine], input=cmds + "quit\n", capture_output=True, text=True, timeout=600).stdout
    traces, cur = [], []
    for line in out.splitlines():
        if line.startswith("nnue "):
            _, ply, inc, ref = line.split()
            cur.append((int(inc), int(ref)))
        elif line.startswith("nnuetrace done"):
            traces.append(cur)
            cur = []
    return traces


def stress_model(hidden, seed, activation):
    """Random weights, scaled so accumulators reach both ReLU edges."""
    torch.manual_seed(seed)
    m = BotA(hidden, "ternary", activation)
    with torch.no_grad():
        m.ft_weight.mul_(torch.rand(hidden, 1) * 3 + 0.5)
        m.clip_weights()
        m.ft_bias.uniform_(-0.6, 0.6)
        m.out.weight.uniform_(-1.98, 1.98)
        m.out.bias.uniform_(-0.5, 0.5)
    return m.eval()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", required=True, help="engine built WITHOUT minimal=yes (has nnuetrace)")
    ap.add_argument("--net", help=".wtn embedded in that engine (written here with --random-net)")
    ap.add_argument("--checkpoint", help="checkpoint the .wtn was exported from")
    ap.add_argument("--random-net", type=int, metavar="HL", help="test a random network of width HL")
    ap.add_argument("--activation", default="screlu", choices=["screlu", "crelu"])
    ap.add_argument("--layout", type=int, default=0, choices=[0, 1, 2], help="file layout for --random-net")
    ap.add_argument("--positions", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    if args.random_net:
        model = stress_model(args.random_net, args.seed, args.activation)
        if args.net:
            write_wtn(integerize(model), args.net, args.layout)
            back = read_wtn(args.net)
            assert np.array_equal(back["Wq"], integerize(model)["Wq"].astype(np.int64)), "layout round trip"
            print(f"wrote random network {args.net} (build the engine with it, then rerun without --random-net "
                  f"but with --checkpoint)")
            ck = os.path.splitext(args.net)[0] + ".pt"
            torch.save({"model": model.state_dict(), "args": {"hidden": args.random_net, "quant": "ternary",
                                                              "activation": args.activation}}, ck)
            print(f"wrote {ck}")
            return
    model = load_model(args.checkpoint) if args.checkpoint else None
    net = read_wtn(args.net)

    games = random_games(args.positions, args.seed)
    traces = run_engine(args.engine, games)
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
        py = [eval_int(net, us, them) for us, them in feats]
        if model is not None:
            f_us = torch.full((len(feats), 64), PAD, dtype=torch.int64)
            f_them = torch.full((len(feats), 64), PAD, dtype=torch.int64)
            for i, (us, them) in enumerate(feats):
                f_us[i, :len(us)] = torch.tensor(us)
                f_them[i, :len(them)] = torch.tensor(them)
            tq = torch_int_forward(model, f_us, f_them).tolist()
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
        print(f"float fake-quantized forward vs integer network: max difference {worst_float:.1f} cp "
              f"(rounding of beta, T and the int8 output layer)")
    sys.exit(1 if mismatches or total < args.positions else 0)


if __name__ == "__main__":
    main()
