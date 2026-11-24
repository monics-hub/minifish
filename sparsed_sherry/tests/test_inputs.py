"""
Spec item 1: the 736-input mapping.

  1. the mapping 768 -> 736 is a bijection between the 736 possible inputs and 0..735,
     and the 32 removed inputs are exactly the pawns on ranks 1 and 8;
  2. king mirroring (square ^ 7) and the other perspective (square ^ 56) never move a
     possible input onto a removed one;
  3. every position reached in random legal games (from tricky FENs: promotions, under-
     promotions, en passant, castling, kings crossing the D/E files) maps only to valid
     indices, for both perspectives, and the model's remapped indices equal the direct
     736-space computation;
  4. the same on real training positions (the first records of every .bullet.bin found
     in --data, decoded by Bot A's decoder);
  5. the 8 never-active blocks are exactly "our king on e..h" and every other block is
     reachable.

    python3 tests/test_inputs.py [--positions 20000] [--data /data]
"""
import argparse
import glob
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "train"))

import chess  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from sherry_model import (INVALID, N_IN, PAD, PAD768, BotB, block_reachable, idx736,  # noqa: E402
                          index768, reachable736, remap_table)
from data import RECORD_BYTES, decode, features_from_board  # noqa: E402  (Bot A)

FENS = [
    chess.STARTING_FEN,
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    "4k3/1P6/8/8/8/8/6p1/4K3 w - - 0 1",
    "8/PPPk4/8/8/8/8/4Kppp/8 b - - 0 1",
    "3k4/8/8/2pP4/8/8/8/3K4 w - c6 0 2",
]


def direct736(board):
    """736-space features computed without the 768 detour (independent implementation)."""
    stm_white = board.turn == chess.WHITE
    vflip = 0 if stm_white else 56
    ksq = board.king(board.turn) ^ vflip
    opp = board.king(not board.turn) ^ vflip ^ 56
    hm_us = 7 if ksq % 8 > 3 else 0
    hm_them = 7 if opp % 8 > 3 else 0
    us, them = [], []
    for sq, pc in board.piece_map().items():
        pt = pc.piece_type - 1
        their = 0 if pc.color == board.turn else 1
        s = sq ^ vflip
        us.append(idx736(their, pt, s ^ hm_us))
        them.append(idx736(1 - their, pt, s ^ hm_them ^ 56))
    return us, them


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--positions", type=int, default=20000)
    ap.add_argument("--data", default="/data", help="folder searched for *.bullet.bin (first records only)")
    ap.add_argument("--records", type=int, default=200000, help="records read per data file")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    fails = 0

    def check(ok, msg):
        nonlocal fails
        print(f"{'PASS' if ok else 'FAIL'}  {msg}")
        fails += not ok

    # 1. bijection, removed inputs
    t = remap_table()
    valid = t[:768] >= 0
    removed = [f for f in range(768) if t[f] == INVALID]
    expect = [their * 384 + sq for their in (0, 1) for sq in list(range(8)) + list(range(56, 64))]
    check(sorted(t[:768][valid].tolist()) == list(range(N_IN)) and t[PAD768] == PAD,
          "768 -> 736 is a bijection onto 0..735, PAD -> PAD")
    check(sorted(removed) == sorted(expect), "the 32 removed inputs are exactly the pawns on ranks 1 and 8")
    check((t[index768()] == np.arange(N_IN)).all(), "736 -> 768 inverse table")

    # 2. mirroring / perspective flip keep pawns off ranks 1/8
    ok = all((idx736(th, 0, sq ^ m) == INVALID) == (idx736(th, 0, sq) == INVALID)
             for th in (0, 1) for sq in range(64) for m in (0, 7, 56, 63))
    check(ok, "king mirroring (sq^7) and perspective flip (sq^56) map removed <-> removed only")

    # 3. random legal games
    rnd = random.Random(args.seed)
    model = BotB(16, "sherry")
    n = bad = mism = 0
    while n < args.positions:
        b = chess.Board(rnd.choice(FENS))
        for _ in range(rnd.randint(5, 120)):
            us768, them768 = features_from_board(b)
            us, them = direct736(b)
            n += 1
            if min(us + them) < 0 or max(us + them) >= N_IN:
                bad += 1
            mapped = model.remap[torch.tensor(us768 + them768)].tolist()
            if mapped != us + them or any(t[f] < 0 for f in us768 + them768):
                mism += 1
            legal = list(b.legal_moves)
            if not legal:
                break
            b.push(rnd.choice(legal))
    check(bad == 0 and mism == 0, f"{n:,} positions from random legal games: every feature in 0..735, "
                                  f"model remap == direct 736 computation ({bad} invalid, {mism} mismatches)")

    # 4. real training data
    files = sorted(glob.glob(os.path.join(args.data, "**", "*.bullet.bin"), recursive=True))
    if not files:
        print(f"SKIP  no .bullet.bin under {args.data} (real-data check)")
    for path in files:
        with open(path, "rb") as f:
            raw = f.read(args.records * RECORD_BYTES)
        x = torch.frombuffer(bytearray(raw), dtype=torch.uint8).view(-1, RECORD_BYTES)
        f_us, f_them, _, _ = decode(x)
        tt = torch.from_numpy(t)
        bad = int(((tt[f_us] == INVALID) | (tt[f_them] == INVALID)).sum())
        check(bad == 0, f"{x.shape[0]:,} training positions of {os.path.basename(path)}: no removed input active")

    # 5. never-active blocks
    br = block_reachable()
    dead = [int(i) for i in np.nonzero(~br)[0]]
    expect_dead = sorted({idx736(0, 5, sq) // 4 for sq in range(64) if sq % 8 > 3})
    check(dead == expect_dead and (~reachable736()).sum() == 32,
          "never-active blocks = the 8 blocks 'our king on e..h' (32 inputs)")
    print("all input tests passed" if fails == 0 else f"{fails} input test(s) FAILED")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
