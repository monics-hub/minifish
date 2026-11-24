#!/usr/bin/env python3
"""Bot-vs-bot match runner replicating the Kaggle FIDE challenge conditions.

Time control (as in the competition): 10s per side for the whole game, with a
0.1s *simple delay* per move -- the first 0.1s of thinking is free, unused
delay is NOT banked. Threefold repetition and the 50-move rule are automatic
draws. Games are scheduled in color-swapped pairs per opening.

Engines are any UCI command: the bare binary (../src/stockfish), or the
Kaggle-constrained container wrapper (harness/run_engine.sh) once docker
images are built. Use CPUSET to pin the two engines to different cores, e.g.:

  ./match.py --engine1 "env CPUSET=0 ./run_engine.sh" \
             --engine2 "env CPUSET=1 ./run_engine.sh" --games 20

For statistically meaningful A/B tests of eval changes, prefer --nodes mode
(fixed nodes per move, CPU-frequency independent):

  ./match.py --engine1 ../src/stockfish --engine2 ../src/stockfish-ternary \
             --nodes 30000 --games 200 --openings openings.fen

Requires: pip install chess   (python-chess)
"""
import argparse
import math
import random
import shlex
import sys
import time

import chess
import chess.engine
import chess.pgn


def elo_estimate(wins, losses, draws):
    n = wins + losses + draws
    if n == 0:
        return 0.0, 0.0
    score = (wins + 0.5 * draws) / n
    score = min(max(score, 1e-6), 1 - 1e-6)
    elo = -400.0 * math.log10(1.0 / score - 1.0)
    # normal-approximation error bars on the score -> elo
    sigma = math.sqrt(score * (1 - score) / n)
    lo = min(max(score - 1.96 * sigma, 1e-6), 1 - 1e-6)
    hi = min(max(score + 1.96 * sigma, 1e-6), 1 - 1e-6)
    err = (-400.0 * math.log10(1.0 / hi - 1.0) + 400.0 * math.log10(1.0 / lo - 1.0)) / 2
    return elo, err


def play_game(cmd_white, cmd_black, opening_fen, args):
    """Returns (result, reason): result from white's perspective 1/0.5/0."""
    board = chess.Board(opening_fen) if opening_fen else chess.Board()
    engines = {
        chess.WHITE: chess.engine.SimpleEngine.popen_uci(shlex.split(cmd_white)),
        chess.BLACK: chess.engine.SimpleEngine.popen_uci(shlex.split(cmd_black)),
    }
    clocks = {chess.WHITE: args.base_time, chess.BLACK: args.base_time}
    result, reason = None, None
    try:
        while True:
            outcome = board.outcome(claim_draw=True)  # 3-fold & 50-move auto-draw
            if outcome is not None:
                result = {chess.WHITE: 1.0, chess.BLACK: 0.0, None: 0.5}[outcome.winner]
                reason = outcome.termination.name.lower()
                break
            stm = board.turn
            if args.nodes:
                limit = chess.engine.Limit(nodes=args.nodes)
            else:
                limit = chess.engine.Limit(
                    white_clock=max(clocks[chess.WHITE], 0.001),
                    black_clock=max(clocks[chess.BLACK], 0.001),
                    white_inc=0, black_inc=0)
            t0 = time.monotonic()
            res = engines[stm].play(board, limit)
            elapsed = time.monotonic() - t0
            if not args.nodes:
                clocks[stm] -= max(0.0, elapsed - args.delay)  # simple delay
                if clocks[stm] < 0:
                    result = 0.0 if stm == chess.WHITE else 1.0
                    reason = "time forfeit"
                    break
            if res.move is None or res.move not in board.legal_moves:
                result = 0.0 if stm == chess.WHITE else 1.0
                reason = "illegal move / resign"
                break
            board.push(res.move)
    finally:
        for e in engines.values():
            try:
                e.quit()
            except Exception:
                pass
    return result, reason, board


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--engine1", required=True, help="UCI command for engine 1")
    p.add_argument("--engine2", required=True, help="UCI command for engine 2")
    p.add_argument("--games", type=int, default=2,
                   help="total games (rounded up to color-swapped pairs)")
    p.add_argument("--base-time", type=float, default=10.0,
                   help="seconds per side per game (Kaggle: 10)")
    p.add_argument("--delay", type=float, default=0.1,
                   help="simple delay per move in seconds (Kaggle: 0.1)")
    p.add_argument("--nodes", type=int, default=None,
                   help="fixed nodes per move instead of clock (for A/B tests)")
    p.add_argument("--openings", default=None,
                   help="file with one FEN per line; openings picked in order")
    p.add_argument("--pgn", default=None, help="write games to this PGN file")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    random.seed(args.seed)
    openings = [None]
    if args.openings:
        with open(args.openings) as f:
            openings = [l.strip() for l in f if l.strip() and not l.startswith("#")]
        random.shuffle(openings)

    pairs = (args.games + 1) // 2
    w = l = d = 0  # from engine1's perspective
    pgn_out = open(args.pgn, "a") if args.pgn else None

    for i in range(pairs):
        fen = openings[i % len(openings)]
        for engine1_is_white in (True, False):
            cmd_w = args.engine1 if engine1_is_white else args.engine2
            cmd_b = args.engine2 if engine1_is_white else args.engine1
            result, reason, board = play_game(cmd_w, cmd_b, fen, args)
            score1 = result if engine1_is_white else 1.0 - result
            if score1 == 1.0:
                w += 1
            elif score1 == 0.0:
                l += 1
            else:
                d += 1
            elo, err = elo_estimate(w, l, d)
            n = w + l + d
            print(f"game {n}: engine1 as {'white' if engine1_is_white else 'black'} "
                  f"scored {score1} ({reason}, {board.fullmove_number} moves) | "
                  f"W-L-D {w}-{l}-{d}  elo {elo:+.1f} +/- {err:.1f}", flush=True)
            if pgn_out:
                game = chess.pgn.Game.from_board(board)
                game.headers["White"] = args.engine1 if engine1_is_white else args.engine2
                game.headers["Black"] = args.engine2 if engine1_is_white else args.engine1
                game.headers["Result"] = {1.0: "1-0", 0.0: "0-1", 0.5: "1/2-1/2"}[result]
                if fen:
                    game.headers["FEN"] = fen
                print(game, file=pgn_out, flush=True)
                print(file=pgn_out)

    if pgn_out:
        pgn_out.close()
    elo, err = elo_estimate(w, l, d)
    print(f"\nfinal: engine1 vs engine2  W-L-D {w}-{l}-{d}  "
          f"elo {elo:+.1f} +/- {err:.1f}")


if __name__ == "__main__":
    main()
