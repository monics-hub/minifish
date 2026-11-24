"""Fidelity check for the PyTorch pipeline against linrock's shipped network.

Loads the quantised 16-bit .nnue (bullet save_quantised layout) and evaluates
test positions two ways:
  1. integer inference exactly mirroring src/nnue_fast.c
     (int16 accumulator, clamp [0, QA], w*v*v sum, /QA, +oB, *SCALE/(QA*QB))
  2. the float PyTorch model with dequantised weights (ftW/QA, oW/QB, ...)
     via the same feature mapping used for training (bulletdata semantics)

If both paths agree (within integer rounding) across positions -- including
mirrored-king and black-to-move positions -- then the data pipeline's feature
mapping, the model's forward pass, and the exporter's layout are all
consistent with the real engine.

Usage: python3 verify_fidelity.py path/to/HL64-qa101-qb160-....nnue
Requires: numpy, torch, chess
"""
import sys

import chess
import numpy as np
import torch

from model import NNUE

QA, QB, SCALE = 101, 160, 340
HL = 64


def load_quantised(path):
    raw = np.fromfile(path, dtype="<i2")
    n_ftw = 768 * HL
    ftW = raw[:n_ftw].reshape(768, HL)              # feature-major
    ftB = raw[n_ftw:n_ftw + HL]
    oW = raw[n_ftw + HL:n_ftw + HL + 2 * HL]
    oB = int(raw[n_ftw + 3 * HL])
    return ftW, ftB, oW, oB


def features(board):
    """(stm_features, nstm_features) with ChessBucketsMirrored mapping.
    Mirrors bulletdata.py but from a python-chess board (white-pov pieces
    converted to stm-relative, matching bulletformat's convention)."""
    stm_white = board.turn == chess.WHITE
    ksq = board.king(board.turn)
    opp_ksq = board.king(not board.turn)
    # stm-relative squares: flip vertically when black to move
    vflip = 0 if stm_white else 56
    ksq ^= vflip
    opp_ksq ^= vflip ^ 56
    hm_us = 7 if (ksq % 8) > 3 else 0
    hm_them = 7 if (opp_ksq % 8) > 3 else 0

    us, them = [], []
    for sq, pc in board.piece_map().items():
        pt = pc.piece_type - 1                     # 0..5
        their = 0 if (pc.color == board.turn) else 1
        s = sq ^ vflip
        us.append(their * 384 + pt * 64 + (s ^ hm_us))
        them.append((1 - their) * 384 + pt * 64 + (s ^ hm_them ^ 56))
    return us, them


def int_eval(board, ftW, ftB, oW, oB):
    """nnue_fast.c nnue_evaluate(), bit-faithful in integer arithmetic."""
    us, them = features(board)
    acc_us = ftB.astype(np.int32) + ftW[us].astype(np.int32).sum(axis=0)
    acc_them = ftB.astype(np.int32) + ftW[them].astype(np.int32).sum(axis=0)
    v_us = np.clip(acc_us, 0, QA)
    v_them = np.clip(acc_them, 0, QA)
    s = int((v_us * oW[:HL].astype(np.int64) * v_us).sum()
            + (v_them * oW[HL:].astype(np.int64) * v_them).sum())
    unsquared = s // QA + oB if s >= 0 else -((-s) // QA) + oB  # C trunc div
    return (unsquared * SCALE) // (QA * QB) if unsquared >= 0 \
        else -((-unsquared * SCALE) // (QA * QB))


def float_eval(board, model):
    us, them = features(board)
    stm = torch.zeros(1, 768)
    nstm = torch.zeros(1, 768)
    stm[0, us] = 1.0
    nstm[0, them] = 1.0
    with torch.no_grad():
        return model(stm, nstm).item() * SCALE


def main():
    path = sys.argv[1]
    ftW, ftB, oW, oB = load_quantised(path)

    model = NNUE(hidden=HL)
    with torch.no_grad():
        model.ft.weight.copy_(torch.from_numpy(ftW.T.astype(np.float32) / QA))
        model.ft.bias.copy_(torch.from_numpy(ftB.astype(np.float32) / QA))
        model.out.weight.copy_(torch.from_numpy(oW.astype(np.float32) / QB).unsqueeze(0))
        model.out.bias.copy_(torch.tensor([oB / (QA * QB)]))

    fens = [
        chess.STARTING_FEN,
        # kings on mirrored files (g1/g8), black to move
        "r1bq1rk1/pppp1ppp/2n2n2/2b1p3/2B1P3/2N2N2/PPPP1PPP/R1BQ1RK1 b - - 6 5",
        # asymmetric kings: white e1 (no mirror), black h8 (mirror)
        "rnbq1bnk/ppppprpp/8/8/3P4/8/PPP1PPPP/RNBQKBNR w KQ - 2 4",
        # endgame, black to move, up a queen
        "8/8/4k3/8/8/3qK3/8/8 b - - 0 1",
        # white to move, material up
        "4k3/8/8/8/8/8/PPP5/R3K3 w Q - 0 1",
    ]
    print(f"{'int eval':>9} {'float eval':>11}  fen")
    ok = True
    for fen in fens:
        b = chess.Board(fen)
        ie = int_eval(b, ftW, ftB, oW, oB)
        fe = float_eval(b, model)
        # integer rounding/clamping over ~32 features: allow a few cp of drift
        agree = abs(ie - fe) <= 3
        ok &= agree
        print(f"{ie:>9} {fe:>11.2f}  {'OK ' if agree else 'MISMATCH '} {fen}")
    print("\nFIDELITY:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
