"""
linrock's training records (bulletformat ChessBoard, 32 bytes) -> xnorchess input planes.

A record is already seen from the side to move (bullet flips the board vertically and
swaps colours when black is to move), which is exactly what xnorchess's encoder does
with board.mirror() before encodePosition(). So:
    plane = 2 * ENC[piece type] + their      (their = 0: side to move's piece = "white" plane)
    xnorchess plane order: P p R r B b N n Q q K k, then 4 castling planes
    bullet piece types:    P N B R Q K       -> ENC = [0, 3, 2, 1, 4, 5]
    square index = rank * 8 + file, as planes[plane, rank, file]
The records carry no castling rights: planes 12-15 are always 0 here, and the trainer keeps
the first convolution's weights for those planes at zero, so the network ignores them at
play time too (see train_xnor.py).

Also returns score (cp, side to move) and result (0 / 0.5 / 1, side to move), decoded as in
wide_ternary/train/data.py (verified there against linrock's shipped network).
"""
import os
import sys

import torch

_BOTA_TRAIN = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "wide_ternary", "train"))
if _BOTA_TRAIN not in sys.path:
    sys.path.append(_BOTA_TRAIN)
from data import board_fields  # noqa: E402  (Bot A's record decoder)

ENC = (0, 3, 2, 1, 4, 5)


def decode_planes(raw):
    """raw: uint8 [B, 32] on any device -> (planes [B, 16, 8, 8] float32, score [B] cp, result [B])."""
    occupied, pt, their, _, _, score, result = board_fields(raw)
    B, dev = occupied.shape[0], occupied.device
    sq = torch.arange(64, dtype=torch.int32, device=dev)
    enc = torch.tensor(ENC, dtype=torch.int32, device=dev)
    plane = 2 * enc[pt.clamp(max=5).long()] + their
    idx = torch.where(occupied, plane * 64 + sq, torch.full_like(plane, 16 * 64)).long()
    planes = torch.zeros(B, 16 * 64 + 1, dtype=torch.float32, device=dev)
    planes.scatter_(1, idx, 1.0)
    return planes[:, :16 * 64].view(B, 16, 8, 8), score, result


def encode_record(board):
    """python-chess Board -> one bulletformat record (bytes), for tests. Score 0, result draw."""
    import chess
    flip = 0 if board.turn == chess.WHITE else 56
    pieces = sorted((sq ^ flip, p) for sq, p in board.piece_map().items())
    occ = 0
    nib = []
    bullet_pt = {chess.PAWN: 0, chess.KNIGHT: 1, chess.BISHOP: 2, chess.ROOK: 3, chess.QUEEN: 4, chess.KING: 5}
    for s, p in pieces:
        occ |= 1 << s
        nib.append(bullet_pt[p.piece_type] | (0 if p.color == board.turn else 8))
    nib += [0] * (32 - len(nib))
    packed = bytes(nib[2 * i] | nib[2 * i + 1] << 4 for i in range(16))
    ksq = board.king(board.turn) ^ flip
    opp = board.king(not board.turn) ^ flip
    return occ.to_bytes(8, "little") + packed + (0).to_bytes(2, "little") + bytes([1, ksq, opp, 0, 0, 0])
