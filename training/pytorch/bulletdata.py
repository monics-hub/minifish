"""Reader for bulletformat ChessBoard training data (.bullet.bin).

Record layout (32 bytes, little-endian) — bulletformat v1.8 `ChessBoard`:
    occ: u64         occupancy bitboard (stm-relative: stm pieces on ranks 1-4 side)
    pcs: [u8; 16]    4-bit piece codes for each set bit of occ, in ascending
                     square order; low nibble first.
                     code & 7  = piece type (0=P 1=N 2=B 3=R 4=Q 5=K)
                     code & 8  = 8 if the piece belongs to the non-stm side
    score: i16       search score in cp, from stm perspective
    result: u8       game result from stm perspective (0=loss 1=draw 2=win)
    ksq: u8          stm king square
    opp_ksq: u8      non-stm king square
    extra: [u8; 3]

Feature mapping replicates bullet's ChessBucketsMirrored::new([0; 32])
(single bucket, horizontal king mirroring), matching the engine's
NNUEfeatureAddress() in src/nnue_fast.c:
    stm feature  = 384*(their piece?) + 64*pt + (sq ^ hm(ksq))
    nstm feature = 384*(our   piece?) + 64*pt + (sq ^ hm(opp_ksq) ^ 56)
where hm(k) = 7 if file(k) > 3 else 0.
"""
import numpy as np
import torch

RECORD = np.dtype([
    ("occ", "<u8"),
    ("pcs", "16u1"),
    ("score", "<i2"),
    ("result", "u1"),
    ("ksq", "u1"),
    ("opp_ksq", "u1"),
    ("extra", "3u1"),
])
assert RECORD.itemsize == 32


class BulletData:
    def __init__(self, path):
        self.data = np.memmap(path, dtype=RECORD, mode="r")

    def __len__(self):
        return len(self.data)

    def batch(self, idx):
        """idx: np.array of record indices. Returns dense input planes
        (stm, nstm) of shape (B, 768) plus score/result targets."""
        recs = self.data[idx]
        B = len(recs)

        # bits -> squares. unpackbits over the LE u64 view, bit order fixed up
        # so column j of `bits` = square j.
        occ_bytes = recs["occ"].copy().view(np.uint8).reshape(B, 8)
        bits = np.unpackbits(occ_bytes, axis=1, bitorder="little")  # (B, 64)
        rows, sqs = np.nonzero(bits)          # ascending square within row
        counts = bits.sum(axis=1).astype(np.int64)

        # k-th piece of each row -> k-th nibble of pcs
        row_starts = np.concatenate([[0], np.cumsum(counts)[:-1]]).astype(np.int64)
        k = (np.arange(len(rows), dtype=np.int64) - row_starts[rows]).astype(np.int64)
        pcs = recs["pcs"][rows, k >> 1]
        codes = np.where(k & 1, pcs >> 4, pcs & 0x0F)

        pt = (codes & 7).astype(np.int64)
        their = ((codes & 8) >> 3).astype(np.int64)

        ksq = recs["ksq"].astype(np.int64)
        opp_ksq = recs["opp_ksq"].astype(np.int64)
        hm_us = np.where((ksq % 8) > 3, 7, 0)
        hm_them = np.where((opp_ksq % 8) > 3, 7, 0)

        sq = sqs.astype(np.int64)
        feat_us = their * 384 + pt * 64 + (sq ^ hm_us[rows])
        feat_them = (1 - their) * 384 + pt * 64 + (sq ^ hm_them[rows] ^ 56)

        stm = torch.zeros((B, 768), dtype=torch.float32)
        nstm = torch.zeros((B, 768), dtype=torch.float32)
        trows = torch.from_numpy(rows)
        stm[trows, torch.from_numpy(feat_us)] = 1.0
        nstm[trows, torch.from_numpy(feat_them)] = 1.0

        score = torch.from_numpy(recs["score"].astype(np.float32))
        result = torch.from_numpy(recs["result"].astype(np.float32) / 2.0)
        return stm, nstm, score, result
