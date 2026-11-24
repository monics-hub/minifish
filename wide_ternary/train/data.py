"""
Training data: linrock's .bullet.bin files (bulletformat ChessBoard, 32 bytes per
position), read the way bullet's DirectSequentialDataLoader reads them: files in
order, batch after batch, wrapping around at the end, no shuffling (Primer
already shuffled and filtered the data).

Decoding happens on the GPU from the raw bytes, with the same feature mapping as
training/pytorch/bulletdata.py (fidelity-verified against linrock's shipped
network) = bullet's ChessBucketsMirrored::new([0; 32]):

    stm  feature = 384 * their + 64 * piece_type + (sq ^ hm(ksq))
    nstm feature = 384 * (1 - their) + 64 * piece_type + (sq ^ hm(opp_ksq) ^ 56)
    hm(k) = 7 if file(k) > 3 else 0                      (horizontal king mirroring)

Each position becomes 64 feature slots (one per square); empty squares hold PAD,
which the model's embedding_bag ignores.

Files may be plain .bin (memory-mapped, resumable at any position) or .bin.zst
(streamed through `zstd -dc`, saves ~2/3 of the disk; resuming skips forward).
"""
import os
import queue
import subprocess
import threading

import numpy as np
import torch

from devices import host_decode, to_device

RECORD_BYTES = 32
PAD = 768                     # feature index of an empty slot (zero row in the model)


class _FileReader:
    def __init__(self, path, offset_records=0):
        self.path = path
        self.zst = path.endswith(".zst")
        if self.zst:
            self.proc = subprocess.Popen(["zstd", "-dc", "--no-progress", path], stdout=subprocess.PIPE,
                                         bufsize=1 << 22)
            self.f = self.proc.stdout
            skip = offset_records * RECORD_BYTES
            while skip > 0:
                chunk = self.f.read(min(skip, 1 << 26))
                if not chunk:
                    break
                skip -= len(chunk)
        else:
            self.f = open(path, "rb", buffering=1 << 22)
            self.f.seek(offset_records * RECORD_BYTES)

    def read(self, nbytes):
        out = bytearray()
        while len(out) < nbytes:
            chunk = self.f.read(nbytes - len(out))
            if not chunk:
                break
            out += chunk
        return bytes(out)

    def close(self):
        try:
            self.f.close()
            if self.zst:
                self.proc.kill()
        except Exception:
            pass


class SequentialLoader:
    """Yields raw uint8 batches [B, 32] (pinned CPU memory), prefetched by a thread."""

    def __init__(self, paths, batch_size, file_index=0, offset=0, prefetch=8, transform=None):
        if not paths:
            raise ValueError("no data files")
        for p in paths:
            if not os.path.exists(p):
                raise FileNotFoundError(p)
        self.paths = list(paths)
        self.batch_size = batch_size
        self.file_index = file_index
        self.offset = offset                  # position of the NEXT batch to be returned
        self.transform = transform            # e.g. decode: done here, in the prefetch thread
        self._q = queue.Queue(maxsize=prefetch)
        self._stop = False
        self._thread = threading.Thread(target=self._worker, args=(file_index, offset), daemon=True)
        self._thread.start()

    def _worker(self, fi, off):
        need = self.batch_size * RECORD_BYTES
        reader = _FileReader(self.paths[fi], off)
        while not self._stop:
            buf = bytearray()
            start = (fi, off)
            while len(buf) < need:
                chunk = reader.read(need - len(buf))
                buf += chunk
                off += len(chunk) // RECORD_BYTES
                if len(buf) < need:                     # end of file: next one (wrap around)
                    reader.close()
                    fi = (fi + 1) % len(self.paths)
                    off = 0
                    reader = _FileReader(self.paths[fi], 0)
            arr = torch.frombuffer(buf, dtype=torch.uint8).view(self.batch_size, RECORD_BYTES)
            if self.transform is not None:
                item = self.transform(arr)
            else:
                item = arr.pin_memory() if torch.cuda.is_available() else arr
            while not self._stop:                       # a timeout, so close() can always stop us
                try:
                    self._q.put((item, (fi, off), start), timeout=0.1)
                    break
                except queue.Full:
                    pass
        reader.close()

    def next(self):
        arr, after, _ = self._q.get()
        self.file_index, self.offset = after
        return arr

    def state(self):
        """(file index, record offset) of the next unread batch, for resuming."""
        return {"file_index": self.file_index, "offset": self.offset}

    def close(self):
        """Stop the prefetch thread and wait for it (a thread still decoding when Python exits can
        crash the interpreter at shutdown)."""
        self._stop = True
        self._thread.join(timeout=60)
        try:
            while True:
                self._q.get_nowait()
        except queue.Empty:
            pass


def board_fields(raw):
    """raw: uint8 tensor [B, 32] (bulletformat ChessBoard records) on any device ->
    (occupied bool [B, 64], piece type int32 [B, 64] (P N B R Q K = 0..5), their int32 [B, 64]
    (0 = side to move's piece), ksq, opp_ksq int32 [B], score float [B] cp, result float [B] 0/0.5/1).
    pt / their are meaningless on empty squares. Bytes and nibbles stay in uint8 / int32: about
    2-3x faster than int64 arithmetic on the CPU, where batches are decoded except on CUDA."""
    b = raw if raw.dtype == torch.uint8 else raw.to(torch.uint8)
    B, dev = b.shape[0], b.device
    shifts = torch.arange(8, dtype=torch.uint8, device=dev)
    bits = ((b[:, :8].unsqueeze(2) >> shifts) & 1).reshape(B, 64)            # bit j = square j
    k = (torch.cumsum(bits, 1, dtype=torch.int32) - 1).clamp_(min=0)        # ordinal of the piece
    p = b[:, 8:24]
    nib = torch.stack([p & 15, p >> 4], 2).reshape(B, 32)                   # piece codes, square order
    code = torch.gather(nib, 1, k.long()).to(torch.int32)
    s = b[:, 24].to(torch.int32) | (b[:, 25].to(torch.int32) << 8)
    score = torch.where(s >= 32768, s - 65536, s).to(torch.float32)
    result = b[:, 26].to(torch.float32) / 2.0
    return bits.bool(), code & 7, (code >> 3) & 1, b[:, 27].to(torch.int32), b[:, 28].to(torch.int32), score, result


def decode(raw):
    """raw: uint8 tensor [B, 32] on any device ->
    (feat_stm [B, 64] int64, feat_nstm [B, 64] int64, score [B] float cp, result [B] float 0/0.5/1)."""
    occupied, pt, their, ksq, opp, score, result = board_fields(raw)
    sq = torch.arange(64, dtype=torch.int32, device=occupied.device)
    hm_us = (((ksq >> 2) & 1) * 7).unsqueeze(1)                              # 7 when file(ksq) > 3
    hm_them = (((opp >> 2) & 1) * 7).unsqueeze(1)
    f_us = their * 384 + pt * 64 + (sq ^ hm_us)
    f_them = (1 - their) * 384 + pt * 64 + (sq ^ hm_them ^ 56)
    pad = torch.full_like(f_us, PAD)
    return (torch.where(occupied, f_us, pad).long(), torch.where(occupied, f_them, pad).long(), score, result)


def decode_reference(raw):
    """The original int64 decoder (verified against linrock's network); kept for the tests."""

    b = raw.to(torch.int64)
    B = b.shape[0]
    occ = torch.zeros(B, dtype=torch.int64, device=b.device)
    for i in range(8):
        occ |= b[:, i] << (8 * i)
    sq = torch.arange(64, device=b.device)
    bits = (occ.unsqueeze(1) >> sq) & 1                  # [B, 64], bit j = square j
    k = torch.cumsum(bits, 1) - 1                         # ordinal of the piece on that square
    kk = k.clamp(min=0)
    byte = torch.gather(b[:, 8:24], 1, kk >> 1)
    code = (byte >> (4 * (kk & 1))) & 15
    pt = code & 7
    their = (code >> 3) & 1
    ksq = b[:, 27]
    opp = b[:, 28]
    hm_us = torch.where(ksq % 8 > 3, 7, 0).unsqueeze(1)
    hm_them = torch.where(opp % 8 > 3, 7, 0).unsqueeze(1)
    occupied = bits == 1
    f_us = their * 384 + pt * 64 + (sq ^ hm_us)
    f_them = (1 - their) * 384 + pt * 64 + (sq ^ hm_them ^ 56)
    f_us = torch.where(occupied, f_us, torch.full_like(f_us, PAD))
    f_them = torch.where(occupied, f_them, torch.full_like(f_them, PAD))
    s = b[:, 24] | (b[:, 25] << 8)
    score = torch.where(s >= 32768, s - 65536, s).to(torch.float32)
    result = b[:, 26].to(torch.float32) / 2.0
    return f_us, f_them, score, result


def features_from_board(board):
    """python-chess Board -> (stm features, nstm features), same mapping as decode()
    (copied from training/pytorch/verify_fidelity.py)."""
    import chess
    stm_white = board.turn == chess.WHITE
    vflip = 0 if stm_white else 56
    ksq = board.king(board.turn) ^ vflip
    opp_ksq = board.king(not board.turn) ^ vflip ^ 56
    hm_us = 7 if (ksq % 8) > 3 else 0
    hm_them = 7 if (opp_ksq % 8) > 3 else 0
    us, them = [], []
    for sqr, pc in board.piece_map().items():
        pt = pc.piece_type - 1
        their = 0 if pc.color == board.turn else 1
        s = sqr ^ vflip
        us.append(their * 384 + pt * 64 + (s ^ hm_us))
        them.append((1 - their) * 384 + pt * 64 + (s ^ hm_them ^ 56))
    return us, them


def reachable_mask():
    """768 booleans: False for inputs that can never be active (pawns on ranks 1/8,
    our king on files E-H, which king mirroring maps away)."""
    m = np.ones(768, dtype=bool)
    for their in (0, 1):
        for pt in range(6):
            for s in range(64):
                f = their * 384 + pt * 64 + s
                if pt == 0 and (s < 8 or s >= 56):
                    m[f] = False
                if their == 0 and pt == 5 and (s % 8) > 3:
                    m[f] = False
    return m


def device_loader(paths, batch_size, dev, decoder=None, **kwargs):
    """SequentialLoader for training on `dev`: except on CUDA, batches are decoded (decoder, default
    decode) on the CPU in the prefetch thread; on CUDA the raw bytes go to the GPU and are decoded there."""
    decoder = decoder or decode
    loader = SequentialLoader(paths, batch_size, transform=decoder if host_decode(dev) else None, **kwargs)
    loader.decoder = decoder
    return loader


def next_batch(loader, dev):
    """The next decoded batch, on `dev`."""
    x = loader.next()
    if loader.transform is not None:
        return to_device(x, dev)
    return loader.decoder(x.to(dev, non_blocking=True))
