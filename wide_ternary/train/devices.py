"""
Device helpers shared by every trainer (Bot A, Bot B, xnor, Bot D).

    default_device()   "cuda" (NVIDIA), else "mps" (Apple silicon GPU, PyTorch's Metal backend),
                       else "cpu"
    synchronize(dev)   wait for queued GPU work (timing)
    host_decode(dev)   True when batches should be decoded on the CPU, in the data loader's prefetch
                       thread: everywhere except CUDA. On CUDA the raw bytes are decoded on the GPU.
                       (MPS has no float64 and only partial int64 kernels; on the CPU the decoding
                       overlaps with the GPU step.)
    ft_sum(idx, table, pad)
                       sum of table rows over the feature indices idx [B, S] (pad = empty slot,
                       table row pad = 0): F.embedding_bag, except on MPS (or NNUE_DENSE_FT=1), where
                       embedding_bag is missing or slow: there a dense one-hot [B, pad+1] matrix times
                       the table, same sums (float rounding order aside), fully supported by Metal.
"""
import os

import torch
import torch.nn.functional as F


def default_device():
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def synchronize(dev):
    dev = torch.device(dev)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    elif dev.type == "mps":
        torch.mps.synchronize()


def host_decode(dev):
    return torch.device(dev).type != "cuda"


def to_device(batch, dev):
    return tuple(t.to(dev, non_blocking=True) for t in batch)


def dense_ft():
    return os.environ.get("NNUE_DENSE_FT") == "1"


def ft_sum(idx, table, pad):
    if idx.device.type == "mps" or dense_ft():
        x = torch.zeros(idx.shape[0], pad + 1, dtype=table.dtype, device=idx.device)
        x.scatter_add_(1, idx, torch.ones_like(idx, dtype=table.dtype))
        return x @ table
    return F.embedding_bag(idx, table, mode="sum", padding_idx=pad)
