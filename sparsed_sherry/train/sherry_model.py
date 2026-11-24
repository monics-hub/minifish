"""
Bot B network: (736 -> HL) x 2 -> 1, dual perspective, shared feature transformer,
horizontal king mirroring (linrock's architecture), with a 3:4 structured-sparse
ternary feature transformer ("Sherry").

Inputs (spec item 1). linrock's 768 inputs are 2 sides x 6 piece types x 64 squares,
    feature768 = 384 * their + 64 * piece_type + square      (bullet's Chess768 order)
Pawns can never stand on ranks 1/8, so those 32 inputs are removed:
    pawn  : feature736 = 368 * their + (square - 8)            square in a2..h7
    other : feature736 = 368 * their + 48 + 64 * (pt - 1) + square
King mirroring flips files only (square ^ 7) and the other perspective flips ranks
(square ^ 56): both keep a pawn on ranks 2..7, so the mapping is applied after the
mirroring, unchanged. The data decoder (wide_ternary/train/data.py) still produces
768-space indices; the model maps them through a 769-entry table (`remap`).

Blocks (spec item 3): the 736 inputs of a neuron form 184 blocks of 4 consecutive
inputs = 4 consecutive squares of one piece type and side (48 and 64 are multiples of
4), e.g. "our knights on a1-d1". Our own king is always on files A-D (mirroring), so
the 8 blocks "our king on e..h" are never active: they are kept at zero during training,
excluded from gamma, and exported as a constant code (compresses to almost nothing).

Quantizers, per neuron i (row W[i, :] of latent float weights):
  sherry  (Bot B): in every block zero the entry of smallest |w| (first one on ties),
          sign() of the other three (sign(0) = +1)   -> exactly one zero per block
  atmost3 (ablation B'): the same top-3 mask, AND |w| > delta_i = 0.75 * mean_j |W[i, j]|
          (TWN threshold over the reachable inputs)    -> at most 3 nonzero per block
  none    : float network (control)
  gamma_i = mean |w| over the surviving entries of row i (reachable blocks only).
The mask is recomputed from the latent weights at every forward pass ("quant-then-mask").

Backward (spec item 3, dual straight-through estimator):
  ste="identity" (default): W_eff = W + (gamma * Wq - W).detach(): the gradient reaches
          ALL latent weights unchanged, the masked ones included (BitNet-style; gamma gets
          no gradient).
  ste="scaled": Bot A's estimator, W_eff = (W + (Wq - W).detach()) * gamma, gamma not
          detached (gradient scaled by gamma and a magnitude term through gamma).

Arenas (spec item 4): during training the feature transformer is
    W_used = W_eff + lambda_t * W           (x @ (Wq * gamma)^T + lambda_t * x @ W^T + b)
with lambda_t set by the trainer (`set_lambda`); lambda = 0 gives the pure 3:4 network
that is exported.

Everything else is linrock's: SCReLU (or CReLU), output layer 2*HL -> 1, loss
|sigmoid(pred) - target|^2.6, output layer and FT bias clipped to +-1.98.
"""
import math
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
BOTA_TRAIN = os.path.normpath(os.path.join(HERE, "..", "..", "wide_ternary", "train"))
if BOTA_TRAIN not in sys.path:
    sys.path.append(BOTA_TRAIN)

from model import EVAL_SCALE, WEIGHT_CLIP, entropy_bits, loss_fn  # noqa: E402,F401  (Bot A)
from devices import ft_sum  # noqa: E402

N_IN = 736
PER_SIDE = 368
PAD = N_IN                      # empty slot after remapping (zero row)
PAD768 = 768                    # empty slot as produced by the data decoder
N_BLOCKS = N_IN // 4            # 184
INVALID = -1


def idx736(their, pt, sq):
    """768-space (their, piece type, square) -> 736-space index; INVALID for pawns on ranks 1/8."""
    if pt == 0:
        return INVALID if (sq < 8 or sq >= 56) else their * PER_SIDE + sq - 8
    return their * PER_SIDE + 48 + 64 * (pt - 1) + sq


def remap_table():
    """int64 [769]: 768-space feature -> 736-space feature (INVALID for impossible inputs),
    PAD768 -> PAD."""
    t = np.full(PAD768 + 1, INVALID, dtype=np.int64)
    for their in (0, 1):
        for pt in range(6):
            for sq in range(64):
                t[their * 384 + pt * 64 + sq] = idx736(their, pt, sq)
    t[PAD768] = PAD
    return t


def index768():
    """int64 [736]: inverse of remap_table (736-space -> 768-space)."""
    t = remap_table()
    inv = np.full(N_IN, -1, dtype=np.int64)
    for f in range(768):
        if t[f] >= 0:
            inv[t[f]] = f
    assert (inv >= 0).all()
    return inv


def reachable736():
    """736 booleans: False for our king on files E-H (never active after king mirroring)."""
    m = np.ones(N_IN, dtype=bool)
    for sq in range(64):
        if sq % 8 > 3:
            m[idx736(0, 5, sq)] = False
    return m


def block_reachable():
    r = reachable736().reshape(N_BLOCKS, 4)
    assert (r.all(1) == r.any(1)).all(), "a block mixes reachable and unreachable inputs"
    return r.all(1)


def file_block_order():
    """The 184 blocks in file order (spec item 5: transposed, grouped by piece type like
    linrock): for piece type P N B R Q K, side (ours, theirs), squares in steps of 4."""
    order = []
    for pt in range(6):
        for their in (0, 1):
            for sq0 in (range(8, 56, 4) if pt == 0 else range(0, 64, 4)):
                order.append(idx736(their, pt, sq0) // 4)
    assert sorted(order) == list(range(N_BLOCKS))
    return np.array(order, dtype=np.int64)


class BotB(nn.Module):
    def __init__(self, hidden=320, quant="sherry", activation="screlu", ste="identity", delta_factor=0.75):
        super().__init__()
        if quant not in ("sherry", "atmost3", "none"):
            raise ValueError("quant must be sherry, atmost3 or none")
        if activation not in ("screlu", "crelu"):
            raise ValueError("activation must be screlu or crelu")
        if ste not in ("identity", "scaled"):
            raise ValueError("ste must be identity or scaled")
        self.hidden, self.quant, self.activation, self.ste = hidden, quant, activation, ste
        self.delta_factor = delta_factor
        bound = 1.0 / math.sqrt(768)                     # same initial scale as linrock / Bot A
        self.ft_weight = nn.Parameter(torch.empty(hidden, N_IN).uniform_(-bound, bound))
        self.ft_bias = nn.Parameter(torch.empty(hidden).uniform_(-bound, bound))
        self.out = nn.Linear(2 * hidden, 1)
        self.register_buffer("remap", torch.from_numpy(np.where(remap_table() < 0, PAD, remap_table())))
        self.register_buffer("valid", torch.from_numpy(reachable736()))
        self.register_buffer("blk_valid", torch.from_numpy(block_reachable()))
        self.register_buffer("lam", torch.zeros(()), persistent=False)     # Arenas lambda_t
        self._prev_mask = None
        with torch.no_grad():
            self.ft_weight[:, ~self.valid] = 0.0

    def set_lambda(self, value):
        self.lam.fill_(float(value))

    # ---- quantizer --------------------------------------------------------------------
    def quant_parts(self, W=None):
        """(Wq [HL, 736] in {-1, 0, 1}, gamma [HL], surviving mask [HL, 736], zero position
        [HL, 184]). For sherry, Wq of the never-active blocks is the constant code
        (zero at position 0, three +1), which is what the file stores; they never count."""
        W = self.ft_weight if W is None else W
        hl = W.shape[0]
        a = W.detach().abs().view(hl, N_BLOCKS, 4)
        zpos = torch.where(self.blk_valid, a.argmin(-1), torch.zeros_like(a[..., 0], dtype=torch.long))
        keep = torch.ones_like(a, dtype=torch.bool).scatter_(-1, zpos.unsqueeze(-1), False).view(hl, N_IN)
        if self.quant == "atmost3":
            validf = self.valid.to(W.dtype)
            delta = self.delta_factor * (W.detach().abs() * validf).sum(1) / validf.sum()
            keep = keep & (W.detach().abs() > delta.unsqueeze(1)) & self.valid
        mask = keep & self.valid
        maskf = mask.to(W.dtype)
        gamma = (W.abs() * maskf).sum(1) / maskf.sum(1).clamp(min=1.0)
        sgn = torch.where((W.detach() >= 0) | ~self.valid, 1.0, -1.0).to(W.dtype)
        Wq = sgn * keep.to(W.dtype)
        return Wq, gamma, mask, zpos

    def effective_ft(self):
        """Feature-transformer weights used in the forward pass, [HL, 736]."""
        W = self.ft_weight
        if self.quant == "none":
            return W * self.valid
        Wq, gamma, _, _ = self.quant_parts()
        if self.ste == "identity":
            W_eff = W + (gamma.unsqueeze(1) * Wq - W).detach()
        else:
            W_eff = (W + (Wq - W).detach()) * gamma.unsqueeze(1)
        return W_eff + self.lam * W                       # Arenas residual (lambda = 0 at export)

    # ---- forward ----------------------------------------------------------------------
    def act(self, x):
        x = torch.clamp(x, 0.0, 1.0)
        return x * x if self.activation == "screlu" else x

    def forward(self, f_us, f_them):
        """f_us, f_them: int64 [B, S] 768-space feature indices (PAD768 for empty slots),
        as produced by wide_ternary's decode() / features_from_board(). Returns the output
        in bullet units (eval = output * 340)."""
        W = self.effective_ft()
        table = torch.cat([W.t(), W.new_zeros(1, self.hidden)], 0)        # row PAD = 0
        a_us = ft_sum(self.remap[f_us], table, PAD) + self.ft_bias
        a_them = ft_sum(self.remap[f_them], table, PAD) + self.ft_bias
        h = torch.cat([self.act(a_us), self.act(a_them)], 1)
        return self.out(h).squeeze(1)

    def clip_weights(self):
        with torch.no_grad():
            self.out.weight.clamp_(-WEIGHT_CLIP, WEIGHT_CLIP)
            self.out.bias.clamp_(-WEIGHT_CLIP, WEIGHT_CLIP)
            self.ft_bias.clamp_(-WEIGHT_CLIP, WEIGHT_CLIP)
            if self.quant == "none":
                self.ft_weight.clamp_(-WEIGHT_CLIP, WEIGHT_CLIP)
            self.ft_weight[:, ~self.valid] = 0.0

    # ---- statistics ---------------------------------------------------------------------
    @torch.no_grad()
    def quant_stats(self):
        if self.quant == "none":
            return {}
        Wq, gamma, mask, _ = self.quant_parts()
        n = self.valid.sum().item() * self.hidden
        z = 1.0 - mask.sum().item() / n
        out = {"zero_fraction": z, "gamma_min": gamma.min().item(), "gamma_mean": gamma.mean().item(),
               "gamma_max": gamma.max().item(), "T_max": round(1.0 / max(gamma.min().item(), 1e-9))}
        if self.quant == "atmost3":
            out["entropy_bits"] = entropy_bits(z)
        m = mask[:, self.valid]
        if self._prev_mask is not None and self._prev_mask.shape == m.shape:
            out["mask_changed"] = (m != self._prev_mask).float().mean().item()   # since the last call
        self._prev_mask = m.clone()
        out.update(trap_stats(self))
        return out


@torch.no_grad()
def normalized_latents(model):
    """u = W[i, j] / gamma_i over the reachable inputs (flattened, float64 numpy)."""
    _, gamma, _, _ = model.quant_parts()
    u = model.ft_weight[:, model.valid] / gamma.clamp(min=1e-12).unsqueeze(1)
    return u.detach().cpu().double().numpy().reshape(-1)


def bimodality(x):
    """Sarle's bimodality coefficient (skew^2 + 1) / kurtosis: 1/3 normal, 5/9 uniform,
    1 for two values. Above 5/9 suggests two modes."""
    x = x - x.mean()
    m2 = (x * x).mean()
    if m2 <= 0:
        return 1.0
    skew = (x ** 3).mean() / m2 ** 1.5
    kurt = (x ** 4).mean() / m2 ** 2
    return float((skew * skew + 1) / kurt)


@torch.no_grad()
def trap_stats(model):
    """Weight-trapping indicators (spec item 8): do the latent weights collapse onto two
    values? bimodality of u = W/gamma and of |u|, and the share of weights within 5% of
    +-gamma."""
    u = normalized_latents(model)
    au = np.abs(u)
    return {"bc_u": bimodality(u), "bc_abs_u": bimodality(au), "near_gamma": float((np.abs(au - 1) < 0.05).mean())}


@torch.no_grad()
def latent_histogram(model, bins=161, lim=4.0):
    """Histogram of u = W/gamma (reachable inputs) plus the trapping indicators and, for the
    3:4 quantizer, the histogram of |u| of the zeroed (smallest) entry of each block."""
    u = normalized_latents(model)
    counts, edges = np.histogram(np.clip(u, -lim, lim), bins=bins, range=(-lim, lim))
    out = {"bins": edges.tolist(), "counts": counts.tolist(), **trap_stats(model),
           "abs_u_percentiles": {str(p): float(np.percentile(np.abs(u), p)) for p in (1, 5, 25, 50, 75, 95, 99)}}
    Wq, gamma, mask, zpos = model.quant_parts()
    if model.quant == "sherry":
        a = (model.ft_weight.abs() / gamma.clamp(min=1e-12).unsqueeze(1)).view(model.hidden, N_BLOCKS, 4)
        zeroed = torch.gather(a, -1, zpos.unsqueeze(-1)).squeeze(-1)[:, model.blk_valid]
        zc, ze = np.histogram(np.clip(zeroed.detach().cpu().double().numpy().reshape(-1), 0, lim), bins=80, range=(0, lim))
        out["zeroed_abs_u"] = {"bins": ze.tolist(), "counts": zc.tolist()}
    return out


def ascii_histogram(h, width=60, rows=41):
    """Compact text rendering of latent_histogram()['counts'] (merged into `rows` rows)."""
    c = np.array(h["counts"], dtype=np.float64)
    e = np.array(h["bins"])
    k = int(math.ceil(len(c) / rows))
    starts = list(range(0, len(c), k))
    sums = [c[r:r + k].sum() for r in starts]
    top = max(max(sums), 1.0)
    return "\n".join(f"{e[r]:+6.2f} .. {e[min(r + k, len(c))]:+6.2f} | {'#' * int(round(width * v / top))}"
                     for r, v in zip(starts, sums))
