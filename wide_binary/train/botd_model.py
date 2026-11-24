"""
Bot D network: a BINARY feature transformer obtained by ternary weight splitting (TWS,
BinaryBERT) of a trained Bot A ("mother", width HLm), then binary fine-tuning.

Structure (BinaryBERT: the split is of WEIGHTS, the neurons stay the same):
    rows 2i and 2i+1 of the latent matrix W [2 HLm, 768] are the two binary halves of
    mother neuron i;   a_i = g_{i,1} * sum_active s_{i,1} + g_{i,2} * sum_active s_{i,2} + b_i
    -> one SCReLU per mother neuron -> output layer 2 x HLm -> 1 (linrock's)
So the engine keeps 2 HLm binary accumulators per side (1 bit per weight, 2 HLm-bit sign
bitmap per input column) and combines each pair with its two scales before the activation.

Binary quantizer (spec item 3), per row r (reachable inputs only):
    D = W[r] - alpha_r          centering; alpha_r is
                                  "learned": a trainable per-row offset, initialised to 0 (default;
                                             keeps the TWS start exact, see ternary_weight_split)
                                  "mean"   : the row mean, recomputed every step (XNOR-Net)
                                  "none"   : 0 (BinaryBERT's BWN)
    s = sign(D) (sign(0) = +1),  g_r = mean |D|   (gradient flows into g_r: Bi-Real)
    forward  W_eff = s * g_r
    backward clipped straight-through: dL/dW = dL/ds * 1{|W| <= 1} (BNN Eq. 4); the latent
             weights are clamped to [-1, 1] after every optimizer step (BinaryConnect)

Ternary weight splitting (spec item 1), row by row: for mother row w (latent), its TWN
ternary row w_q (Bot A's quantizer: delta = 0.75 mean|w|, w_q = sign(w) * (|w| > delta)) and
scale gamma = mean of |w| over I:
    I = {w_q != 0},  J = {w_q = 0, w >= 0},  K = {w_q = 0, w < 0},  n = reachable inputs
    w1 = a w on I,   b + w on J,   b on K            (Eq. 6)
    w2 = (1 - a) w,  -b,           w - b             (Eq. 7)
    a = (S_I - S_J + S_K) / (2 S_I),  b = (n gamma - S_I - S_J - S_K) / (2 (|J| + |K|))   (Eq. 8)
with S_X = sum of |w| over X. a and b are the solution of mean|w1| = mean|w2| = gamma / 2 under
these sign patterns (BinaryBERT's derivation), so w1 + w2 = w and
    s1 = s2 = sign(w) on I,  s1 = +1, s2 = -1 on J and K,  g1 = g2 = gamma / 2
    =>  g1 s1 + g2 s2 = gamma * w_q          exactly the mother's ternary row.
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

from data import PAD, reachable_mask  # noqa: E402  (Bot A)
from model import EVAL_SCALE, WEIGHT_CLIP, BotA, loss_fn  # noqa: E402,F401
from devices import ft_sum  # noqa: E402

LATENT_CLIP = 1.0


class BotD(nn.Module):
    def __init__(self, mother_hidden=144, activation="screlu", center="learned", clipped_ste=True):
        super().__init__()
        if center not in ("learned", "mean", "none"):
            raise ValueError("center must be learned, mean or none")
        if activation not in ("screlu", "crelu"):
            raise ValueError("activation must be screlu or crelu")
        self.mother_hidden, self.width = mother_hidden, 2 * mother_hidden
        self.activation, self.center_mode, self.clipped_ste = activation, center, clipped_ste
        bound = 1.0 / math.sqrt(768)
        self.ft_weight = nn.Parameter(torch.empty(self.width, 768).uniform_(-bound, bound))
        self.center = nn.Parameter(torch.zeros(self.width)) if center == "learned" else None
        self.ft_bias = nn.Parameter(torch.empty(mother_hidden).uniform_(-bound, bound))
        self.out = nn.Linear(2 * mother_hidden, 1)
        self.register_buffer("valid", torch.from_numpy(reachable_mask()))
        with torch.no_grad():
            self.ft_weight[:, ~self.valid] = 0.0

    # ---- quantizer --------------------------------------------------------------------
    def row_center(self, W=None):
        W = self.ft_weight if W is None else W
        if self.center_mode == "learned":
            return self.center
        if self.center_mode == "mean":
            v = self.valid.to(W.dtype)
            return (W * v).sum(1) / v.sum()
        return W.new_zeros(W.shape[0])

    def binary_parts(self, W=None):
        """(signs [2HLm, 768] in {-1, +1}, scales g [2HLm], centered latent D)."""
        W = self.ft_weight if W is None else W
        D = W - self.row_center(W).unsqueeze(1)
        v = self.valid.to(W.dtype)
        g = (D.abs() * v).sum(1) / v.sum()
        s = torch.where(D.detach() >= 0, 1.0, -1.0).to(W.dtype)
        return s, g, D

    def effective_ft(self):
        """[2HLm, 768] binary weights s * g with the clipped straight-through estimator."""
        s, g, D = self.binary_parts()
        if self.clipped_ste:
            gate = (self.ft_weight.detach().abs() <= LATENT_CLIP).to(D.dtype)
            ste = s + (D - D.detach()) * gate
        else:
            ste = s + (D - D.detach())
        return ste * g.unsqueeze(1) * self.valid

    def pair_ft(self):
        """[HLm, 768]: the two halves of every mother neuron, summed (W1 + W2)."""
        W = self.effective_ft()
        return W[0::2] + W[1::2]

    # ---- forward ------------------------------------------------------------------------
    def act(self, x):
        x = torch.clamp(x, 0.0, 1.0)
        return x * x if self.activation == "screlu" else x

    def forward(self, f_us, f_them):
        """768-space feature indices (PAD for empty), as Bot A. Output in bullet units."""
        W = self.pair_ft()
        table = torch.cat([W.t(), W.new_zeros(1, self.mother_hidden)], 0)
        a_us = ft_sum(f_us, table, PAD) + self.ft_bias
        a_them = ft_sum(f_them, table, PAD) + self.ft_bias
        return self.out(torch.cat([self.act(a_us), self.act(a_them)], 1)).squeeze(1)

    def clip_weights(self):
        with torch.no_grad():
            self.ft_weight.clamp_(-LATENT_CLIP, LATENT_CLIP)          # BinaryConnect
            self.ft_weight[:, ~self.valid] = 0.0
            self.out.weight.clamp_(-WEIGHT_CLIP, WEIGHT_CLIP)
            self.out.bias.clamp_(-WEIGHT_CLIP, WEIGHT_CLIP)
            self.ft_bias.clamp_(-WEIGHT_CLIP, WEIGHT_CLIP)

    # ---- statistics -----------------------------------------------------------------------
    @torch.no_grad()
    def stats(self):
        s, g, D = self.binary_parts()
        v = self.valid
        cancel = (s[0::2][:, v] != s[1::2][:, v]).float().mean(1)       # per mother neuron
        W = self.ft_weight[:, v]
        out = {"cancel_frac": cancel.mean().item(), "cancel_min": cancel.min().item(),
               "cancel_max": cancel.max().item(), "g_min": g.min().item(), "g_mean": g.mean().item(),
               "g_max": g.max().item(), "latent_at_clip": (W.abs() >= LATENT_CLIP - 1e-6).float().mean().item()}
        if self.center is not None:
            out["center_absmax"] = self.center.abs().max().item()
        return out


@torch.no_grad()
def ternary_weight_split(mother, center="learned"):
    """TWS of a Bot A checkpoint (row by row). Returns (BotD, info dict)."""
    if mother.quant != "ternary":
        raise ValueError("the mother must be a ternary Bot A network")
    W = mother.ft_weight.double()
    Wq, gamma, mask = mother.ternary_parts(W)
    valid = mother.valid
    I = mask & valid
    zero = valid & ~I
    J = zero & (W >= 0)
    K = zero & (W < 0)
    A = W.abs()
    S_I, S_J, S_K = (A * I).sum(1), (A * J).sum(1), (A * K).sum(1)
    n = valid.sum().double()
    m = zero.sum(1).double()
    a = (S_I - S_J + S_K) / (2 * S_I)
    b = torch.where(m > 0, (n * gamma - S_I - S_J - S_K) / (2 * m.clamp(min=1)), torch.zeros_like(m))
    bad = int(((a <= 0) | (a >= 1)).sum())
    a = a.clamp(1e-3, 1 - 1e-3)
    a1, b1 = a.unsqueeze(1), b.unsqueeze(1)
    zeros = torch.zeros_like(W)
    w1 = torch.where(I, a1 * W, torch.where(J, b1 + W, torch.where(K, b1.expand_as(W), zeros)))
    w2 = torch.where(I, (1 - a1) * W, torch.where(J, -b1.expand_as(W), torch.where(K, W - b1, zeros)))
    d = BotD(mother.hidden, mother.activation, center)
    d.ft_weight[0::2] = w1.float()
    d.ft_weight[1::2] = w2.float()
    if d.center is not None:
        d.center.zero_()
    d.ft_bias.copy_(mother.ft_bias)
    d.out.weight.copy_(mother.out.weight)
    d.out.bias.copy_(mother.out.bias)
    vf = valid.double()
    g1 = (w1.abs() * vf).sum(1) / n
    g2 = (w2.abs() * vf).sum(1) / n
    info = {"mother_hidden": mother.hidden, "binary_width": 2 * mother.hidden,
            "zero_fraction": float(1 - I.sum() / (valid.sum() * W.shape[0])),
            "a_min": float(a.min()), "a_max": float(a.max()), "a_out_of_range": bad,
            "b_min": float(b.min()), "b_max": float(b.max()),
            "scale_error_max": float(torch.maximum((g1 - gamma / 2).abs(), (g2 - gamma / 2).abs()).max()),
            "sum_error_max": float(((w1 + w2 - W) * vf).abs().max()),
            "latent_absmax": float(torch.maximum(w1.abs(), w2.abs()).max())}
    return d, info


def ascii_histogram(values, lo=-1.0, hi=1.0, bins=40, width=60):
    counts, edges = np.histogram(np.clip(values, lo, hi), bins=bins, range=(lo, hi))
    top = max(counts.max(), 1)
    return "\n".join(f"{edges[k]:+6.3f} .. {edges[k + 1]:+6.3f} | {'#' * int(round(width * c / top))}"
                     for k, c in enumerate(counts)), counts.tolist(), edges.tolist()
