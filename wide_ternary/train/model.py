"""
Bot A network: (768 -> HL) x 2 -> 1, dual perspective, shared feature
transformer, horizontal king mirroring -- linrock's architecture -- with a
TERNARY feature transformer trained by fake quantization.

Feature-transformer quantizer (spec item 2), per hidden neuron i:
    delta_i = 0.75 * mean_j |W[i, j]|                       (reachable inputs j)
    Wq[i, j] = sign(W[i, j]) * (|W[i, j]| > delta_i)         in {-1, 0, +1}
    gamma_i  = mean of |W[i, j]| over the surviving j
    forward  : W_eff = Wq * gamma_i
    backward : straight-through to the latent W (identity), and gamma_i is NOT
               detached, so the gradient also reaches W through gamma_i
               (Bi-Real-style magnitude-aware gradient). The surviving set is a
               step function (no gradient). Latent W stays float32 and is clipped to
               +-ft_clip after every step (see clip_weights).

Everything else is linrock's (bullet config + training/pytorch/model.py):
activation SCReLU = clamp(x, 0, 1)^2 (or CReLU = clamp(x, 0, 1) with
--activation crelu), output layer 2*HL -> 1, loss |sigmoid(pred) - target|^2.6,
target = wdl * result + (1 - wdl) * sigmoid(score / 340), output layer and
feature-transformer bias clipped to +-1.98 after every step.

Latent ternary weights are clipped to +-ft_clip (default FT_CLIP = 1.0), so gamma_i <= ft_clip.
Without it (the HL320 run of Nov 2026) AdamW grew the latent weights without bound: gamma went
from 0.03 to 0.63 in the first superbatch and to 3.0 (max 26) by the end, every neuron became a
0/1 step (T_i = round(1/gamma_i) = 1), the loss rose from 0.0121 (superbatch 3) to 0.017 and never
recovered. ft_clip = 0 reproduces that (no clip); keep it for experiments only.

quant="none" gives linrock's float network (all weights clipped to +-1.98): the
same trainer can then reproduce Level 0 in PyTorch as a control.

Inputs that can never be active (pawns on ranks 1/8, our king on files E-H) are
excluded from delta/gamma and kept at zero, as linrock zeroes them before export.
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from data import PAD, reachable_mask
from devices import ft_sum

EVAL_SCALE = 340.0
LOSS_POW = 2.6
WEIGHT_CLIP = 1.98
FT_CLIP = 1.0          # latent ternary weights: gamma_i <= 1, so T_i = round(1/gamma_i) >= 1


class BotA(nn.Module):
    def __init__(self, hidden=256, quant="ternary", activation="screlu", delta_factor=0.75,
                 export_aware=False, ft_clip=FT_CLIP):
        super().__init__()
        # export_aware: also apply the export roundings of the bias (beta_i = round(b_i/gamma_i))
        # and of the activation ceiling (T_i = round(1/gamma_i)) during training, with
        # straight-through rounding. Off by default (the spec quantizes only W).
        self.export_aware = export_aware and quant == "ternary"
        if quant not in ("ternary", "none"):
            raise ValueError("quant must be ternary or none")
        if activation not in ("screlu", "crelu"):
            raise ValueError("activation must be screlu or crelu")
        self.hidden, self.quant, self.activation, self.delta_factor = hidden, quant, activation, delta_factor
        self.ft_clip = ft_clip
        bound = 1.0 / math.sqrt(768)                       # nn.Linear default, as the replica
        self.ft_weight = nn.Parameter(torch.empty(hidden, 768).uniform_(-bound, bound))
        self.ft_bias = nn.Parameter(torch.empty(hidden).uniform_(-bound, bound))
        self.out = nn.Linear(2 * hidden, 1)
        self.register_buffer("valid", torch.from_numpy(reachable_mask()))
        with torch.no_grad():
            self.ft_weight[:, ~self.valid] = 0.0

    # ---- quantizer --------------------------------------------------------------------
    def ternary_parts(self, W=None):
        """(Wq in {-1,0,1}, gamma [HL], surviving mask) from the latent weights."""
        W = self.ft_weight if W is None else W
        valid = self.valid.to(W.dtype)
        absW = W.abs() * valid
        delta = self.delta_factor * absW.sum(1) / valid.sum()
        mask = (absW > delta.unsqueeze(1)) & self.valid
        maskf = mask.to(W.dtype)
        gamma = (absW * maskf).sum(1) / maskf.sum(1).clamp(min=1.0)   # gradient flows to W here
        Wq = torch.sign(W).detach() * maskf
        return Wq, gamma, mask

    def effective_ft(self):
        """Feature-transformer weights used in the forward pass, [HL, 768]."""
        if self.quant == "none":
            return self.ft_weight * self.valid
        Wq, gamma, _ = self.ternary_parts()
        W_ste = self.ft_weight + (Wq - self.ft_weight).detach()     # value Wq, gradient identity
        return W_ste * gamma.unsqueeze(1)

    # ---- forward ----------------------------------------------------------------------
    def act(self, x, ceiling=1.0):
        x = torch.clamp(x, min=0.0)
        x = torch.minimum(x, ceiling) if torch.is_tensor(ceiling) else torch.clamp(x, max=ceiling)
        return x * x if self.activation == "screlu" else x

    def forward(self, f_us, f_them):
        """f_us, f_them: int64 [B, S] feature indices, PAD for empty slots. Returns the
        network output in bullet units (eval = output * 340)."""
        a_us, a_them, ceiling = self.accumulators(f_us, f_them)
        h = torch.cat([self.act(a_us, ceiling), self.act(a_them, ceiling)], 1)
        return self.out(h).squeeze(1)

    def accumulators(self, f_us, f_them):
        """Pre-activation accumulators (a_us, a_them [B, HL]) and the activation ceiling."""
        ceiling = 1.0
        bias = self.ft_bias
        if self.export_aware:
            Wq, gamma, _ = self.ternary_parts()
            W_ste = self.ft_weight + (Wq - self.ft_weight).detach()
            W = W_ste * gamma.unsqueeze(1)
            bias = gamma * round_ste(self.ft_bias / gamma)
            ceiling = gamma * round_ste(1.0 / gamma).clamp(1, 255)
        else:
            W = self.effective_ft()
        table = torch.cat([W.t(), W.new_zeros(1, self.hidden)], 0)   # row PAD = 0
        a_us = ft_sum(f_us, table, PAD) + bias
        a_them = ft_sum(f_them, table, PAD) + bias
        return a_us, a_them, ceiling

    def clip_weights(self):
        with torch.no_grad():
            self.out.weight.clamp_(-WEIGHT_CLIP, WEIGHT_CLIP)
            self.out.bias.clamp_(-WEIGHT_CLIP, WEIGHT_CLIP)
            self.ft_bias.clamp_(-WEIGHT_CLIP, WEIGHT_CLIP)
            if self.quant == "none":
                self.ft_weight.clamp_(-WEIGHT_CLIP, WEIGHT_CLIP)
            elif self.ft_clip > 0:                          # ternary latent weights (gamma <= ft_clip)
                self.ft_weight.clamp_(-self.ft_clip, self.ft_clip)
            self.ft_weight[:, ~self.valid] = 0.0

    # ---- statistics ---------------------------------------------------------------------
    @torch.no_grad()
    def quant_stats(self):
        if self.quant == "none":
            return {}
        Wq, gamma, mask = self.ternary_parts()
        n = self.valid.sum().item() * self.hidden
        z = 1.0 - mask.sum().item() / n
        return {"zero_fraction": z, "entropy_bits": entropy_bits(z),
                "gamma_min": gamma.min().item(), "gamma_mean": gamma.mean().item(),
                "gamma_max": gamma.max().item(), "T_max": round(1.0 / max(gamma.min().item(), 1e-9))}


def round_ste(x):
    """round(x) in the forward pass, identity gradient."""
    return x + (torch.round(x) - x).detach()


def entropy_bits(z):
    """H(z) = h(z) + (1 - z): bits per weight of an ideal coder for ternary weights with
    zero fraction z and equiprobable signs."""
    if z <= 0 or z >= 1:
        return 1.0 - z
    return -(z * math.log2(z) + (1 - z) * math.log2(1 - z)) + (1 - z)


def loss_fn(pred, score, result, wdl):
    target = wdl * result + (1.0 - wdl) * torch.sigmoid(score / EVAL_SCALE)
    return (torch.sigmoid(pred) - target).abs().pow(LOSS_POW).mean()
