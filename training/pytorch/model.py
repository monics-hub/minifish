"""PyTorch replica of linrock's bullet architecture:
    (768 -> HL)x2 -> 1, SCReLU, dual perspective, shared feature transformer.

Matches training/HL64-q96-q144-...rs semantics:
  - SCReLU(x) = clamp(x, 0, 1)^2
  - loss = |sigmoid(pred) - target|^POW, POW = 2.6  (bullet SigmoidMPE)
  - target = wdl * result + (1 - wdl) * sigmoid(score / EVAL_SCALE)
  - all weights clipped to [-1.98, 1.98] after each optimiser step
    (bullet AdamWParams min_weight/max_weight)

This is also the place to add binary/ternary quantization-aware training:
replace `self.ft` weights with an STE-quantized parametrization.
"""
import torch
import torch.nn as nn

EVAL_SCALE = 340.0
LOSS_POW = 2.6
WEIGHT_CLIP = 1.98


def screlu(x):
    return torch.clamp(x, 0.0, 1.0) ** 2


class NNUE(nn.Module):
    def __init__(self, hidden=64):
        super().__init__()
        self.hidden = hidden
        self.ft = nn.Linear(768, hidden)       # feature transformer (shared)
        self.out = nn.Linear(2 * hidden, 1)    # [stm half | nstm half]

    def forward(self, stm, nstm):
        a_us = self.ft(stm)
        a_them = self.ft(nstm)
        h = torch.cat([screlu(a_us), screlu(a_them)], dim=1)
        return self.out(h).squeeze(1)

    def clip_weights(self):
        with torch.no_grad():
            for p in self.parameters():
                p.clamp_(-WEIGHT_CLIP, WEIGHT_CLIP)


def loss_fn(pred, score, result, wdl_blend):
    target = wdl_blend * result + (1.0 - wdl_blend) * torch.sigmoid(score / EVAL_SCALE)
    return (torch.sigmoid(pred) - target).abs().pow(LOSS_POW).mean()
