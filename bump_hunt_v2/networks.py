"""
The networks. All are "fully convolutional": they output one value PER BIN and accept
any number of bins (histos are zero-padded and a mask is given).

Judge families:
  J1 "BumpNet"             : raw counts                                -> Z per bin
  J2 "network + GP"        : counts + pulls of the GP background       -> Z per bin
  J3 "learned background"  : counts + pulls of the polynomial background -> BACKGROUND per bin, then likelihood scan -> Z
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import N_CHANNELS

FAMILIES = {
    "J1": dict(input="raw", output="z"),
    "J2": dict(input="gp", output="z"),
    "J3": dict(input="poly", output="background"),
}


class Block(nn.Module):
    """Residual block: dilated conv (sees far) -> normalization -> GELU -> 1x1 conv."""

    def __init__(self, c, dilation, dropout):
        super().__init__()
        self.conv = nn.Conv1d(c, c, 3, padding=dilation, dilation=dilation)
        self.norm = nn.GroupNorm(8, c)
        self.proj = nn.Conv1d(c, c, 1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, m):
        h = self.proj(self.drop(F.gelu(self.norm(self.conv(x)))))
        return (x + h) * m


class Network(nn.Module):
    """
    Multi-scale input (kernels 3, 5, 9, 15 in parallel, as in BumpNet), then `depth` residual
    blocks with dilations 1, 2, 4, 8, 16, 1, 2…: after a few blocks, each bin "sees" the whole histo.
    Two outputs: one value per bin (Z, or a correction to the log of the background) and a global
    "bump or not" score (auxiliary task, helps learning).
    """

    def __init__(self, family="J1", width=96, depth=12, dropout=0.05):
        super().__init__()
        self.settings = dict(family=family, width=width, depth=depth, dropout=dropout)
        self.family = family
        cin = N_CHANNELS[FAMILIES[family]["input"]]
        q = width // 4
        self.stem = nn.ModuleList([nn.Conv1d(cin, q, k, padding=k // 2) for k in (3, 5, 9, 15)])
        self.blocks = nn.ModuleList([Block(width, 2 ** (i % 5), dropout) for i in range(depth)])
        self.head = nn.Sequential(nn.Conv1d(width, width, 1), nn.GELU(), nn.Conv1d(width, 2, 1))

    def forward(self, x, mask):
        m = mask.unsqueeze(1).to(x.dtype)
        h = torch.cat([F.gelu(c(x)) for c in self.stem], 1) * m
        for b in self.blocks:
            h = b(h, m)
        o = self.head(h)
        per_bin = o[:, 0] * mask
        glob = torch.where(mask, o[:, 1], torch.full_like(o[:, 1], -1e4)).amax(1)
        return per_bin, glob


def n_parameters(model):
    return sum(p.numel() for p in model.parameters())


def build(settings):
    return Network(**settings)
