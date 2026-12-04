"""
The networks. All output one value PER BIN and accept any number of bins
(histos are zero-padded and a mask is given). J1-J3 are fully convolutional; J4 uses attention.

Judge families:
  J1 "BumpNet"             : raw counts                                -> Z per bin
  J2 "network + GP"        : counts + pulls of the GP background       -> Z per bin
  J3 "learned background"  : counts + pulls of the polynomial background -> BACKGROUND per bin, then likelihood scan -> Z
  J4 "transformer"         : counts + pulls of the GP background       -> Z per bin, with attention instead of convolutions
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import N_CHANNELS

FAMILIES = {
    "J1": dict(input="raw", output="z"),
    "J2": dict(input="gp", output="z"),
    "J3": dict(input="poly", output="background"),
    "J4": dict(input="gp", output="z"),
}
# Default sizes drawn by train.py. A transformer layer has more parameters than a convolution block:
# 2 to 4 layers keep J4 between 0.4 and 1.8 M parameters, within the 2.4 M maximum of the other families.
DEFAULT_DEPTHS = {"J1": [8, 12, 16], "J2": [8, 12, 16], "J3": [8, 12, 16], "J4": [2, 3, 4]}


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


class Transformer(nn.Module):
    """
    Same multi-scale convolutional input as Network (each bin first sees its neighbours), then `depth`
    transformer layers: every bin can compare itself directly with every other bin of the histo
    (attention), instead of seeing further and further through dilated convolutions.
    The position is given twice: the bin index (learned embedding) and its fraction of the histo
    (histos have 30 to 99 bins). Padding bins are hidden from the attention.
    Same two outputs as Network.
    """

    def __init__(self, family="J4", width=128, depth=3, dropout=0.05, max_bins=128):
        super().__init__()
        self.settings = dict(family=family, width=width, depth=depth, dropout=dropout)
        self.family = family
        cin = N_CHANNELS[FAMILIES[family]["input"]]
        q = width // 4
        self.stem = nn.ModuleList([nn.Conv1d(cin, q, k, padding=k // 2) for k in (3, 5, 9, 15)])
        self.position = nn.Embedding(max_bins, width)
        self.fraction = nn.Linear(1, width)
        layer = nn.TransformerEncoderLayer(width, nhead=8, dim_feedforward=4 * width, dropout=dropout,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.layers = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(width)
        self.head = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, 2))

    def forward(self, x, mask):
        B, _, N = x.shape
        m = mask.unsqueeze(1).to(x.dtype)
        h = (torch.cat([F.gelu(c(x)) for c in self.stem], 1) * m).transpose(1, 2)     # (B, N, width)
        i = torch.arange(N, device=x.device)
        L = mask.sum(1, keepdim=True).clamp(min=2).to(x.dtype)
        frac = (i[None, :].to(x.dtype) / (L - 1)).clamp(0, 1).unsqueeze(-1)
        h = h + self.position(i)[None] + self.fraction(frac)
        h = self.norm(self.layers(h, src_key_padding_mask=~mask))
        o = self.head(h)                                                               # (B, N, 2)
        per_bin = o[..., 0] * mask
        glob = torch.where(mask, o[..., 1], torch.full_like(o[..., 1], -1e4)).amax(1)
        return per_bin, glob


def n_parameters(model):
    return sum(p.numel() for p in model.parameters())


def build(settings):
    return Transformer(**settings) if settings["family"] == "J4" else Network(**settings)
