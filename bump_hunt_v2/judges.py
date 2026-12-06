"""
The jury: computes each judge's Z(m) curve on a stock, then the features for the meta-judge.

Judges:
  J1 ... J6       : the networks (files models/J?_best.pt, or the "lineages" for a wider jury)
  S_poly          : classical likelihood scan, background = log-polynomial regression + edge terms
  S_gp            : likelihood scan, background = Gaussian process
  (oracle)        : true_z, the scan with the TRUE background: the theoretical limit, never used by the meta-judge
"""
import time
from pathlib import Path

import numpy as np
import torch

from common import DEVICE, polynomial_background, scan_z, to_tensors
from networks import FAMILIES, build
from train import output_and_z


def load_models(folder, pattern="*_best.pt"):
    models = {}
    for f in sorted(Path(folder).glob(pattern)):
        ck = torch.load(f, map_location=DEVICE, weights_only=False)
        m = build(ck["settings"]).to(DEVICE)
        m.load_state_dict(ck["state"])
        m.eval()
        name = f.stem.replace("_best", "")
        models[name] = (m, ck["settings"]["family"])
    return models


@torch.no_grad()
def compute_judges(stock, models, batch=256, scans=True):
    """Returns (dict name -> Z (M, N), dict name -> ms per histo, backgrounds learned by J3 (or J6) (M, N) or None)."""
    M = len(stock["label"])
    zs, times, bkg_j3 = {}, {}, None
    if "poly_bkg" not in stock:
        stock["poly_bkg"] = np.concatenate([
            polynomial_background(torch.from_numpy(stock["counts"][a:a + batch]).to(DEVICE),
                                  torch.from_numpy(stock["mask"][a:a + batch]).to(DEVICE)).cpu().numpy()
            for a in range(0, M, batch)])
    for name, (m, fam) in models.items():
        if FAMILIES[fam]["input"] == "gp" and "gp_bkg" not in stock:
            print(f"  {name} skipped: no GP background in this stock (python add_backgrounds.py …)")
            continue
        outputs, bkgs = [], []
        t = time.time()
        for a in range(0, M, batch):
            b = to_tensors(stock, np.arange(a, min(M, a + batch)))
            per_bin, _, z = output_and_z(m, b, fam)
            outputs.append(z.cpu().numpy())
            if FAMILIES[fam]["output"] == "background":
                bkgs.append(per_bin.cpu().numpy())
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        times[name] = 1000 * (time.time() - t) / M
        zs[name] = np.concatenate(outputs)
        if FAMILIES[fam]["output"] == "background" and (bkg_j3 is None or fam == "J3"):
            bkg_j3 = np.concatenate(bkgs)
    if scans:
        for name, key in (("S_poly", "poly_bkg"), ("S_gp", "gp_bkg")):
            if key not in stock:
                continue
            t = time.time()
            out = []
            for a in range(0, M, batch):
                b = to_tensors(stock, np.arange(a, min(M, a + batch)))
                out.append(scan_z(b["counts"], b[key].float(), b["mask"]).cpu().numpy())
            times[name] = 1000 * (time.time() - t) / M
            zs[name] = np.concatenate(out)
    return zs, times, bkg_j3


def features(zs, mask, names, rich=False):
    """For each judge: max Z, position of the max (fraction of the histo), peak width; + agreement between judges.
    rich=True adds, for each judge, its Z at the jury's consensus position (median of the judges' peaks), and the
    spread of the judges' peak positions: a judge whose own peak is elsewhere can still vouch for the consensus bump."""
    nb = mask.sum(1)
    cols, argmaxes, curves = [], [], []
    for n in names:
        z = np.where(mask, zs[n], -np.inf)
        zm = z.max(1)
        am = z.argmax(1)
        near = np.abs(np.arange(mask.shape[1])[None] - am[:, None]) <= 5
        width = ((z > 0.5 * zm[:, None]) & near & mask).sum(1)
        cols += [zm, am / np.maximum(nb - 1, 1), width]
        argmaxes.append(am)
        curves.append(np.where(mask, zs[n], 0.0))
    A = np.stack(argmaxes, 1)
    med = np.median(A, 1, keepdims=True)
    agreement = (np.abs(A - med) <= 2).sum(1)
    cols.append(agreement)
    if rich:
        c = np.round(med[:, 0]).astype(int)
        rows = np.arange(len(c))
        for z in curves:                                   # Z of each judge at the consensus bin (best of +-1 bin)
            lo, hi = np.clip(c - 1, 0, None), np.minimum(c + 1, nb - 1)
            cols.append(np.maximum.reduce([z[rows, lo], z[rows, c], z[rows, hi]]))
        cols.append(A.std(1) / np.maximum(nb - 1, 1))
    return np.stack(cols, 1).astype(float)
