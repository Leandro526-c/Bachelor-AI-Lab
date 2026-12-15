"""Load the public HEPData spectra used for the Kaluza-Klein comb test.

The four HEPData archives were downloaded by Leandro on 2026-12-15 (CSV format) and are
stored unchanged in real_data/hepdata/ (SHA-256 in the lab notebook). They are unpacked
into research/kk_comb/_extracted/ (ignored by git).

BLINDING: `load(name, observed=False)` returns bin edges, the experiment's background
prediction (when published) and the mass resolution, but NOT the observed counts.
Observed counts are only read with observed=True, which only unblind.py does.
`total_observed()` returns a single number (the total number of events in the fit range),
used to normalise the synthetic background of the validation toys.
"""
import os
import tarfile
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ARCHIVES = os.path.join(HERE, "..", "..", "real_data", "hepdata")
EXTRACT = os.path.join(HERE, "_extracted")


def _extract():
    os.makedirs(EXTRACT, exist_ok=True)
    for fn in sorted(os.listdir(ARCHIVES)):
        if not fn.endswith(".tar.gz"):
            continue
        dest = os.path.join(EXTRACT, fn[:-7])
        if os.path.isdir(dest):
            continue
        with tarfile.open(os.path.join(ARCHIVES, fn)) as tar:
            tar.extractall(dest, filter="data")


def _path(record, filename):
    _extract()
    base = os.path.join(EXTRACT, record)
    for root, _, files in os.walk(base):
        if filename in files:
            return os.path.join(root, filename)
    raise FileNotFoundError(f"{filename} not found in {record}")


def _blocks(path):
    """HEPData CSV: blocks separated by blank lines, each = '#:' comments, one header row,
    numeric rows. Returns a list of (header string, 2-D float array)."""
    out = []
    for raw in open(path, encoding="utf-8").read().split("\n\n"):
        lines = [l for l in raw.splitlines() if l.strip() and not l.startswith("#")]
        if len(lines) < 2:
            continue
        header, rows = lines[0], []
        for l in lines[1:]:
            try:
                rows.append([float(v) for v in l.split(",")])
            except ValueError:
                break
        out.append((header, np.array(rows)))
    return out


def _pick(path, keyword):
    for header, arr in _blocks(path):
        if keyword.lower() in header.lower():
            return arr
    raise KeyError(f"no block with '{keyword}' in {path}")


@dataclass
class Spectrum:
    name: str
    label: str
    edges: np.ndarray                       # bin edges in GeV (fit range only)
    bkg_pred: Optional[np.ndarray]          # experiment's background prediction (events per bin) or None
    resolution: Callable                    # m -> list of (weight, sigma_GeV)
    observed: Optional[np.ndarray] = None   # events per bin, only after unblinding
    source: str = ""
    notes: list = field(default_factory=list)

    @property
    def centres(self):
        return 0.5 * (self.edges[1:] + self.edges[:-1])

    @property
    def widths(self):
        return np.diff(self.edges)


# ---------------------------------------------------------------- mass resolutions
def _res_atlas_gg(m):
    # ATLAS diphoton, spin-2 signal: Double-Sided Crystal Ball core width (HEPData table 16)
    return [(1.0, 1.460 + 5.666e-3 * m)]


def _res_atlas_ee(m):
    # ATLAS dielectron (HEPData table 23): relative widths of the Crystal Ball and Gaussian parts and
    # the mixing parameter kappa. Approximated as two Gaussians with weights kappa and 1-kappa.
    s_cb = np.sqrt(0.0136624**2 + (0.230678 / np.sqrt(m))**2 + (1.73254 / m)**2)
    s_g = np.sqrt(0.00553858**2 + (0.140909 / np.sqrt(m))**2 + (0.644418 / m)**2)
    k = 0.347003 + 0.135768 * np.exp(-0.00372497 * m) - 2.2822e-5 * m + 5.06351e-13 * m**3
    k = float(np.clip(k, 0.0, 1.0))
    return [(k, s_cb * m), (1 - k, s_g * m)]


def _res_atlas_mm(m):
    # ATLAS dimuon (HEPData table 24), same approximation
    s_cb = 0.0836349 - 8.98476 / m + 491.19 / m**2 + 5.18068e-5 * m - 3.45042e-10 * m**2
    s_g = 0.0214264 - 0.795058 / m + 15.4726 / m**2 + 3.38205e-5 * m - 1.64984e-9 * m**2
    k = 0.235477 - 31.2227 / m + 3447.34 / m**2 + 4.54408e-5 * m - 3.25374e-9 * m**2
    k = float(np.clip(k, 0.0, 1.0))
    return [(k, s_cb * m), (1 - k, s_g * m)]


def _cms_res(filename, weights):
    path = _path("HEPData-ins1849964-v2-csv", filename)
    tabs = [arr for _, arr in _blocks(path)]

    def res(m):
        return [(w, np.interp(m, t[:, 0], t[:, 1]) / 100.0 * m) for w, t in zip(weights, tabs)]
    return res


def _res_atlas_4l(m):
    # ATLAS 4-lepton: no parameterisation in HEPData; 2 % of the mass (typical value, assumption)
    return [(1.0, 0.02 * m)]


# ---------------------------------------------------------------- spectra
FIT_RANGES = {  # GeV; chosen before looking at any observed count
    "atlas_gg": (250.0, 2400.0),
    "atlas_ee": (250.0, 3000.0),
    "atlas_mm": (250.0, 3000.0),
    "cms_ee": (250.0, 3000.0),
    "cms_mm": (250.0, 3000.0),
    "atlas_4l": (245.0, 2195.0),
}
NAMES = list(FIT_RANGES)


def _in_range(lo, hi, name):
    a, b = FIT_RANGES[name]
    return (lo >= a - 1e-6) & (hi <= b + 1e-6)


def _raw(name):
    """Returns (lo, hi, observed counts, background prediction or None, label, source)."""
    if name == "atlas_gg":
        p = _path("HEPData-ins1849059-v2-csv", "Table10.csv")
        a = _pick(p, "Events")                         # Events / bin width
        lo, hi = a[:, 1], a[:, 2]
        return lo, hi, a[:, 3] * (hi - lo), None, "ATLAS diphoton 139/fb", "arXiv:2102.13405, HEPData ins1849059 t10"
    if name in ("atlas_ee", "atlas_mm"):
        fn = "Dielectroninvariantmassspectrum.csv" if name == "atlas_ee" else "Dimuoninvariantmassspectrum.csv"
        a = _pick(_path("HEPData-ins1725190-v3-csv", fn), "Events")   # Events / 10 GeV
        lo, hi = a[:, 1], a[:, 2]
        lab = "ATLAS dielectron 139/fb" if name == "atlas_ee" else "ATLAS dimuon 139/fb"
        return lo, hi, a[:, 3] * (hi - lo) / 10.0, None, lab, "arXiv:1903.06248, HEPData ins1725190"
    if name in ("cms_ee", "cms_mm"):
        fn = "Dielectronmassdistribution.csv" if name == "cms_ee" else "Dimuonmassdistribution.csv"
        p = _path("HEPData-ins1849964-v2-csv", fn)
        d, b = _pick(p, "observed data"), _pick(p, "total background estimate")
        lo, hi = d[:, 1], d[:, 2]
        bmap = {round(l, 3): v for l, v in zip(b[:, 1], b[:, 3])}
        bk = np.array([bmap.get(round(l, 3), np.nan) for l in lo]) * (hi - lo)
        lab = "CMS dielectron 140/fb" if name == "cms_ee" else "CMS dimuon 140/fb"
        return lo, hi, d[:, 3] * (hi - lo), bk, lab, "arXiv:2103.02708, HEPData ins1849964"
    if name == "atlas_4l":
        lo = hi = None
        obs = bkg = 0
        for t in ("Table1.csv", "Table2.csv", "Table3.csv", "Table4.csv", "Table5.csv"):
            p = _path("HEPData-ins1820316-v1-csv", t)
            blocks = _blocks(p)
            d = [a for h, a in blocks if "Data [" in h][0]
            b = [a for h, a in blocks if "Background [" in h][0]
            # all categories have 30 GeV bins and the published values are events per bin
            # (checked: they are integers; the VBF table is labelled "Events / 20 GeV" but its
            # values are integer counts per 30 GeV bin, so no rescaling is applied)
            l_, h_ = d[:, 1], d[:, 2]
            bmap = {l: v for l, v in zip(b[:, 1], b[:, 3])}
            b_ = np.array([bmap.get(l, 0.0) for l in l_])
            d_ = d[:, 3]
            # put every category on a common 30 GeV grid starting at 215 GeV
            grid = np.arange(215.0, 2195.0 + 1e-6, 30.0)
            o_g, b_g = np.zeros(len(grid) - 1), np.zeros(len(grid) - 1)
            idx = np.searchsorted(grid, 0.5 * (l_ + h_)) - 1
            ok = (idx >= 0) & (idx < len(grid) - 1)
            np.add.at(o_g, idx[ok], d_[ok])
            np.add.at(b_g, idx[ok], b_[ok])
            obs, bkg, lo, hi = obs + o_g, bkg + b_g, grid[:-1], grid[1:]
        return lo, hi, obs, bkg, "ATLAS ZZ->4l 139/fb (5 categories summed)", "arXiv:2009.14791, HEPData ins1820316 t1-t5"
    raise KeyError(name)


RESOLUTION = {
    "atlas_gg": _res_atlas_gg,
    "atlas_ee": _res_atlas_ee,
    "atlas_mm": _res_atlas_mm,
    "atlas_4l": _res_atlas_4l,
}


def load(name, observed=False):
    lo, hi, obs, bkg, label, source = _raw(name)
    keep = _in_range(lo, hi, name)
    edges = np.append(lo[keep], hi[keep][-1])
    if not np.allclose(lo[keep][1:], hi[keep][:-1]):
        raise ValueError(f"{name}: bins are not contiguous")
    if name == "cms_ee":
        res = _cms_res("Dielectronmassresolutionasafunctionofdielectronmass.csv", (0.6, 0.4))
    elif name == "cms_mm":
        res = _cms_res("Dimuonmassresolutionasafunctionofdimuonmass.csv", (0.5, 0.5))
    else:
        res = RESOLUTION[name]
    s = Spectrum(name, label, edges, None if bkg is None else bkg[keep], res, source=source)
    if observed:
        s.observed = np.round(obs[keep]).astype(int)
    return s


def integrality(name):
    """Largest distance of the observed counts to an integer (checks the unit conversion
    without printing any count)."""
    lo, hi, obs, _, _, _ = _raw(name)
    keep = _in_range(lo, hi, name)
    return float(np.max(np.abs(obs[keep] - np.round(obs[keep]))))


def total_observed(name):
    lo, hi, obs, _, _, _ = _raw(name)
    return float(obs[_in_range(lo, hi, name)].sum())
