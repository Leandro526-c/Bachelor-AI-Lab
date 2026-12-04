"""
The likelihood scan of the FIRST challenge (3–4 November 2026, 92% on the 100 real histos), applied as is
to the Bump_Generation data, to compare the old method with the new judges.

Method (unchanged, copied from the first challenge's scan_vraisemblance.py):
  1. fit the background with 4 families (dijet, sharp drop, floor, exp(degree-4 polynomial)) by Poisson likelihood,
     and keep the best one;
  2. look for a Gaussian (width 0.5 to 4 bins) everywhere except in the first 3 and last 3 bins;
  3. redo the full background + Gaussian fit;
  4. Z = √(Δ deviance); original decision rule: BUMP if Z > 3.5.

It is slow (≈ 2 s per histo per core), so it runs on a randomly drawn subset of the test stock.
The result is read automatically by evaluate.py, which compares all judges on this same subset.

    python old_scan.py stocks/test.npz --n 5000 --cores 20      # ≈ 10 min
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

warnings.filterwarnings("ignore")
THRESHOLD = 3.5


def deviance(mu, n):
    """−2 log(Poisson likelihood), up to a constant (≈ χ² when all is well)."""
    mu = np.maximum(mu, 1e-9)
    term = np.where(n > 0, n * np.log(n / mu), 0)
    return 2 * np.sum(mu - n + term)


def minimize_twice(f, p0):
    r = minimize(f, p0, method="Nelder-Mead", options=dict(maxiter=40000, maxfev=40000, xatol=1e-9, fatol=1e-9))
    return minimize(f, r.x, method="Nelder-Mead", options=dict(maxiter=40000, maxfev=40000))


# ---- the 4 background families (x = mass / max mass) ---------------------------------------
def dijet(p, c, cm):
    x = c / (1.05 * cm)
    return np.exp(p[0]) * np.clip(1 - x, 1e-9, None) ** p[1] / x ** (p[2] + p[3] * np.log(x))

def drop(p, c, cm):
    x = c / cm
    return np.exp(p[0] + p[1] * x) * np.clip(1 + np.exp(p[3]) - x, 1e-9, None) ** p[2]

def exp_poly4(p, c, cm):
    return np.exp(np.polyval(p, c / cm))

def floor(p, c, cm):
    return np.exp(p[0]) * (c / cm) ** p[1] + np.exp(p[2])


def fit_background(c, n):
    """Tries the 4 families and returns (deviance, function, parameters) of the best one."""
    cm = c.max()
    starts = {
        dijet:     [[np.log(n[0]) + 2 * np.log(c[0] / (1.05 * cm)), q, 2, 0] for q in (1, 5)],
        drop:      [[np.log(n[0]) + 2, -3, a, b] for a in (0.5, 2) for b in (-3, -1)],
        exp_poly4: [list(np.polyfit(c / cm, np.log(np.maximum(n, 1)), 4))],
        floor:     [[np.log(n[0]) + 4 * np.log(c[0] / cm), -4, np.log(max(n[-10:].mean(), 1))]],
    }
    best = (np.inf, None, None)
    for f, p0s in starts.items():
        for p0 in p0s:
            r = minimize_twice(lambda p: deviance(f(p, c, cm), n), p0)
            if r.fun < best[0]:
                best = (r.fun, f, r.x)
    return best


def scan(c, n):
    """Returns (Z, bump position in GeV, width in bins, background name)."""
    w, cm = c[1] - c[0], c.max()
    D0, f, p = fit_background(c, n)
    bkg = f(p, c, cm)
    k = len(p)

    # a) coarse search: Gaussian on top of the fixed background, at each position and 5 widths
    best = (0, None)
    for j in range(3, len(c) - 3):
        for s in (0.6 * w, 1.0 * w, 1.5 * w, 2.5 * w, 4 * w):
            g = np.exp(-(c - c[j]) ** 2 / (2 * s * s))
            A = max(0, (n - bkg) @ g / (g @ g))
            q = D0 - deviance(bkg + A * g, n)
            if q > best[0]:
                best = (q, (j, s, A))
    if best[1] is None:
        return 0.0, np.nan, np.nan, f.__name__
    j, s, A = best[1]

    # b) full background + Gaussian fit; position kept away from the edges, width between 0.5 and 4 bins
    sig = lambda z: 1 / (1 + np.exp(-z))
    m_lo, m_hi = c[3], c[-4]
    def full(z):
        m = m_lo + (m_hi - m_lo) * sig(z[k + 1])
        ss = w * (0.5 + 3.5 * sig(z[k + 2]))
        return deviance(f(z[:k], c, cm) + abs(z[k]) * np.exp(-(c - m) ** 2 / (2 * ss ** 2)), n)
    fr = (c[j] - m_lo) / (m_hi - m_lo)
    z0 = list(p) + [A, np.log((fr + 1e-3) / (1 - fr + 1e-3)), np.log((s / w - 0.5) / (4 - s / w) + 1e-9)]
    r = minimize_twice(full, z0)
    Z = np.sqrt(max(D0 - r.fun, 0))
    m = m_lo + (m_hi - m_lo) * sig(r.x[k + 1])
    return Z, m, 0.5 + 3.5 * sig(r.x[k + 2]), f.__name__


def one_histo(args):
    n, m_min, m_max = args
    warnings.filterwarnings("ignore")
    L = len(n)
    width = (m_max - m_min) / L
    c = m_min + (np.arange(L) + 0.5) * width          # Bump_Generation: equal-width bins
    t = time.time()
    try:
        Z, m, s, fam = scan(c, n.astype(float))
    except Exception:
        Z, m, s, fam = 0.0, np.nan, np.nan, "failed"
    return float(Z), float(m), fam, time.time() - t


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stock")
    p.add_argument("--n", type=int, default=5000, help="number of histos drawn at random from the stock")
    p.add_argument("--cores", type=int, default=os.cpu_count())
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    # Each d[key] of an .npz file decompresses the whole array again: read each array once, outside the loop.
    d = np.load(args.stock)
    counts, nbins, m_min, m_max, label = d["counts"], d["nbins"], d["m_min"], d["m_max"], d["label"]
    M = len(label)
    idx = np.sort(np.random.default_rng(args.seed).choice(M, min(args.n, M), replace=False))
    tasks = [(counts[i, :nbins[i]].copy(), float(m_min[i]), float(m_max[i])) for i in idx]
    print(f"Old scan: {len(idx)} histos from {args.stock} on {args.cores} cores")
    t0 = time.time()
    res = []
    with ProcessPoolExecutor(args.cores) as ex:
        for k, r in enumerate(ex.map(one_histo, tasks, chunksize=4)):
            res.append(r)
            if (k + 1) % 500 == 0:
                el = time.time() - t0
                print(f"  {k + 1}/{len(idx)}  ({el / 60:.1f} min, ~{el / (k + 1) * (len(idx) - k - 1) / 60:.0f} min left)", flush=True)
    Z = np.array([r[0] for r in res], np.float32)
    lab = label[idx]
    out = Path(args.stock).with_name(Path(args.stock).stem + "_old_scan.npz")
    np.savez_compressed(out, idx=idx, z=Z, mass=np.array([r[1] for r in res], np.float32),
                        background=np.array([r[2] for r in res]), seconds=np.array([r[3] for r in res], np.float32))
    ok = (Z > THRESHOLD) == (lab == 1)
    failures = sum(r[2] == "failed" for r in res)
    print(f"Done in {(time.time() - t0) / 60:.1f} min ({np.mean([r[3] for r in res]):.2f} s per histo per core, {failures} failures).")
    print(f"Accuracy with the original rule (Z > {THRESHOLD}): {ok.mean():.1%} -> {out}")
    print("For the full comparison with the other judges: python evaluate.py")


if __name__ == "__main__":
    main()
