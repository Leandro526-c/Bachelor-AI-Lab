"""
Adds "turn-on" backgrounds to an existing stock: backgrounds that RISE before they fall.

Why: on the real CMS dimuon spectrum (LAB_NOTEBOOK.md, 14 December), the judges raised false alarms where the
background rises (trigger and acceptance turn-on). Bump_Generation only makes backgrounds that fall, so the
networks never saw a rising one. Bump_Generation is not modified: this script works on its output.

For a fraction `--fraction` of the histos, the smooth background b(x) (x = 0 ... 1 across the histo) becomes
    b'(x) = k · b(x) · T(x),   T(x) = eps + (1 - eps) · sigmoid((x - x0) / w)          (turn-on)
and, for 30 % of those, also times sigmoid((x1 - x) / w2)                            (turn-off at the high end)
with k chosen so that the highest bin keeps the same content as before (same range of counts as in training).
The parameters are drawn from wide, generic ranges, NOT fitted to the real spectrum (which stays the exam):
    x0  uniform in [-0.1, 0.6]        where the rise is half done (before the histo up to 60 % of it)
    w   log-uniform in [0.03, 0.3]    from a sharp step (a few bins) to a slow rise over the whole histo,
                                      but never below 2 bins, so that a rise is never as narrow as a bump
    eps log-uniform in [0.02, 0.5]    how low the background starts (2 % to 50 % of the plateau)
    x1  uniform in [0.75, 1.1], w2 log-uniform in [0.03, 0.2]
The bump (same position and shape) is kept, its number of events mu is recomputed so that the Asimov
significance on the NEW background equals the wanted Z of the stock; then a new Poisson fluctuation is drawn and
true_z is recomputed with the same scan as Bump_Generation (common.scan_z). Histos not chosen are unchanged.
poly_bkg and gp_bkg are dropped: run add_backgrounds.py on the new stock.

    python add_turnons.py stocks/challenge_train.npz stocks/turnon_train.npz --fraction 0.5 --seed 31
"""
import argparse
import time

import numpy as np
import torch

from common import DEVICE, scan_z


def sigmoid(z):
    return 0.5 * (1 + np.tanh(0.5 * z))


def asimov_z(b, s, mu):
    """Asimov significance of mu·s on top of b (sum over bins), vectorized over histos."""
    lam = b + mu[:, None] * s
    return np.sqrt(np.clip(2 * np.sum(lam * np.log(lam / b) - mu[:, None] * s, 1), 0, None))


def solve_mu(b, s, z_wanted, iterations=60):
    """mu such that asimov_z(b, s, mu) = z_wanted (bisection on a log scale; asimov_z grows with mu)."""
    lo = np.full(len(b), 1e-3)
    hi = np.full(len(b), 1e7)
    for _ in range(iterations):
        mid = np.sqrt(lo * hi)
        up = asimov_z(b, s, mid) < z_wanted
        lo, hi = np.where(up, mid, lo), np.where(up, hi, mid)
    return np.sqrt(lo * hi)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stock")
    p.add_argument("out")
    p.add_argument("--fraction", type=float, default=0.5)
    p.add_argument("--seed", type=int, required=True, help="a different seed for each stock")
    p.add_argument("--batch", type=int, default=4096)
    args = p.parse_args()

    t = time.time()
    d = dict(np.load(args.stock, allow_pickle=False))
    for k in ("poly_bkg", "gp_bkg"):
        d.pop(k, None)
    M, N = d["counts"].shape
    rng = np.random.default_rng(args.seed)
    chosen = np.sort(rng.choice(M, int(round(args.fraction * M)), replace=False))
    K = len(chosen)
    nb = d["nbins"][chosen].astype(int)
    mask = d["mask"][chosen]
    x = np.where(mask, np.arange(N)[None, :] / np.maximum(nb - 1, 1)[:, None], 0.0)

    x0 = rng.uniform(-0.1, 0.6, K)[:, None]
    w = np.exp(rng.uniform(np.log(0.03), np.log(0.3), K))
    w = np.maximum(w, 2.0 / np.maximum(nb - 1, 1))[:, None]   # never sharper than 2 bins: a bump is 1 bin wide
    eps = np.exp(rng.uniform(np.log(0.02), np.log(0.5), K))[:, None]
    T = eps + (1 - eps) * sigmoid((x - x0) / w)
    off = rng.random(K) < 0.3
    x1 = rng.uniform(0.75, 1.1, K)[:, None]
    w2 = np.maximum(np.exp(rng.uniform(np.log(0.03), np.log(0.2), K)), 2.0 / np.maximum(nb - 1, 1))[:, None]
    T = np.where(off[:, None], T * sigmoid((x1 - x) / w2), T)

    b = d["bkg"][chosen].astype(np.float64)
    b_new = b * T
    k = np.where(mask, b, 0).max(1) / np.maximum(np.where(mask, b_new, 0).max(1), 1e-12)
    b_new = np.where(mask, np.maximum(b_new * k[:, None], 1e-3), 0)

    s = np.where(mask, d["sig"][chosen].astype(np.float64), 0)
    lab = d["label"][chosen] == 1
    mu = np.zeros(K)
    if lab.any():
        bb = np.where(mask[lab], b_new[lab], 1.0)            # padding bins: b = 1, s = 0, they add nothing
        mu[lab] = solve_mu(bb, s[lab], d["wanted_z"][chosen][lab].astype(np.float64))
    counts = np.where(mask, rng.poisson(b_new + mu[:, None] * s), 0).astype(np.float32)

    tz = np.zeros((K, N), np.float32)
    for a in range(0, K, args.batch):
        c = torch.from_numpy(counts[a:a + args.batch]).to(DEVICE)
        bg = torch.from_numpy(np.where(mask[a:a + args.batch], b_new[a:a + args.batch], 1.0).astype(np.float32)).to(DEVICE)
        mk = torch.from_numpy(mask[a:a + args.batch]).to(DEVICE)
        tz[a:a + args.batch] = scan_z(c, bg, mk).cpu().numpy()

    d["counts"][chosen] = counts
    d["bkg"][chosen] = b_new.astype(np.float32)
    d["true_z"][chosen] = tz
    d["mu"][chosen] = mu.astype(np.float32)
    turnon = np.zeros(M, bool)
    turnon[chosen] = True
    d["turnon"] = turnon
    np.savez_compressed(args.out, **d)
    print(f"{args.out}: {K} of {M} histos with a turn-on background ({off.sum()} also with a turn-off), "
          f"{time.time() - t:.0f} s")


if __name__ == "__main__":
    main()
