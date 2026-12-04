"""
Step 2: add to a stock the two "classical" backgrounds, estimated from the counts alone
(without cheating with the true background):

  - poly_bkg: log-polynomial Poisson regression + edge terms (common.polynomial_background), vectorized;
  - gp_bkg  : Gaussian process (scikit-learn) on log(counts), RBF kernel with a correlation length of
              at least `--lmin` × the mass range, around a degree-3 trend.
              The minimum length prevents the GP from swallowing a one-bin bump.

These backgrounds are used (1) as inputs to the J2-J4 and J6 networks, as pulls, (2) by the classical scans S_poly and S_gp.

Run in a terminal:  python add_backgrounds.py stocks/selection.npz --cores 20
Count ~20 ms per histo per core for the GP (measured on a small set, server CPU).
"""
import os

# One computation thread per process: otherwise the 20 processes get in each other's way (measured: 30× slower).
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from common import polynomial_background

warnings.filterwarnings("ignore")


def gp_one_histo(args):
    n, lmin = args
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, ConstantKernel
    warnings.filterwarnings("ignore")
    n = np.asarray(n, float)
    L = len(n)
    x = np.linspace(0, 1, L)[:, None]
    y = np.log(n + 0.5)
    var = 1 / (n + 0.5)                       # variance of log(n) for a Poisson count
    trend = np.polyval(np.polyfit(x[:, 0], y, 3, w=1 / np.sqrt(var)), x[:, 0])
    kernel = ConstantKernel(1.0, (1e-4, 1e3)) * RBF(0.3, (lmin, 5.0))
    gp = GaussianProcessRegressor(kernel, alpha=var, n_restarts_optimizer=1, random_state=0)
    try:
        gp.fit(x, y - trend)
        return np.exp(gp.predict(x) + trend).astype(np.float32)
    except Exception:
        return np.exp(trend).astype(np.float32)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stock")
    p.add_argument("--cores", type=int, default=os.cpu_count())
    p.add_argument("--lmin", type=float, default=0.05)
    p.add_argument("--no_gp", action="store_true")
    p.add_argument("--batch", type=int, default=1024)
    args = p.parse_args()

    d = dict(np.load(args.stock, allow_pickle=False))
    M, N = d["counts"].shape
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    t = time.time()
    poly = np.zeros((M, N), np.float32)
    for a in range(0, M, args.batch):
        c = torch.from_numpy(d["counts"][a:a + args.batch]).to(device)
        m = torch.from_numpy(d["mask"][a:a + args.batch]).to(device)
        poly[a:a + args.batch] = polynomial_background(c, m).cpu().numpy()
    d["poly_bkg"] = poly
    print(f"Polynomial background: {M} histos in {time.time() - t:.1f} s")

    if not args.no_gp:
        t = time.time()
        gp = np.zeros((M, N), np.float32)
        tasks = [(d["counts"][i, :d["nbins"][i]], args.lmin) for i in range(M)]
        with ProcessPoolExecutor(args.cores) as ex:
            for i, f in enumerate(ex.map(gp_one_histo, tasks, chunksize=64)):
                gp[i, :len(f)] = f
                if (i + 1) % 10000 == 0:
                    print(f"  GP {i + 1}/{M}", flush=True)
        d["gp_bkg"] = gp
        print(f"GP background: {M} histos in {time.time() - t:.1f} s")

    np.savez_compressed(args.stock, **d)
    print(f"Stock updated: {args.stock}")


if __name__ == "__main__":
    main()
