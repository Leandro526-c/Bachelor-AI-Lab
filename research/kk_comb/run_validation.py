"""Blind validation of the comb test (no observed count is used).

1. Background-only toys from the synthetic truth backgrounds -> distribution of the
   combined statistic T = max over m0 of sum_s q_s(m0) (global) and over the targeted window.
2. Injected combs (m0 = 100 GeV) of increasing strength -> how often the test finds them.
3. Pattern test on a few toys: rank of the Bessel comb among random 4-peak patterns.

Usage: python run_validation.py [--toys 1000] [--cores 4] [--quick]
Outputs: validation.json, validation.md
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")   # one thread per worker process (avoids oversubscription)

import argparse
import json
import time
from multiprocessing import Pool

import numpy as np

import comb
import config
import spectra
import toys

_SCANS, _TRUTH = {}, {}


def _init(m0_grid):
    for name in config.SPECTRA:
        s = spectra.load(name)
        cs = comb.CombScan(s, m0_grid)
        b = toys.truth_background(name)
        if cs.model.kind == "func":
            cs.model.init_func_params(b.sum(), b)
        _SCANS[name] = cs
        _TRUTH[name] = b


def _one_toy(args):
    seed, inj = args
    rng = np.random.default_rng(seed)
    out = {}
    for name in config.SPECTRA:
        cs, b = _SCANS[name], _TRUTH[name]
        nu = b.copy()
        if inj is not None:
            nu = nu + inj[name]
        n = rng.poisson(nu)
        if cs.model.kind == "func":
            cs.model.init_func_params(n.sum(), n)
        q, _, _ = cs.q_curve(n)
        out[name] = q
    return out


def injection_yields(m0, z):
    """Yields giving each active peak a naive significance z = S / sqrt(B within +-FWHM)."""
    inj = {}
    for name in config.SPECTRA:
        s = spectra.load(name)
        b = _TRUTH[name]
        nu = np.zeros_like(b)
        for M, G in zip(comb.masses(m0), comb.widths(m0)):
            s_res = sum(w * sg for w, sg in s.resolution(M))
            fwhm = np.hypot(2.355 * s_res, G)
            if not (s.edges[0] + fwhm < M < s.edges[-1] - fwhm):
                continue
            T = comb.peak_template(s, M, G)
            win = np.abs(s.centres - M) < fwhm
            B = b[win].sum()
            S_win = T[win].sum()
            nu += z * np.sqrt(max(B, 1.0)) / max(S_win, 1e-6) * T
        inj[name] = nu
    return inj


def single_peak_yields(k, z, names, m0=100.0):
    """Only peak k (0-based) of the comb, with naive significance z, in the listed spectra."""
    inj = {}
    for name in config.SPECTRA:
        s = spectra.load(name)
        b = _TRUTH[name]
        nu = np.zeros_like(b)
        if name in names:
            M, G = comb.masses(m0)[k], comb.widths(m0)[k]
            s_res = sum(w * sg for w, sg in s.resolution(M))
            fwhm = np.hypot(2.355 * s_res, G)
            T = comb.peak_template(s, M, G)
            win = np.abs(s.centres - M) < fwhm
            nu = z * np.sqrt(max(b[win].sum(), 1.0)) / max(T[win].sum(), 1e-6) * T
        inj[name] = nu
    return inj


def stats(results, grid):
    tw = (grid >= config.M0_TARGET[0]) & (grid <= config.M0_TARGET[1])
    Q = np.array([sum(r[n] for n in config.SPECTRA) for r in results])
    per = {n: np.array([r[n].max() for r in results]) for n in config.SPECTRA}
    return Q.max(axis=1), Q[:, tw].max(axis=1), grid[Q.argmax(axis=1)], per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--toys", type=int, default=config.N_TOYS)
    ap.add_argument("--cores", type=int, default=4)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    grid = config.M0_GLOBAL
    t0 = time.time()
    _init(grid)
    report = {"settings": {"toys": args.toys, "m0_grid": [float(grid[0]), float(grid[-1]), float(grid[1] - grid[0])],
                           "target": config.M0_TARGET}}

    with Pool(args.cores, initializer=_init, initargs=(grid,)) as pool:
        seeds = [(config.SEED_TOYS + i, None) for i in range(args.toys)]
        bkg = pool.map(_one_toy, seeds, chunksize=4)
        Tg, Tt, best, per = stats(bkg, grid)
        report["background_only"] = {
            "T_global_quantiles": {q: float(np.quantile(Tg, q)) for q in (0.5, 0.9, 0.95, 0.99)},
            "T_target_quantiles": {q: float(np.quantile(Tt, q)) for q in (0.5, 0.9, 0.95, 0.99)},
            "per_spectrum_max_q_median": {n: float(np.median(v)) for n, v in per.items()},
            "best_m0_spread": [float(np.quantile(best, 0.1)), float(np.quantile(best, 0.9))],
        }
        np.savez_compressed("validation_bkg_toys.npz", T_global=Tg, T_target=Tt,
                            **{f"max_q_{n}": v for n, v in per.items()})
        print(f"background-only toys done ({time.time() - t0:.0f} s): T_global median {np.median(Tg):.2f}, 95% {np.quantile(Tg, 0.95):.2f}", flush=True)

        report["injections"] = []
        n_inj = 50 if args.quick else 100
        scenarios = [(f"comb z={z}", injection_yields(100.0, z)) for z in (0.25, 0.5, 0.75, 1.0)]
        scenarios.append(("700 GeV only, z=3 in ATLAS diphoton, dielectron, 4l", single_peak_yields(1, 3.0, ("atlas_gg", "atlas_ee", "atlas_4l"))))
        for k, (label, inj) in enumerate(scenarios):
            res = pool.map(_one_toy, [(10_000_000 + 1000 * k + i, inj) for i in range(n_inj)], chunksize=4)
            Sg, St, sbest, _ = stats(res, grid)
            pg = np.array([(Tg >= v).mean() for v in Sg])
            pt = np.array([(Tt >= v).mean() for v in St])
            row = {"scenario": label, "n_toys": n_inj,
                   "injected_yields": {n: float(v.sum()) for n, v in inj.items()},
                   "median_p_global": float(np.median(pg)), "median_p_target": float(np.median(pt)),
                   "frac_p_global_below_0.01": float((pg < 0.01).mean()),
                   "frac_p_target_below_0.01": float((pt < 0.01).mean()),
                   "m0_found_median": float(np.median(sbest)),
                   "m0_found_within_2GeV": float((np.abs(sbest - 100.0) <= 2.0).mean())}
            report["injections"].append(row)
            print(f"{label}: median p_global {row['median_p_global']:.4f}, p_target {row['median_p_target']:.4f}, "
                  f"p_global<0.01 in {row['frac_p_global_below_0.01']:.0%}, m0 within 2 GeV {row['m0_found_within_2GeV']:.0%} ({time.time() - t0:.0f} s)", flush=True)

    with open("validation.json", "w") as f:
        json.dump(report, f, indent=1)
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
