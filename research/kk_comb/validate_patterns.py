"""Blind check of the pattern test ("is the Bessel arrangement special?") on three toys:
background only, a weak full comb, and a signal at 700 GeV only. For each toy: T of the comb
and T of random 4-peak patterns with the same span, on the coarse m0 grid.

Expected: background only -> the comb is ordinary (rank anywhere); full comb -> the comb beats
almost all patterns; 700-only -> many patterns that also put a peak at 700 GeV do as well.

Usage: python validate_patterns.py [--patterns 100] [--cores 4]
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
from multiprocessing import Pool

import numpy as np

import comb
import config
import run_validation as rv
import spectra


def _T(args):
    ratios, counts = args
    Q = None
    for name in config.SPECTRA:
        cs = comb.CombScan(spectra.load(name), config.M0_PATTERNS, ratios)
        if cs.model.kind == "func":
            cs.model.init_func_params(counts[name].sum(), counts[name])
        q = cs.q_curve(counts[name])[0]
        Q = q if Q is None else Q + q
    return float(Q.max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patterns", type=int, default=100)
    ap.add_argument("--cores", type=int, default=4)
    ap.add_argument("--only", default=None, help="run only the scenario with this label")
    args = ap.parse_args()
    rv._init(config.M0_GLOBAL)
    scen = {
        "background only": None,
        "comb z=0.75": rv.injection_yields(100.0, 0.75),
        "comb z=1.5": rv.injection_yields(100.0, 1.5),
        "700 GeV only z=3 (ATLAS diphoton, dielectron, 4l)": rv.single_peak_yields(1, 3.0, ("atlas_gg", "atlas_ee", "atlas_4l")),
    }
    pats = config.random_patterns(args.patterns, seed=config.SEED_PATTERNS + 1)  # not the patterns used at unblinding
    ratios = [comb.X_J1 / comb.X_J1[0]] + list(pats)
    out = {}
    with Pool(args.cores) as pool:
        for k, (label, inj) in enumerate(scen.items()):
            if args.only and label != args.only:
                continue
            rng = np.random.default_rng(424242 + k)     # one fixed seed per scenario
            counts = {n: rng.poisson(rv._TRUTH[n] + (0 if inj is None else inj[n])) for n in config.SPECTRA}
            T = pool.map(_T, [(r, counts) for r in ratios], chunksize=2)
            frac = float(np.mean(np.array(T[1:]) >= T[0]))
            out[label] = {"T_comb": T[0], "fraction_patterns_at_least_as_good": frac,
                          "patterns_T_median": float(np.median(T[1:]))}
            print(f"{label}: T_comb {T[0]:.2f}, patterns median {np.median(T[1:]):.2f}, fraction >= comb {frac:.2f}", flush=True)
    old = json.load(open("validation_patterns.json")) if os.path.exists("validation_patterns.json") else {}
    old.update(out)
    with open("validation_patterns.json", "w") as f:
        json.dump(old, f, indent=1)


if __name__ == "__main__":
    main()
