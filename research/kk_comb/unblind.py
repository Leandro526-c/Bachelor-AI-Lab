"""UNBLINDING: run the frozen comb test on the observed spectra.

Run only after (1) validation.json is committed and (2) the professor has been told.
Steps, all fixed in advance:
  1. background-only fit of each observed spectrum (fit quality reported);
  2. q_s(m0) per spectrum, combined Q(m0) = sum_s q_s(m0);
     T_global = max over the global m0 grid, T_target = max over the targeted window;
  3. p-values from N_TOYS pseudo-experiments generated from the background-only fits to the
     observed spectra (same statistic, same fits);
  3b. leave-one-peak-out contributions of the 4 peaks at the best m0 and at m0 = 100 GeV
      (validation showed that a single resonance at 700 GeV alone can make the comb statistic
      fire, so the comb is only supported if several peaks contribute AND the pattern test agrees);
  4. pattern test: T for the Bessel comb versus T for N_PATTERNS random 4-peak patterns with the
     same span (fraction of random patterns doing at least as well as the comb);
  5. figures and unblind.md.

Usage: python unblind.py [--cores 4] [--toys 1000]
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import time
from multiprocessing import Pool

import numpy as np
from scipy.stats import norm

import comb
import config
import spectra

_SCANS, _TRUTH = {}, {}


def _init(grid, truth, ratios=None):
    for name in config.SPECTRA:
        _SCANS[name] = comb.CombScan(spectra.load(name), grid, ratios)
        _TRUTH[name] = truth[name]


def _toy(seed):
    rng = np.random.default_rng(seed)
    out = {}
    for name in config.SPECTRA:
        cs = _SCANS[name]
        n = rng.poisson(_TRUTH[name])
        if cs.model.kind == "func":
            cs.model.init_func_params(n.sum(), n)
        out[name] = cs.q_curve(n)[0]
    return out


def _pattern(args):
    ratios, obs = args
    T = 0.0
    Q = None
    for name in config.SPECTRA:
        cs = comb.CombScan(spectra.load(name), config.M0_PATTERNS, ratios)
        if cs.model.kind == "func":
            cs.model.init_func_params(obs[name].sum(), obs[name])
        q = cs.q_curve(obs[name])[0]
        Q = q if Q is None else Q + q
    return float(Q.max())


def peak_contributions(obs, m0):
    """Leave-one-peak-out: for each of the 4 comb peaks, the loss of 2*NLL (summed over spectra)
    when that peak is removed at this m0. Shows whether the evidence comes from one peak or several."""
    dq = np.zeros(4)
    for name in config.SPECTRA:
        cs = comb.CombScan(spectra.load(name), [m0])
        T, act = cs.T[0], cs.active[0]
        if T is None:
            continue
        md = cs.model
        if md.kind == "func":
            md.init_func_params(obs[name].sum(), obs[name])
        _, th0 = md.fit(obs[name])
        md.theta0 = th0
        nll1, p = md.fit(obs[name], T, np.concatenate([th0, np.full(T.shape[0], 1.0)]))
        rows = [k for k in range(4) if act[k]]
        for j, k in enumerate(rows):
            keep = [i for i in range(T.shape[0]) if i != j]
            if keep:
                nll_k, _ = md.fit(obs[name], T[keep], np.concatenate([th0, np.full(len(keep), 1.0)]))
            else:
                nll_k, _ = md.fit(obs[name])
            dq[k] += max(0.0, 2.0 * (nll_k - nll1))
    return [float(v) for v in dq]


def z_of(p):
    return float(norm.isf(p)) if 0 < p < 1 else (float("inf") if p == 0 else 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cores", type=int, default=4)
    ap.add_argument("--toys", type=int, default=config.N_TOYS)
    ap.add_argument("--patterns", type=int, default=config.N_PATTERNS)
    args = ap.parse_args()
    t0 = time.time()
    grid = config.M0_GLOBAL
    tw = (grid >= config.M0_TARGET[0]) & (grid <= config.M0_TARGET[1])

    obs, truth, rep = {}, {}, {"spectra": {}}
    curves = {}
    for name in config.SPECTRA:
        s = spectra.load(name, observed=True)
        obs[name] = s.observed
        cs = comb.CombScan(s, grid)
        if cs.model.kind == "func":
            cs.model.init_func_params(s.observed.sum(), s.observed)
        q, th0, mus = cs.q_curve(s.observed)
        b0 = cs.model.bkg(th0)
        truth[name] = b0
        curves[name] = q
        chi2 = float(np.sum((s.observed - b0) ** 2 / np.maximum(b0, 1.0)))
        i = int(q.argmax())
        rep["spectra"][name] = {
            "label": s.label, "source": s.source, "events": int(s.observed.sum()), "bins": len(s.observed),
            "bkg_only_chi2": chi2, "bkg_params": int(len(th0)),
            "max_q": float(q.max()), "m0_at_max": float(grid[i]),
            "yields_at_max": [float(v) for v in mus[i]],
            "q_at_100": float(q[np.argmin(np.abs(grid - 100.0))]),
        }
        print(f"{name}: chi2 {chi2:.1f}/{len(s.observed)}, max q {q.max():.2f} at m0 {grid[i]}", flush=True)
    Q = sum(curves[n] for n in config.SPECTRA)
    T_g, T_t = float(Q.max()), float(Q[tw].max())
    rep["combined"] = {"T_global": T_g, "m0_global": float(grid[Q.argmax()]),
                       "T_target": T_t, "m0_target": float(grid[tw][Q[tw].argmax()])}
    rep["combined"]["peak_contributions_at_m0_global"] = peak_contributions(obs, rep["combined"]["m0_global"])
    rep["combined"]["peak_contributions_at_m0_100"] = peak_contributions(obs, 100.0)
    np.savez_compressed("unblind_curves.npz", grid=grid, Q=Q, **{f"q_{n}": curves[n] for n in config.SPECTRA},
                        **{f"bkg_{n}": truth[n] for n in config.SPECTRA})

    with Pool(args.cores, initializer=_init, initargs=(grid, truth)) as pool:
        res = pool.map(_toy, [config.SEED_TOYS + 777 + i for i in range(args.toys)], chunksize=4)
    Qt = np.array([sum(r[n] for n in config.SPECTRA) for r in res])
    p_g = float((Qt.max(axis=1) >= T_g).mean())
    p_t = float((Qt[:, tw].max(axis=1) >= T_t).mean())
    rep["combined"].update({"p_global": p_g, "Z_global": z_of(p_g), "p_target": p_t, "Z_target": z_of(p_t),
                            "n_toys": args.toys})
    for name in config.SPECTRA:
        mq = np.array([r[name].max() for r in res])
        p = float((mq >= rep["spectra"][name]["max_q"]).mean())
        rep["spectra"][name].update({"p_global_alone": p, "Z_global_alone": z_of(p)})
    print(f"toys done ({time.time() - t0:.0f} s): p_global {p_g:.4f}, p_target {p_t:.4f}", flush=True)

    # pattern test on the coarser grid used for all patterns (comb included, for a fair comparison)
    pats = config.random_patterns(args.patterns)
    comb_ratios = comb.X_J1 / comb.X_J1[0]
    with Pool(args.cores) as pool:
        Tp = pool.map(_pattern, [(r, obs) for r in [comb_ratios] + list(pats)], chunksize=2)
    T_comb_coarse, Tp = Tp[0], np.array(Tp[1:])
    rep["pattern_test"] = {"T_comb": T_comb_coarse, "n_patterns": int(len(Tp)),
                           "fraction_patterns_at_least_as_good": float((Tp >= T_comb_coarse).mean()),
                           "patterns_T_quantiles": {q: float(np.quantile(Tp, q)) for q in (0.5, 0.9, 0.99)}}
    np.save("unblind_pattern_T.npy", Tp)
    with open("unblind.json", "w") as f:
        json.dump(rep, f, indent=1)
    print(json.dumps(rep["combined"], indent=1))
    print(json.dumps(rep["pattern_test"], indent=1))
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
