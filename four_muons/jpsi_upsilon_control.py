"""
Blind-safe control of the J/psi + Upsilon sample: how many TRUE J/psi + Upsilon pairs are in the 4-muon skims?

The J/psi Upsilon pair mass (the quantity searched for bc b̄c̄ tetraquarks) stays blind: this script never computes
the 4-muon mass. It only looks at the two dimuon masses of each candidate:
  pair A: opposite-charge dimuon in a WIDE J/psi window (2.6 - 3.6 GeV, J/psi peak + sidebands),
  pair B: another opposite-charge dimuon, from two other muons, in a WIDE Upsilon window (8.0 - 11.5 GeV).
A true J/psi + Upsilon pair is an event where A is a real J/psi AND B is a real Upsilon. A two-dimensional fit of
(m_A, m_B) separates the four cases (J/psi x Upsilon, J/psi x continuum, continuum x Upsilon, continuum x continuum).

Pile-up check: the two dimuons can come from two different proton-proton collisions of the same bunch crossing.
Each pair must come from one vertex (|dz1 - dz2| < 0.3 cm inside the pair); the distance along the beam between
the two pairs, dz_AB, is recorded. Signal region dz_AB < 0.3 cm (the cut of quarkonium_pairs.py); the region
0.5 - 5 cm is dominated by pile-up and is used to estimate the pile-up contamination of the signal region.

One combination per event: pair A closest to the J/psi mass; then, among the pairs B made of two other muons,
the one with the largest pT sum (a choice that does not depend on m_B, so the Upsilon shape is not sculpted).

    python jpsi_upsilon_control.py --skims skims [skims_doublemuon skims_charmonium] --out results_control [--cores 4]
"""
import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm

from quarkonium_pairs import four_vectors, iter_events, mass

M_JPSI = 3.0969
M_UPS = np.array([9.4603, 10.0233, 10.3552])          # Upsilon(1S), (2S), (3S), PDG
A_WIN, B_WIN = (2.6, 3.6), (8.0, 11.5)
DZ_PAIR, DZ_SIG, DZ_SB = 0.3, 0.3, (0.5, 5.0)


def candidates(ev):
    mu = ev["mu"]
    ok = (mu["softId"] > 0) & (mu["pt"] > 2) & (np.abs(mu["eta"]) < 2.4) & (np.abs(mu["dxy"]) < 0.3) & (np.abs(mu["dz"]) < 20)
    idx = np.where(ok)[0]
    if len(idx) < 4:
        return None
    p = four_vectors(mu["pt"][idx], mu["eta"][idx], mu["phi"][idx], np.full(len(idx), 0.10566))
    q, dz = mu["charge"][idx], mu["dz"][idx]
    pairs = []
    for i in range(len(idx)):
        for j in range(i + 1, len(idx)):
            if q[i] != q[j] and abs(dz[i] - dz[j]) < DZ_PAIR:
                pp = p[i] + p[j]
                pairs.append((i, j, float(mass(pp)), float(np.hypot(pp[1], pp[2])), float(0.5 * (dz[i] + dz[j])), pp))
    A = [a for a in pairs if A_WIN[0] < a[2] < A_WIN[1]]
    if not A:
        return None
    best = None
    for a in sorted(A, key=lambda a: abs(a[2] - M_JPSI)):
        B = [b for b in pairs if B_WIN[0] < b[2] < B_WIN[1] and len({a[0], a[1], b[0], b[1]}) == 4]
        if B:
            b = max(B, key=lambda b: b[3])
            yA = 0.5 * np.log((a[5][0] + a[5][3]) / (a[5][0] - a[5][3]))
            yB = 0.5 * np.log((b[5][0] + b[5][3]) / (b[5][0] - b[5][3]))
            best = (a[2], b[2], a[3], b[3], float(yA), float(yB), abs(a[4] - b[4]))
            break
    return best


def one_file(path):
    rows = []
    for ev, _ in iter_events(Path(path).parent, None, only=Path(path).name):
        if ev is None:
            continue
        c = candidates(ev)
        if c:
            rows.append((ev["run"], ev["lumi"], ev["event"]) + c)
    return rows


# ---------- two-dimensional fit of (m_A, m_B) ----------
# Each axis: peak(s) on top of a smooth continuum exp(c1*x + c2*x^2), x = position mapped to [-1, 1].
# The 2-D density is a sum of products (peak or continuum on A) x (Upsilon(nS) or continuum on B), 8 yields.

GRID = np.linspace(-1, 1, 401)
_trapz = getattr(np, "trapezoid", None) or np.trapz        # numpy < 2 has only trapz


def _cont(m, win, c1, c2):
    lo, hi = win
    x = (m - lo) / (hi - lo) * 2 - 1
    norm_ = _trapz(np.exp(c1 * GRID + c2 * GRID ** 2), GRID) * (hi - lo) / 2
    return np.exp(c1 * x + c2 * x ** 2) / norm_


def _two_gauss(m, mu, s):
    return (1 - F2) * norm.pdf(m, mu, s) + F2 * norm.pdf(m, mu, K2 * s)


NAMES = ["N_jpsi_ups1", "N_jpsi_ups2", "N_jpsi_ups3", "N_jpsi_cont", "N_cont_ups1", "N_cont_ups2", "N_cont_ups3",
         "N_cont_cont", "jpsi_mean", "jpsi_sigma", "ups_shift", "ups1_sigma", "cA1", "cA2", "cB1", "cB2"]
F2, K2 = 0.3, 2.0          # fraction and width ratio of the wider Gaussian (fixed: NanoAOD dimuon masses have tails)


def components(par, mA, mB):
    sa = _two_gauss(mA, par[8], par[9])
    ba = _cont(mA, A_WIN, par[12], par[13])
    ub = [_two_gauss(mB, M + par[10], par[11] * M / M_UPS[0]) for M in M_UPS]
    bb = _cont(mB, B_WIN, par[14], par[15])
    return [sa * ub[0], sa * ub[1], sa * ub[2], sa * bb, ba * ub[0], ba * ub[1], ba * ub[2], ba * bb]


def nll(par, mA, mB):
    comp = components(par, mA, mB)
    dens = sum(n * c for n, c in zip(par[:8], comp))
    return par[:8].sum() - np.sum(np.log(np.maximum(dens, 1e-300)))


def fit(mA, mB, fix_zero=None, fixed=None):
    """Extended unbinned ML fit. Parameters are rescaled to order 1 for the minimiser."""
    n = len(mA)
    scale = np.r_[[n] * 8, [1, 0.01, 0.01, 0.01], [1] * 4]
    x0 = np.r_[[0.03, 0.01, 0.005, 0.2, 0.03, 0.01, 0.005, 0.7], [M_JPSI, 3.0, 0.0, 8.0], [0, 0, 0, 0]]
    bounds = [(0, 2)] * 8 + [(3.0, 3.2), (1.0, 8.0), (-10, 10), (3.0, 25.0)] + [(-10, 10)] * 4
    if fix_zero is not None:
        bounds[fix_zero] = (0, 0)
        x0[fix_zero] = 0
    for i, v in (fixed or {}).items():          # parameters fixed to a value (in physical units)
        bounds[i] = (v / scale[i], v / scale[i])
        x0[i] = v / scale[i]
    f = lambda u: nll(u * scale, mA, mB)
    best = None
    for k in range(3):
        start = x0.copy()
        if k == 1:
            start[:8] = [0.06, 0.02, 0.01, 0.15, 0.06, 0.02, 0.01, 0.6]
        if k == 2:
            start[[12, 13, 14, 15]] = [-0.3, -0.3, 0.3, -0.5]
        if fix_zero is not None:
            start[fix_zero] = 0
        for i, v in (fixed or {}).items():
            start[i] = v / scale[i]
        r = minimize(f, start, method="L-BFGS-B", bounds=bounds, options=dict(maxiter=20000, maxfun=50000))
        r = minimize(f, r.x, method="Powell", bounds=bounds, options=dict(maxiter=50000, xtol=1e-6, ftol=1e-9))
        if best is None or r.fun < best.fun:
            best = r
    x = best.x * scale
    return x, best.fun, best.success, (f, best.x, scale, bounds)


def hesse_errors(f, u, scale, bounds):
    k = len(u)
    eps = np.full(k, 1e-3)
    h = np.zeros((k, k))
    free = [i for i in range(k) if bounds[i][0] != bounds[i][1]]
    for i in free:
        for j in free:
            if j < i:
                continue
            def g(di, dj):
                v = u.copy(); v[i] += di; v[j] += dj
                return f(v)
            h[i, j] = h[j, i] = (g(eps[i], eps[j]) - g(eps[i], -eps[j]) - g(-eps[i], eps[j]) + g(-eps[i], -eps[j])) / (4 * eps[i] * eps[j])
    err = np.full(k, np.nan)
    hf = h[np.ix_(free, free)]
    try:
        err[free] = np.sqrt(np.clip(np.diag(np.linalg.inv(hf)), 0, None))
    except np.linalg.LinAlgError:
        pass
    return err * scale


def fit_with_errors(mA, mB, fixed=None):
    x, fmin, ok, (f, u, scale, bounds) = fit(mA, mB, fixed=fixed)
    err = hesse_errors(f, u, scale, bounds)
    x0, f0, _, _ = fit(mA, mB, fix_zero=0, fixed=fixed)
    z1 = float(np.sqrt(max(0.0, 2 * (f0 - fmin))))
    return x, err, z1, ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skims", required=True, nargs="+",
                    help="one or more skim folders (e.g. MuOnia, DoubleMuon, Charmonium); an event present in several "
                         "streams is kept once, from the first folder that has it")
    ap.add_argument("--out", default="results_control")
    ap.add_argument("--cores", type=int, default=4)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    files = [str(f) for d in args.skims for f in sorted(Path(d).glob("*.npz"))]
    with Pool(args.cores) as pool:
        per_file = pool.map(one_file, files)
    seen, rows, dup = set(), [], 0
    for rs in per_file:                       # files are ordered folder by folder: the first folder wins
        for r in rs:
            key = (int(r[0]), int(r[1]), int(r[2]))
            if key in seen:
                dup += 1
                continue
            seen.add(key)
            rows.append(r)
    print(f"{len(files)} files, {len(rows)} candidate events kept, {dup} duplicates across streams removed", flush=True)
    a = np.array(rows, float).reshape(-1, 10)
    header = "run,lumi,event,m_A_GeV,m_B_GeV,pt_A_GeV,pt_B_GeV,y_A,y_B,dz_AB_cm"
    np.savetxt(out / "control_pairs.csv", a, delimiter=",", header=header, comments="",
               fmt=["%d", "%d", "%d", "%.5f", "%.5f", "%.3f", "%.3f", "%.4f", "%.4f", "%.4f"])
    rep = {"skims": args.skims, "files": len(files), "candidates_total": int(len(a)), "duplicates_removed": dup}
    sb = (a[:, 9] > DZ_SB[0]) & (a[:, 9] < DZ_SB[1])
    sr = a[:, 9] < DZ_SIG
    runs = [("pileup_sideband_dz", sb, None), ("signal_dz_free", sr, None), ("signal_dz_ups_shape_from_sideband", sr, "sb")]
    for tag, sel, fx in runs:
        mA, mB = a[sel, 3], a[sel, 4]
        fixed = None
        if fx == "sb":
            p_sb = rep["pileup_sideband_dz"]["params"]
            fixed = {10: p_sb["ups_shift"][0], 11: p_sb["ups1_sigma"][0]}
        x, err, z1, ok = fit_with_errors(mA, mB, fixed)
        rep[tag] = {"events": int(sel.sum()), "converged": bool(ok), "fixed": {NAMES[k]: v for k, v in (fixed or {}).items()},
                    "params": {k: [float(v), float(e)] for k, v, e in zip(NAMES, x, err)},
                    "Z_jpsi_ups1_vs_none": z1}
        print(tag, json.dumps({k: [round(v[0], 4), round(v[1], 4)] for k, v in rep[tag]["params"].items()}), flush=True)
        print("   Z(J/psi x Upsilon(1S)) =", round(z1, 2), " converged:", ok, flush=True)
        np.savez_compressed(out / f"fit_{tag}.npz", x=x, err=err)

    # pile-up: distance along the beam between two independent collisions ~ |difference of two Gaussians|.
    # Fit its width on all candidates with 0.5 < dz_AB < 20 cm (truncated half-Gaussian), then extrapolate the
    # sideband J/psi x Upsilon(1S) yield into the signal region dz_AB < 0.3 cm.
    d = a[(a[:, 9] > 0.5) & (a[:, 9] < 20), 9]
    def nll_s(s):
        z = norm.cdf(20, 0, s) - norm.cdf(0.5, 0, s)
        return -np.sum(norm.logpdf(d, 0, s) - np.log(z))
    from scipy.optimize import minimize_scalar
    s_dz = float(minimize_scalar(nll_s, bounds=(1, 20), method="bounded").x)
    frac = (2 * norm.cdf(DZ_SIG, 0, s_dz) - 1) / (2 * (norm.cdf(DZ_SB[1], 0, s_dz) - norm.cdf(DZ_SB[0], 0, s_dz)))
    n_sb = rep["pileup_sideband_dz"]["params"]["N_jpsi_ups1"]
    n_sr = rep["signal_dz_ups_shape_from_sideband"]["params"]["N_jpsi_ups1"]
    rep["pileup_estimate"] = {"sigma_dz_cm": s_dz, "ratio_signal_region_to_sideband": float(frac),
                              "pileup_jpsi_ups1_in_signal_region": [float(n_sb[0] * frac), float(n_sb[1] * frac)],
                              "same_vertex_jpsi_ups1": [float(n_sr[0] - n_sb[0] * frac), float(np.hypot(n_sr[1], n_sb[1] * frac))]}
    print(json.dumps(rep["pileup_estimate"], indent=1))
    (out / "control_summary.json").write_text(json.dumps(rep, indent=1))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    BLUE, GREY, INK2 = "#257de0", "#9c9c9c", "#666666"
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.6), dpi=150)
    bins = np.linspace(*B_WIN, 71)
    for ax, (tag, sel, title) in zip(axs[:2], (("signal_dz_ups_shape_from_sideband", sr, "same vertex: dz_AB < 0.3 cm"),
                                                ("pileup_sideband_dz", sb, "two different collisions: 0.5 < dz_AB < 5 cm"))):
        P = rep[tag]["params"]
        mA, mB = a[sel, 3], a[sel, 4]
        inJ = np.abs(mA - P["jpsi_mean"][0]) < 2.5 * P["jpsi_sigma"][0]
        sbJ = (np.abs(mA - P["jpsi_mean"][0]) > 4 * P["jpsi_sigma"][0]) & (np.abs(mA - P["jpsi_mean"][0]) < 6.5 * P["jpsi_sigma"][0])
        ax.hist(mB[inJ], bins=bins, histtype="step", color=BLUE, lw=2, label="pair A in the J/ψ peak")
        ax.hist(mB[sbJ], bins=bins, histtype="step", color=GREY, lw=1.5, label="pair A in J/ψ sidebands (same width)")
        for M, lab in zip(M_UPS, ("Υ(1S)", "Υ(2S)", "Υ(3S)")):
            ax.axvline(M, color=GREY, ls=":", lw=1)
        n = P["N_jpsi_ups1"]
        ax.set_title(f"{title}\nJ/ψ + Υ(1S) pairs from the 2-D fit: {n[0]:.0f} ± {n[1]:.0f}", fontsize=10)
        ax.set(xlabel="m(μμ) of pair B (GeV); dotted: Υ(1S), Υ(2S), Υ(3S)", ylabel="events / 50 MeV")
        ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax = axs[2]
    edges = np.r_[0:1:0.05, 1:20.01:0.5]
    h, e = np.histogram(a[:, 9], bins=edges)
    ax.stairs(h / np.diff(e), e, color=BLUE, lw=2)
    s_dz = rep["pileup_estimate"]["sigma_dz_cm"]
    d = a[(a[:, 9] > 0.5) & (a[:, 9] < 20), 9]
    zz = np.linspace(0, 20, 400)
    k = len(d) / (norm.cdf(20, 0, s_dz) - norm.cdf(0.5, 0, s_dz)) / 2
    ax.plot(zz, 2 * k * norm.pdf(zz, 0, s_dz), color=GREY, lw=1.5, ls="--", label=f"pile-up shape, σ = {s_dz:.1f} cm")
    ax.axvspan(0, DZ_SIG, color="#eef4fc", lw=0, zorder=0)
    ax.axvspan(*DZ_SB, color="#f0f0f0", lw=0, zorder=0)
    ax.set_yscale("log")
    ax.set(xlabel="dz_AB: distance along the beam between the two dimuons (cm)", ylabel="candidates per cm",
           title="Where the two dimuons come from\n(blue band: same vertex; grey band: pile-up sideband)")
    ax.legend(frameon=False, fontsize=8)
    for ax in axs:
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(colors=INK2)
    fig.tight_layout()
    fig.savefig(out / "control_masses.png", facecolor="white")


if __name__ == "__main__":
    main()
