"""
Blind-safe selection study for the J/psi + Upsilon search: which muon cuts remove fake pairs without losing true ones?

The J/psi Upsilon pair mass stays blind: this script never computes a 4-muon mass and never stores the azimuthal
angles that would allow it. It only uses the two dimuon masses (m_A near the J/psi, m_B near the Upsilon) and the
properties of the individual muons.

Why a separate efficiency measurement: the J/psi + Upsilon(1S) signal itself is small (about 230 same-vertex pairs in
the three 2016 streams). Choosing cuts by maximising its fitted significance would partly select statistical
fluctuations. Instead, each cut is judged with large samples:
  * efficiency on real J/psi muons      : 1-D fit of m(mumu) for the best J/psi-window pair of every 4-muon event,
  * efficiency on real Upsilon(1S) muons: 1-D fit of m(mumu) for the best Upsilon-window pair of every 4-muon event,
  * background kept                     : number of J/psi + Upsilon candidates in the narrow 2-D window
                                          (J/psi peak x Upsilon(1S) peak, same vertex), dominated by fake pairs.
For per-muon cuts the signal efficiency factorises: eps_sig = eps_J/psi(cut on the two A muons) x eps_Ups(cut on
the two B muons). Figure of merit for a later resonance search: F = eps_sig / sqrt(background kept fraction).
The 2-D fit of the J/psi + Upsilon(1S) yield (jpsi_upsilon_control.py) is then run once on the chosen selection as
a consistency check, not as the optimisation target.

    python jpsi_upsilon_selection.py extract --skims skims skims_doublemuon skims_charmonium --out results_selection
    python jpsi_upsilon_selection.py study --out results_selection
    python jpsi_upsilon_selection.py check --out results_selection [--selections NAME ...] [--b_window 8.7 11.2]
    python jpsi_upsilon_selection.py plot --out results_selection
"""
import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm

from jpsi_upsilon_control import (A_WIN, B_WIN, DZ_PAIR, DZ_SB, DZ_SIG, F2, K2, M_JPSI, M_UPS, NAMES,
                                  fit_with_errors)
from quarkonium_pairs import four_vectors, mass

TRIGGERS = ['HLT_Dimuon0_Jpsi_Muon', 'HLT_Dimuon0_Phi_Barrel', 'HLT_Dimuon0_Upsilon_Muon',
            'HLT_Dimuon0er16_Jpsi_NoOS_NoVertexing', 'HLT_Dimuon13_PsiPrime', 'HLT_Dimuon13_Upsilon',
            'HLT_Dimuon16_Jpsi', 'HLT_Dimuon20_Jpsi', 'HLT_Dimuon6_Jpsi_NoVertexing', 'HLT_Dimuon8_PsiPrime_Barrel',
            'HLT_Dimuon8_Upsilon_Barrel', 'HLT_DoubleMu4_3_Jpsi_Displaced', 'HLT_DoubleMu4_JpsiTrk_Displaced',
            'HLT_Mu17_TkMu8_DZ', 'HLT_Mu17_TrkIsoVVL_TkMu8_TrkIsoVVL', 'HLT_Mu17_TrkIsoVVL_TkMu8_TrkIsoVVL_DZ',
            'HLT_Mu25_TkMu0_dEta18_Onia', 'HLT_Mu27_TkMu8', 'HLT_Mu30_TkMu11', 'HLT_Mu40_TkMu11',
            'HLT_Mu7p5_L2Mu2_Jpsi', 'HLT_Mu7p5_L2Mu2_Upsilon', 'HLT_Mu7p5_Track2_Jpsi', 'HLT_Mu7p5_Track2_Upsilon',
            'HLT_Mu7p5_Track3p5_Jpsi', 'HLT_Mu7p5_Track3p5_Upsilon', 'HLT_Mu7p5_Track7_Jpsi',
            'HLT_Mu7p5_Track7_Upsilon', 'HLT_QuadMuon0_Dimuon0_Jpsi', 'HLT_QuadMuon0_Dimuon0_Upsilon']
TRIGGER_GROUPS = {   # bit groups used in the study
    "quad_muon": ['HLT_QuadMuon0_Dimuon0_Jpsi', 'HLT_QuadMuon0_Dimuon0_Upsilon'],
    "dimuon_plus_muon": ['HLT_Dimuon0_Jpsi_Muon', 'HLT_Dimuon0_Upsilon_Muon'],
    "jpsi_dimuon": ['HLT_Dimuon0er16_Jpsi_NoOS_NoVertexing', 'HLT_Dimuon16_Jpsi', 'HLT_Dimuon20_Jpsi',
                    'HLT_Dimuon6_Jpsi_NoVertexing', 'HLT_DoubleMu4_3_Jpsi_Displaced', 'HLT_DoubleMu4_JpsiTrk_Displaced',
                    'HLT_Mu7p5_L2Mu2_Jpsi', 'HLT_Mu7p5_Track2_Jpsi', 'HLT_Mu7p5_Track3p5_Jpsi', 'HLT_Mu7p5_Track7_Jpsi'],
    "upsilon_dimuon": ['HLT_Dimuon13_Upsilon', 'HLT_Dimuon8_Upsilon_Barrel', 'HLT_Mu7p5_L2Mu2_Upsilon',
                       'HLT_Mu7p5_Track2_Upsilon', 'HLT_Mu7p5_Track3p5_Upsilon', 'HLT_Mu7p5_Track7_Upsilon'],
    "high_pt_double_muon": ['HLT_Mu17_TkMu8_DZ', 'HLT_Mu17_TrkIsoVVL_TkMu8_TrkIsoVVL',
                            'HLT_Mu17_TrkIsoVVL_TkMu8_TrkIsoVVL_DZ', 'HLT_Mu27_TkMu8', 'HLT_Mu30_TkMu11',
                            'HLT_Mu40_TkMu11'],
}
MU_FEAT = ["pt", "eta", "looseId", "mediumId", "isGlobal", "isTracker", "dxy", "dz", "pfRelIso04_all"]
C_COLS = ["run", "lumi", "event", "stream", "npv", "trig", "m_A", "m_B", "pt_A", "pt_B", "y_A", "y_B", "dz_AB",
          "dzpair_A", "dzpair_B"] + [f"mu{k}_{f}" for k in range(4) for f in MU_FEAT]
P_COLS = ["run", "lumi", "event", "stream", "trig", "m", "pt", "dzpair"] + [f"mu{k}_{f}" for k in range(2) for f in MU_FEAT]


# ---------------------------------------------------------------- extraction (no 4-muon mass anywhere)
def events(path):
    d = np.load(path)
    meta = json.loads(str(d["info"]))
    if meta["events_kept"] == 0:
        return
    n = d["nMuon"].astype(int)
    off = np.concatenate([[0], np.cumsum(n)])
    mu = {k[5:]: d[k] for k in d.files if k.startswith("Muon_")}
    good = (mu["softId"] > 0) & (mu["pt"] > 2) & (np.abs(mu["eta"]) < 2.4) & (np.abs(mu["dxy"]) < 0.3) & (np.abs(mu["dz"]) < 20)
    ngood = np.add.reduceat(good.astype(int), off[:-1])
    trig = np.zeros(len(n), np.int64)
    for b, t in enumerate(TRIGGERS):
        if t in d.files:
            trig |= d[t].astype(np.int64) << b
    run, lumi, event, npv = d["run"], d["luminosityBlock"], d["event"], d["PV_npvs"]
    for i in np.where(ngood >= 4)[0]:
        s = slice(off[i], off[i + 1])
        g = good[s]
        yield (int(run[i]), int(lumi[i]), int(event[i]), int(npv[i]), int(trig[i])), {k: v[s][g] for k, v in mu.items()}


def rapidity(p):
    return float(0.5 * np.log((p[0] + p[3]) / (p[0] - p[3])))


def one_file(args):
    path, stream = args
    C, J, Y = [], [], []
    for (run, lumi, event, npv, trig), mu in events(path):
        nm = len(mu["pt"])
        p = four_vectors(mu["pt"], mu["eta"], mu["phi"], np.full(nm, 0.10566))
        q, dz = mu["charge"], mu["dz"]
        feat = np.stack([mu[f].astype(float) for f in MU_FEAT], 1)
        pairs = []
        for i in range(nm):
            for j in range(i + 1, nm):
                if q[i] != q[j] and abs(dz[i] - dz[j]) < DZ_PAIR:
                    pp = p[i] + p[j]
                    pairs.append((i, j, float(mass(pp)), float(np.hypot(pp[1], pp[2])), float(0.5 * (dz[i] + dz[j])),
                                  pp, abs(float(dz[i] - dz[j]))))
        A = [a for a in pairs if A_WIN[0] < a[2] < A_WIN[1]]
        B = [b for b in pairs if B_WIN[0] < b[2] < B_WIN[1]]
        head = [run, lumi, event, stream]
        if A:      # inclusive J/psi-window pair (for the J/psi muon efficiencies)
            a = min(A, key=lambda a: abs(a[2] - M_JPSI))
            J.append(head + [trig, a[2], a[3], a[6]] + list(feat[a[0]]) + list(feat[a[1]]))
        if B:      # inclusive Upsilon-window pair (for the Upsilon muon efficiencies)
            b = max(B, key=lambda b: b[3])
            Y.append(head + [trig, b[2], b[3], b[6]] + list(feat[b[0]]) + list(feat[b[1]]))
        if A and B:   # J/psi + Upsilon candidate, same choice as jpsi_upsilon_control.candidates
            for a in sorted(A, key=lambda a: abs(a[2] - M_JPSI)):
                BB = [b for b in B if len({a[0], a[1], b[0], b[1]}) == 4]
                if BB:
                    b = max(BB, key=lambda b: b[3])
                    C.append(head + [npv, trig, a[2], b[2], a[3], b[3], rapidity(a[5]), rapidity(b[5]),
                                     abs(a[4] - b[4]), a[6], b[6]]
                             + list(feat[a[0]]) + list(feat[a[1]]) + list(feat[b[0]]) + list(feat[b[1]]))
                    break
    return C, J, Y


def dedup(blocks, ncol):
    seen, rows, dup = set(), [], 0
    for rs in blocks:              # files are ordered stream by stream: the first stream wins
        for r in rs:
            key = (r[0], r[1], r[2])
            if key in seen:
                dup += 1
                continue
            seen.add(key)
            rows.append(r)
    return np.array(rows, float).reshape(-1, ncol), dup


def extract(args):
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    jobs = [(str(f), k) for k, d in enumerate(args.skims) for f in sorted(Path(d).glob("*.npz"))]
    with Pool(args.cores) as pool:
        res = pool.map(one_file, jobs, chunksize=1)
    C, dC = dedup([r[0] for r in res], len(C_COLS))
    J, dJ = dedup([r[1] for r in res], len(P_COLS))
    Y, dY = dedup([r[2] for r in res], len(P_COLS))
    np.savez_compressed(out / "features.npz", C=C, J=J, Y=Y, C_cols=C_COLS, P_cols=P_COLS, streams=args.skims,
                        triggers=TRIGGERS)
    print(f"{len(jobs)} files; candidates {len(C)} (dups {dC}); J/psi-window pairs {len(J)} (dups {dJ}); "
          f"Upsilon-window pairs {len(Y)} (dups {dY})", flush=True)


# ---------------------------------------------------------------- 1-D binned fits (large samples)
# Fit ranges of the 1-D fits: the continuum of the inclusive pairs has steps where the mass windows of the
# quarkonium triggers start or end (near 2.9 GeV for the J/psi triggers, 8.5 and 11.4 GeV for the Upsilon
# triggers). An exp-quadratic cannot follow a step, so the 1-D fits stay inside the trigger windows.
JW, YW = (2.90, 3.35), (8.70, 11.20)


def _gcdf2(x, mu, s, f2=F2, k2=K2):
    return (1 - f2) * norm.cdf(x, mu, s) + f2 * norm.cdf(x, mu, k2 * s)


def _cont_bins(edges, win, c1, c2):
    lo, hi = win
    xf = np.linspace(-1, 1, 2001)
    w = np.exp(c1 * xf + c2 * xf ** 2)
    cdf = np.concatenate([[0], np.cumsum(0.5 * (w[1:] + w[:-1]) * np.diff(xf))])
    cdf /= cdf[-1]
    return np.diff(np.interp((edges - lo) / (hi - lo) * 2 - 1, xf, cdf))


def _crystal_ball(x, mu, s, a, n):
    t = (x - mu) / s
    out = np.exp(-0.5 * t * t)
    lo = t < -a
    out[lo] = (n / a) ** n * np.exp(-a * a / 2) * (n / a - a - t[lo]) ** (-n)
    return out


def fit_jpsi_1d(m, nb=90, sub=8):
    """J/psi peak = Crystal Ball (Gaussian core + power-law radiative tail on the low side) + a wider Gaussian, on an
    exp-quadratic continuum; binned Poisson likelihood on JW. The plain two-Gaussian shape was rejected: on the
    0.85 M inclusive J/psi it gave chi2 = 1980 / 82 bins and pass + fail yields differing from the total by 2.6 %;
    this shape gives chi2 ~ 580 / 80 and closes to better than 1 %. Returns (yield, error), parameters."""
    edges = np.linspace(*JW, nb + 1)
    h, _ = np.histogram(m, edges)
    n = max(h.sum(), 1)
    w = edges[1] - edges[0]
    xs = edges[:-1, None] + (np.arange(sub) + 0.5)[None, :] * w / sub
    def model(u):
        ns, nbk, mu, s1, s2, f, a, nn, c1, c2 = u
        sig = (1 - f) * _crystal_ball(xs, mu, s1 * 0.01, a, nn) / s1 + f * np.exp(-0.5 * ((xs - mu) / (s2 * 0.01)) ** 2) / s2
        sig = sig.mean(1)
        sig /= sig.sum()
        return n * (ns * sig + nbk * _cont_bins(edges, JW, c1, c2))
    def nll(u):
        e = np.maximum(model(u), 1e-12)
        return np.sum(e - h * np.log(e))
    bounds = [(0, 2), (0, 2), (3.0, 3.2), (0.8, 6), (1.5, 12), (0, 0.9), (0.3, 5), (1.01, 30), (-10, 10), (-10, 10)]
    best = None
    for start in ([0.8, 0.2, 3.093, 2.0, 4.0, 0.3, 1.5, 3, -0.3, 0], [0.9, 0.1, 3.093, 2.3, 5.0, 0.2, 1.0, 5, -0.5, -0.3]):
        r = minimize(nll, start, method="L-BFGS-B", bounds=bounds, options=dict(maxiter=5000))
        if best is None or r.fun < best.fun:
            best = r
    return _yield_err(nll, best.x, 0, n), best.x


def fit_ups_1d(m, nb=100):
    """Upsilon(1S,2S,3S) peaks (two Gaussians, widths scaled with mass, common shift) on an exp-quadratic continuum,
    binned Poisson likelihood on YW."""
    edges = np.linspace(*YW, nb + 1)
    h, _ = np.histogram(m, edges)
    n = max(h.sum(), 1)
    def model(u):
        n1, n2, n3, nbk, sh, s, c1, c2 = u
        e = nbk * _cont_bins(edges, YW, c1, c2)
        for nk, M in zip((n1, n2, n3), M_UPS):
            e = e + nk * np.diff(_gcdf2(edges, M + sh * 0.01, s * 0.01 * M / M_UPS[0]))
        return n * e
    def nll(u):
        e = np.maximum(model(u), 1e-12)
        return np.sum(e - h * np.log(e))
    bounds = [(0, 2)] * 4 + [(-10, 10), (3, 25), (-10, 10), (-10, 10)]
    best = None
    for start in ([0.06, 0.02, 0.01, 0.9, -1, 7, 0, 0], [0.1, 0.04, 0.03, 0.8, -1, 7, -0.3, -0.3]):
        r = minimize(nll, start, method="L-BFGS-B", bounds=bounds)
        if best is None or r.fun < best.fun:
            best = r
    return _yield_err(nll, best.x, 0, n), best.x


def _yield_err(nll, u, k, n):
    """Yield of component k and its error from the curvature of the profile-free NLL along that parameter."""
    eps = max(1e-4, 0.01 * u[k])
    f0 = nll(u)
    up, dn = u.copy(), u.copy()
    up[k] += eps
    dn[k] = max(dn[k] - eps, 0)
    curv = (nll(up) - 2 * f0 + nll(dn)) / eps ** 2 if dn[k] > 0 else (nll(up) - f0) / eps ** 2 * 2
    err = 1 / np.sqrt(curv) if curv > 0 else np.nan
    return float(u[k] * n), float(err * n)


# ---------------------------------------------------------------- the study
def mu_cut(X, cols, k, cut):
    """Boolean array: muon k of each row passes the cut dictionary."""
    g = lambda f: X[:, cols.index(f"mu{k}_{f}")]
    ok = np.ones(len(X), bool)
    if cut.get("medium"):
        ok &= g("mediumId") > 0
    if cut.get("global"):
        ok &= g("isGlobal") > 0
    if "dxy" in cut:
        ok &= np.abs(g("dxy")) < cut["dxy"]
    if "iso" in cut:
        ok &= g("pfRelIso04_all") < cut["iso"]
    if "pt" in cut:
        ok &= g("pt") > cut["pt"]
    return ok


def pair_cut(X, cols, ks, cut):
    ok = np.ones(len(X), bool)
    for k in ks:
        ok &= mu_cut(X, cols, k, cut)
    return ok


def prompt_dxy_efficiency(J, Y, pc, jm, ym, ys, cuts=(0.1, 0.05, 0.03, 0.02, 0.015, 0.01)):
    """Efficiency of |dxy| < cut for PROMPT J/psi muons.
    The inclusive J/psi sample contains non-prompt J/psi from b-hadron decays, which a dxy cut is meant to remove
    (a tetraquark decaying to J/psi + Upsilon gives a prompt J/psi). Measuring the dxy efficiency on all J/psi would
    therefore count the removal of non-prompt J/psi as a loss. Upsilon mesons are not produced in b-hadron decays,
    so Upsilon(1S) muons give the dxy resolution of prompt muons; it depends mainly on pT and |eta|. The per-muon
    efficiency is measured on Upsilon(1S) muons (peak minus a flat-continuum estimate from the low sideband) in bins of
    pT x |eta|, then averaged over the pT, |eta| of the muon pairs in the J/psi peak (sideband-subtracted)."""
    pt_edges = np.array([2, 3, 4, 5, 7, 10, 1e9])
    eta_edges = np.array([0, 0.9, 1.6, 2.4])
    my = Y[:, pc.index("m")]
    pk = np.abs(my - ym) < 2 * ys
    sb = (my > 8.75) & (my < 9.15)
    r_sb = 4 * ys / 0.40
    def per_muon(sel):
        pt = np.r_[Y[sel, pc.index("mu0_pt")], Y[sel, pc.index("mu1_pt")]]
        eta = np.abs(np.r_[Y[sel, pc.index("mu0_eta")], Y[sel, pc.index("mu1_eta")]])
        dxy = np.abs(np.r_[Y[sel, pc.index("mu0_dxy")], Y[sel, pc.index("mu1_dxy")]])
        return pt, eta, dxy
    P, S_ = per_muon(pk), per_muon(sb)
    def h2(v, w=None):
        return np.histogram2d(v[0], v[1], [pt_edges, eta_edges], weights=w)[0]
    tot = h2(P) - r_sb * h2(S_)
    mj = J[:, pc.index("m")]
    jpk, jsb = np.abs(mj - jm) < 0.05, (mj > 3.25) & (mj < 3.35)
    out = {}
    for c in cuts:
        eff = (h2(P, (P[2] < c).astype(float)) - r_sb * h2(S_, (S_[2] < c).astype(float))) / np.maximum(tot, 1)
        eff = np.clip(eff, 0, 1)
        def pair_eff(sel):
            e = 1.0
            for k in (0, 1):
                i = np.clip(np.searchsorted(pt_edges, J[sel, pc.index(f"mu{k}_pt")], "right") - 1, 0, len(pt_edges) - 2)
                j = np.clip(np.searchsorted(eta_edges, np.abs(J[sel, pc.index(f"mu{k}_eta")]), "right") - 1, 0, len(eta_edges) - 2)
                e = e * eff[i, j]
            return e
        val = (pair_eff(jpk).sum() - 0.5 * pair_eff(jsb).sum()) / (jpk.sum() - 0.5 * jsb.sum())
        out[c] = {"eps_prompt_jpsi_pair": float(val), "eps_ups_muon_map": eff.round(4).tolist()}
    return out, pt_edges.tolist(), eta_edges.tolist()


def study(args):
    out = Path(args.out)
    z = np.load(out / "features.npz")
    C, J, Y = z["C"], z["J"], z["Y"]
    cc, pc = list(z["C_cols"]), list(z["P_cols"])
    col = lambda X, cols, name: X[:, cols.index(name)]
    rep = {"n_candidates": int(len(C)), "n_jpsi_pairs": int(len(J)), "n_ups_pairs": int(len(Y))}

    # reference fits (no extra cut): peak positions and widths define the narrow windows
    (nJ0, eJ0), pJ = fit_jpsi_1d(col(J, pc, "m"))
    (nY0, eY0), pY = fit_ups_1d(col(Y, pc, "m"))
    jm = pJ[2]
    ym, ys = M_UPS[0] + pY[4] * 0.01, pY[5] * 0.01
    jwin, ywin = (jm - 0.09, jm + 0.09), (ym - 2 * ys, ym + 2 * ys)
    rep["reference"] = {"jpsi_yield": [nJ0, eJ0], "jpsi_mean": jm, "ups1_yield": [nY0, eY0], "ups1_mean": ym,
                        "ups1_sigma": ys, "narrow_window_jpsi": jwin, "narrow_window_ups1": ywin}
    mA, mB, dzAB = col(C, cc, "m_A"), col(C, cc, "m_B"), col(C, cc, "dz_AB")
    inwin = (mA > jwin[0]) & (mA < jwin[1]) & (mB > ywin[0]) & (mB < ywin[1])
    win = inwin & (dzAB < DZ_SIG)
    nB0 = int(win.sum())
    rep["reference"]["background_window_events"] = nB0
    print("reference:", json.dumps(rep["reference"]), flush=True)

    prompt, pt_edges, eta_edges = prompt_dxy_efficiency(J, Y, pc, jm, ym, ys)
    rep["prompt_dxy"] = {"pt_edges": pt_edges, "abs_eta_edges": eta_edges, "per_cut": prompt}
    print("prompt J/psi dxy efficiency:", {c: round(v["eps_prompt_jpsi_pair"], 4) for c, v in prompt.items()}, flush=True)

    def evaluate(cut, dzab=DZ_SIG):
        nod = {k: v for k, v in cut.items() if k not in ("dzpair", "dxy")}
        okJ = pair_cut(J, pc, (0, 1), nod)
        okJi = pair_cut(J, pc, (0, 1), {k: v for k, v in cut.items() if k != "dzpair"})
        okY = pair_cut(Y, pc, (0, 1), {k: v for k, v in cut.items() if k != "dzpair"})
        if "dzpair" in cut:
            for ok, X in ((okJ, J), (okJi, J), (okY, Y)):
                ok &= col(X, pc, "dzpair") < cut["dzpair"]
        (nJ, _), _ = fit_jpsi_1d(col(J[okJ], pc, "m"))
        (nJi, _), _ = fit_jpsi_1d(col(J[okJi], pc, "m")) if "dxy" in cut else ((nJ, 0), None)
        (nY, _), _ = fit_ups_1d(col(Y[okY], pc, "m"))
        okC = np.ones(len(C), bool)
        for k in range(4):
            okC &= mu_cut(C, cc, k, cut)
        if "dzpair" in cut:
            okC &= (col(C, cc, "dzpair_A") < cut["dzpair"]) & (col(C, cc, "dzpair_B") < cut["dzpair"])
        nB = int((okC & inwin & (dzAB < dzab)).sum())
        epsJ = nJ / nJ0 * (prompt[cut["dxy"]]["eps_prompt_jpsi_pair"] if "dxy" in cut else 1.0)
        epsY = nY / nY0
        b = nB / nB0
        return {"cut": cut, "dz_AB_max": dzab, "eps_jpsi_prompt": epsJ, "eps_jpsi_inclusive": nJi / nJ0,
                "eps_ups1": epsY, "eps_signal": epsJ * epsY, "background_kept": b, "background_events": nB,
                "figure_of_merit": epsJ * epsY / np.sqrt(b) if b > 0 else 0.0}

    def show(tag, r):
        print(tag, json.dumps(r["cut"]), " eps J/psi(prompt) %.3f (incl. %.3f)  eps Ups %.3f  eps sig %.3f  bkg kept %.3f (%d)  F %.3f"
              % (r["eps_jpsi_prompt"], r["eps_jpsi_inclusive"], r["eps_ups1"], r["eps_signal"], r["background_kept"],
                 r["background_events"], r["figure_of_merit"]), flush=True)

    # 1) one cut at a time
    singles = [{}, {"medium": 1}, {"global": 1}, {"dxy": 0.1}, {"dxy": 0.05}, {"dxy": 0.03}, {"dxy": 0.02},
               {"dxy": 0.015}, {"dxy": 0.01}, {"iso": 1.0}, {"iso": 0.5}, {"pt": 2.5}, {"pt": 3.0}, {"pt": 3.5},
               {"dzpair": 0.1}, {"dzpair": 0.05}]
    rep["single_cuts"] = []
    for cut in singles:
        r = evaluate(cut)
        rep["single_cuts"].append(r)
        show("single", r)

    # 2) grid of combinations: muon identification x |dxy|. Left out: isolation (removes 40 % of real J/psi muons,
    #    whose partner muon is inside the cone, so its efficiency for a compact J/psi + Upsilon state is model
    #    dependent), pT > 2.5 or 3 GeV (no effect: the skimmed muons already pass), within-pair dz (loses real J/psi).
    rep["grid"] = []
    for ident in ({}, {"global": 1}, {"medium": 1}, {"global": 1, "medium": 1}):
        for dxy in (None, 0.05, 0.03, 0.02, 0.015, 0.01):
            cut = dict(ident)
            if dxy:
                cut["dxy"] = dxy
            rep["grid"].append(evaluate(cut))
    rep["grid"].sort(key=lambda r: -r["figure_of_merit"])
    for r in rep["grid"]:
        show("grid", r)

    # 3) distance between the two dimuons along the beam (pile-up and same-vertex fakes)
    rep["dz_AB_scan"] = []
    for dzab in (0.3, 0.2, 0.1, 0.05):
        r = evaluate({}, dzab)
        okJ = col(J, pc, "dzpair") < np.sqrt(2) * dzab     # proxy for the same-vertex efficiency (see notebook)
        (nJ, _), _ = fit_jpsi_1d(col(J[okJ], pc, "m"))
        r["eps_same_vertex_proxy"] = nJ / nJ0
        rep["dz_AB_scan"].append(r)
        print("dz_AB <", dzab, "background kept %.3f, same-vertex efficiency (proxy) %.3f"
              % (r["background_kept"], r["eps_same_vertex_proxy"]), flush=True)

    # 4) trigger groups: share of the narrow-window candidates per group
    trig = col(C, cc, "trig").astype(np.int64)
    rep["trigger_groups"] = {}
    for gname, names in TRIGGER_GROUPS.items():
        mask = 0
        for t in names:
            mask |= 1 << TRIGGERS.index(t)
        has = (trig & mask) != 0
        rep["trigger_groups"][gname] = {"fraction_of_window_events": float((has & win).sum() / max(win.sum(), 1)),
                                        "fraction_of_all_candidates": float(has.mean())}
    print("trigger groups:", json.dumps(rep["trigger_groups"]), flush=True)
    (out / "selection_study.json").write_text(json.dumps(rep, indent=1, default=float))
    plot_sources(C, J, Y, cc, pc, jm, ym, ys, out / "fake_pair_sources.png")


def plot_sources(C, J, Y, cc, pc, jm, ym, ys, path):
    """Muon properties of real Upsilon(1S) muons, real J/psi muons and the muons of FAKE Upsilon candidates
    (pair B outside the Upsilon peaks while pair A is a J/psi). Real = peak minus scaled sideband."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = lambda X, cols, name: X[:, cols.index(name)]
    my, mj = col(Y, pc, "m"), col(J, pc, "m")
    ypk, ysb, r_y = np.abs(my - ym) < 2 * ys, (my > 8.75) & (my < 9.15), 4 * ys / 0.40
    jpk, jsb, r_j = np.abs(mj - jm) < 0.05, (mj > 3.25) & (mj < 3.35), 0.5
    mA, mB = col(C, cc, "m_A"), col(C, cc, "m_B")
    fake = (np.abs(mA - jm) < 0.09) & (((mB > 8.7) & (mB < 9.15)) | ((mB > 10.6) & (mB < 11.2))) & (col(C, cc, "dz_AB") < DZ_SIG)
    def mus(X, cols, sel, ks, f):
        return np.concatenate([col(X, cols, f"mu{k}_{f}")[sel] for k in ks])
    feats = [("pt", "muon pT (GeV)", np.linspace(2, 16, 29), False), ("dxy", "|dxy| (cm), log scale", np.logspace(-4, np.log10(0.3), 31), True),
             ("pfRelIso04_all", "relative isolation (0.4); last bin = overflow", np.linspace(0, 3, 31), False)]
    BLUE, ORANGE, GREY, INK2 = "#257de0", "#e07b25", "#7a7a7a", "#666666"
    fig, axs = plt.subplots(1, 4, figsize=(17, 4.2), dpi=150)
    for ax, (f, lab, bins, logx) in zip(axs[:3], feats):
        tr = (lambda v: np.abs(v)) if f == "dxy" else (lambda v: np.minimum(v, bins[-1] - 1e-6))
        def real(X, pk, sb, r):
            hp = np.histogram(tr(mus(X, pc, pk, (0, 1), f)), bins)[0].astype(float)
            hs = np.histogram(tr(mus(X, pc, sb, (0, 1), f)), bins)[0].astype(float)
            h = np.clip(hp - r * hs, 0, None)
            return h / h.sum()
        hf = np.histogram(tr(mus(C, cc, fake, (2, 3), f)), bins)[0].astype(float)
        for h, c, name, lw in ((real(Y, ypk, ysb, r_y), BLUE, "real Υ(1S) muons", 2), (real(J, jpk, jsb, r_j), GREY, "real J/ψ muons", 1.5),
                               (hf / hf.sum(), ORANGE, "muons of fake Υ candidates", 2)):
            ax.stairs(h, bins, color=c, lw=lw, label=name)
        if logx:
            ax.set_xscale("log")
            ax.axvline(CHOSEN.get("dxy", 0.02), color=INK2, ls="--", lw=1)
            ax.text(CHOSEN.get("dxy", 0.02) * 1.1, ax.get_ylim()[1] * 0.92, "chosen cut", fontsize=8, color=INK2)
        ax.set(xlabel=lab, ylabel="fraction of muons")
    axs[0].set_xlabel("muon pT (GeV); last bin = overflow")
    # identification flags: fraction of muons that pass, per population (real = peak minus sideband)
    ax = axs[3]
    def frac_pass(X, cols, pk, sb, r, ks, f):
        if sb is None:
            return float(np.mean(mus(X, cols, pk, ks, f) > 0))
        a = (mus(X, cols, pk, ks, f) > 0).sum() - r * (mus(X, cols, sb, ks, f) > 0).sum()
        return float(a / (2 * pk.sum() - 2 * r * sb.sum()))
    xs = np.arange(2)
    for i, (name, c, args_) in enumerate((("real Υ(1S) muons", BLUE, (Y, pc, ypk, ysb, r_y, (0, 1))),
                                          ("real J/ψ muons", GREY, (J, pc, jpk, jsb, r_j, (0, 1))),
                                          ("muons of fake Υ candidates", ORANGE, (C, cc, fake, None, 0, (2, 3))))):
        vals = [frac_pass(*args_, f) for f in ("isGlobal", "mediumId")]
        ax.bar(xs + (i - 1) * 0.27, vals, 0.25, color=c, label=name)
        for x_, v in zip(xs + (i - 1) * 0.27, vals):
            ax.text(x_, v + 0.01, f"{v:.0%}", ha="center", fontsize=7, color=INK2)
    ax.set_xticks(xs, ["global muon", "medium ID"])
    ax.set(ylabel="fraction of muons that pass", ylim=(0, 1.1))
    for ax in axs:
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(colors=INK2)
    axs[0].legend(frameon=False, fontsize=8)
    axs[0].set_title("Where the fake Υ candidates come from: their muons compared with real ones", loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")


CHOSEN = {"global": 1, "dxy": 0.02}      # selection retained on 15 Dec 2026 (see LAB_NOTEBOOK.md)
SELECTIONS = {   # candidate-level selections compared with the full 2-D fit (all four muons must pass)
    "baseline": {},
    "global": {"global": 1},
    "dxy_0.015": {"dxy": 0.015},
    "global_dxy_0.02": {"global": 1, "dxy": 0.02},
    "global_dxy_0.015": {"global": 1, "dxy": 0.015},
    "global_dxy_0.01": {"global": 1, "dxy": 0.01},
}


def check(args):
    """Runs the 2-D (m_A, m_B) fit of jpsi_upsilon_control.py on each selection: J/psi + Upsilon(1S) yield in the
    pile-up sideband and in the same-vertex region (Upsilon shape fixed from the sideband), pile-up subtraction.
    Still blind: only the two dimuon masses enter."""
    from scipy.optimize import minimize_scalar
    import jpsi_upsilon_control as JC
    if args.b_window:          # e.g. 8.7 11.2: stay inside the mass windows of the Upsilon triggers
        JC.B_WIN = tuple(args.b_window)
    out = Path(args.out)
    z = np.load(out / "features.npz")
    C, cc = z["C"], list(z["C_cols"])
    col = lambda name: C[:, cc.index(name)]
    mA, mB, dzAB = col("m_A"), col("m_B"), col("dz_AB")
    names = args.selections or list(SELECTIONS)
    rep = {}
    for name in names:
        cut = SELECTIONS[name]
        ok = np.ones(len(C), bool)
        for k in range(4):
            ok &= mu_cut(C, cc, k, cut)
        ok &= (mB > JC.B_WIN[0]) & (mB < JC.B_WIN[1])
        sb = ok & (dzAB > DZ_SB[0]) & (dzAB < DZ_SB[1])
        sr = ok & (dzAB < DZ_SIG)
        x_sb, e_sb, z_sb, ok_sb = fit_with_errors(mA[sb], mB[sb])
        fixed = {10: x_sb[10], 11: x_sb[11]}
        x_sr, e_sr, z_sr, ok_sr = fit_with_errors(mA[sr], mB[sr], fixed)
        d = dzAB[ok & (dzAB > 0.5) & (dzAB < 20)]
        def nll_s(s_):
            zz = norm.cdf(20, 0, s_) - norm.cdf(0.5, 0, s_)
            return -np.sum(norm.logpdf(d, 0, s_) - np.log(zz))
        s_dz = float(minimize_scalar(nll_s, bounds=(1, 20), method="bounded").x)
        frac = (2 * norm.cdf(DZ_SIG, 0, s_dz) - 1) / (2 * (norm.cdf(DZ_SB[1], 0, s_dz) - norm.cdf(DZ_SB[0], 0, s_dz)))
        pu = [x_sb[0] * frac, e_sb[0] * frac]
        same = [x_sr[0] - pu[0], float(np.hypot(e_sr[0], pu[1]))]
        rep[name] = {"cut": cut, "events_signal_region": int(sr.sum()), "events_pileup_sideband": int(sb.sum()),
                     "converged": [bool(ok_sb), bool(ok_sr)],
                     "sideband": {k: [float(v), float(e)] for k, v, e in zip(NAMES, x_sb, e_sb)}, "Z_sideband": z_sb,
                     "signal_region": {k: [float(v), float(e)] for k, v, e in zip(NAMES, x_sr, e_sr)}, "Z_signal_region": z_sr,
                     "sigma_dz_cm": s_dz, "pileup_in_signal_region": pu, "same_vertex_jpsi_ups1": same}
        print(f"{name:18s} events {sr.sum():6d}  J/psi x Ups(1S): signal region {x_sr[0]:6.1f} +- {e_sr[0]:5.1f} (Z {z_sr:4.1f}), "
              f"pile-up sideband {x_sb[0]:6.1f} +- {e_sb[0]:5.1f} (Z {z_sb:4.1f}), same vertex {same[0]:6.1f} +- {same[1]:5.1f}; "
              f"J/psi x continuum {x_sr[3]:7.1f}, continuum x continuum {x_sr[7]:7.1f}", flush=True)
    tag = (names[0] if len(names) == 1 else "all") + (f"_bwin_{args.b_window[0]}_{args.b_window[1]}" if args.b_window else "")
    (out / f"selection_check_{tag}.json").write_text(json.dumps(rep, indent=1, default=float))


def plot_before_after(args):
    """m_B (pair B mass) for candidates whose pair A is in the J/psi peak, same vertex, before and after the chosen
    selection; grey dashed: pair A in the J/psi sidebands (scaled), i.e. the fake-J/psi part. Blind-safe."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = Path(args.out)
    z = np.load(out / "features.npz")
    C, cc = z["C"], list(z["C_cols"])
    rep = json.loads((out / "selection_study.json").read_text())["reference"]
    jm = rep["jpsi_mean"]
    mA, mB, dz = C[:, cc.index("m_A")], C[:, cc.index("m_B")], C[:, cc.index("dz_AB")]
    ok = np.ones(len(C), bool)
    for k in range(4):
        ok &= mu_cut(C, cc, k, CHOSEN)
    pk = (np.abs(mA - jm) < 0.09) & (dz < DZ_SIG)
    sbj = ((np.abs(mA - jm) > 0.20) & (np.abs(mA - jm) < 0.29)) & (dz < DZ_SIG)
    chk = {n: json.loads((out / f"selection_check_{n}.json").read_text())[n] for n in ("baseline", "global_dxy_0.02")}
    bins = np.linspace(*B_WIN, 71)
    BLUE, GREY, INK2 = "#257de0", "#9c9c9c", "#666666"
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.4), dpi=150)
    for ax, sel, title, key in ((axs[0], np.ones(len(C), bool), "before: soft muons, |dxy| < 0.3 cm", "baseline"),
                                (axs[1], ok, "after: global muons, |dxy| < 0.02 cm", "global_dxy_0.02")):
        ax.hist(mB[pk & sel], bins=bins, histtype="step", color=BLUE, lw=2, label="pair A in the J/ψ peak")
        ax.hist(mB[sbj & sel], bins=bins, histtype="step", color=GREY, lw=1.5, ls="--",
                label="pair A in J/ψ sidebands (same total width)")
        for M in M_UPS:
            ax.axvline(M, color=GREY, ls=":", lw=1)
        n = chk[key]["signal_region"]["N_jpsi_ups1"]
        ax.set_title(f"{title}\n{int((pk & sel).sum())} candidates; J/ψ + Υ(1S) from the 2-D fit: {n[0]:.0f} ± {n[1]:.0f} "
                     f"(Z = {chk[key]['Z_signal_region']:.1f})", fontsize=10)
        ax.set(xlabel="m(μμ) of pair B (GeV); dotted: Υ(1S), Υ(2S), Υ(3S)", ylabel="events / 50 MeV")
        ax.legend(frameon=False, fontsize=8, loc="upper right")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(colors=INK2)
    fig.tight_layout()
    fig.savefig(out / "selection_before_after.png", facecolor="white")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["extract", "study", "check", "plot"])
    ap.add_argument("--selections", nargs="*", help="check mode: names from SELECTIONS (default: all)")
    ap.add_argument("--b_window", nargs=2, type=float, help="check mode: m_B fit window in GeV (default 8.0 11.5)")
    ap.add_argument("--skims", nargs="+", default=["skims", "skims_doublemuon", "skims_charmonium"])
    ap.add_argument("--out", default="results_selection")
    ap.add_argument("--cores", type=int, default=4)
    args = ap.parse_args()
    {"extract": extract, "study": study, "check": check, "plot": plot_before_after}[args.mode](args)


if __name__ == "__main__":
    main()
