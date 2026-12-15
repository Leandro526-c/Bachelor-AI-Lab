"""
Frozen search for a resonance decaying to J/psi + Upsilon(1S) just above threshold (bc b̄c̄ tetraquarks), in the
variable Q = m(4mu) - m(mumu)_A - m(mumu)_B, with the data-driven background of jpsi_upsilon_background.py.

Why: the method has to be fixed and written down (LAB_NOTEBOOK.md) before the blind window is looked at, so that the
result cannot be tuned on the data. This script contains everything needed for that:

  signal   : expected Q shape of a state at Q0 with width Gamma. Predicted states (Atangana Likene, ..., Golling,
             PRD 114, 034025 (2026), arXiv:2608.14154): 1S multiplet 0++ 12810 MeV and 2++ 12855 MeV can decay to
             J/psi Upsilon(1S) (C = +), i.e. Q0 = 0.253 and 0.298 GeV. No width is predicted ("expected to be broad"),
             so three hypotheses are scanned: resolution-limited (Gamma = 0), 50 MeV and 150 MeV (the observed
             fully-charmed X(6600/6900/7100) states have widths of about 70-170 MeV). Shape: S-wave Breit-Wigner
             sqrt(Q) / ((Q - Q0)^2 + Gamma^2 / 4), times the relative acceptance eps(Q), convolved with the Q
             resolution (two Gaussians, 30 % at twice the core width, as for the dimuon peaks). eps(Q) and the
             resolution come from a toy simulation of X -> J/psi Upsilon -> 4 mu with the kinematics of real
             J/psi + continuum events and a muon momentum resolution tuned on the J/psi and Upsilon peak widths.
  background: smooth threshold function Q^a exp(b Q) fitted to the component prediction in 0-4 GeV, with two
             constrained nuisance parameters: theta1 scales the background below about 1.5 GeV relative to the rest
             (+-40 %, the total uncertainty of the low-Q prediction), theta2 tilts it towards threshold (size from
             the uncertainty of the smooth fit). The overall normalisation is free.
  test     : binned Poisson likelihood on 0-4 GeV in 10 MeV bins; q0 = 2 [NLL(mu = 0) - NLL(mu_hat)] (mu_hat >= 0),
             nuisances profiled. Scan Q0 = 0.02-2.50 GeV (5, 10, 25 MeV steps for the three widths). Local
             significance sqrt(q0); global p-values from background-only pseudo-experiments, for the whole scan and
             for the target window Q0 = 0.15-0.45 GeV (predicted 1S states +- about 150 MeV). Upper limits: 95 %
             credible limit on the number of signal events with a flat prior, from the profile likelihood.

Modes:
  python jpsi_upsilon_search.py expected                 # signal model, background model, pseudo-experiments
  python jpsi_upsilon_search.py unblind --i-have-leandros-go   # ONLY after the frozen method is in the notebook
                                                         # and Leandro has explicitly said to unblind
BLINDING: the expected mode never computes the real Q of a same-vertex event with A in the J/psi peak and B in an
Upsilon peak; the unblind mode refuses to run without the explicit flag.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import norm

import jpsi_upsilon_control as JC
from jpsi_upsilon_mixing import _q, in_any, windows

MMU, MJ, MY1 = 0.1056584, 3.0969, 9.4603
Q_MAX, BIN = 4.0, 0.010
QB = np.arange(0, Q_MAX + 1e-9, BIN)                     # 401 edges, 400 bins
QC = 0.5 * (QB[1:] + QB[:-1])
WIDTHS = {"res": 0.0, "w50": 0.050, "w150": 0.150}
STEPS = {"res": 0.005, "w50": 0.010, "w150": 0.025}
Q0_RANGE = (0.02, 2.50)
TARGET = (0.15, 0.45)
PREDICTED = {"0++ (1S, 12810 MeV)": 12.810 - MJ - MY1, "2++ (1S, 12855 MeV)": 12.855 - MJ - MY1}
Q_REF = 0.28                                            # reference point for sensitivity studies (between the two)
F2, K2 = 0.3, 2.0
S1 = 0.40                                               # relative uncertainty of the background below ~1.5 GeV
SEED = 2026


# ---------------------------------------------------------------- signal model (toy simulation)
class Toy:
    def __init__(self, X, cols, w, seed=1):
        self.rng = np.random.default_rng(seed)
        c = lambda n: X[:, cols.index(n)]
        sel = ((c("pass_chosen") > 0) & (c("dz_AB") < JC.DZ_SIG) & in_any(c("m_A"), [w["jpsi_peak"]])
               & in_any(c("m_B"), w["ups_sidebands"]))           # real J/psi + continuum: allowed, kinematics only
        E, pz = c("EA")[sel] + c("EB")[sel], c("pzA")[sel] + c("pzB")[sel]
        self.pt = np.hypot(c("pxA")[sel] + c("pxB")[sel], c("pyA")[sel] + c("pyB")[sel])
        self.y = 0.5 * np.log((E + pz) / (E - pz))
        self.n_kin = int(sel.sum())

    def iso(self, n):
        ct = self.rng.uniform(-1, 1, n)
        ph = self.rng.uniform(0, 2 * np.pi, n)
        st = np.sqrt(1 - ct ** 2)
        return np.stack([st * np.cos(ph), st * np.sin(ph), ct], 1)

    @staticmethod
    def boost(p4, b):
        b2 = (b ** 2).sum(1)
        g = 1 / np.sqrt(1 - b2)
        bp = (b * p4[:, 1:]).sum(1)
        g2 = np.where(b2 > 0, (g - 1) / np.maximum(b2, 1e-300), 0)
        return np.column_stack([g * (p4[:, 0] + bp), p4[:, 1:] + (g2 * bp + g * p4[:, 0])[:, None] * b])

    def two_body(self, M, m1, m2):
        p = np.sqrt(np.maximum((M ** 2 - (m1 + m2) ** 2) * (M ** 2 - (m1 - m2) ** 2), 0)) / (2 * M)
        d = self.iso(len(M))
        return (np.column_stack([np.sqrt(m1 ** 2 + p ** 2), p[:, None] * d]),
                np.column_stack([np.sqrt(m2 ** 2 + p ** 2), -p[:, None] * d]))

    def smear(self, p, c0):
        pt = np.hypot(p[:, 1], p[:, 2])
        ae = np.abs(np.arcsinh(p[:, 3] / pt))
        g = np.where(ae < 0.9, 1.0, np.where(ae < 1.6, 1.6, 2.2))      # resolution grows towards the endcaps
        f = 1 + c0 * g * self.rng.standard_normal(len(p))
        q = p.copy()
        q[:, 1:] *= f[:, None]
        q[:, 0] = np.sqrt(MMU ** 2 + (q[:, 1:] ** 2).sum(1))
        return q, pt * f, ae

    def generate(self, q_true, c0):
        n = len(q_true)
        i = self.rng.integers(0, len(self.pt), n)
        M = MJ + MY1 + q_true
        ph = self.rng.uniform(0, 2 * np.pi, n)
        mt = np.sqrt(M ** 2 + self.pt[i] ** 2)
        PX = np.column_stack([mt * np.cosh(self.y[i]), self.pt[i] * np.cos(ph), self.pt[i] * np.sin(ph), mt * np.sinh(self.y[i])])
        bX = PX[:, 1:] / PX[:, :1]
        pJ, pY = self.two_body(M, np.full(n, MJ), np.full(n, MY1))
        mus = []
        for P_, m_ in ((self.boost(pJ, bX), MJ), (self.boost(pY, bX), MY1)):
            a, b = self.two_body(np.full(n, m_), np.full(n, MMU), np.full(n, MMU))
            bv = P_[:, 1:] / P_[:, :1]
            mus += [self.boost(a, bv), self.boost(b, bv)]
        sm = [self.smear(m, c0) for m in mus]
        acc = np.all([(s[1] > 3.0) & (s[2] < 2.4) for s in sm], 0)       # skim: every muon pT > 3 GeV, |eta| < 2.4
        A, B = sm[0][0] + sm[1][0], sm[2][0] + sm[3][0]
        mass = lambda p: np.sqrt(np.maximum(p[:, 0] ** 2 - (p[:, 1:] ** 2).sum(1), 0))
        mA, mB = mass(A), mass(B)
        return mA, mB, mass(A + B) - mA - mB, acc


def core_sigma(x, mu):
    nll = lambda s: -np.sum(np.log((1 - F2) * norm.pdf(x, mu, s) + F2 * norm.pdf(x, mu, K2 * s) + 1e-300))
    return float(minimize_scalar(nll, bounds=(1e-4, 0.5), method="bounded").x)


def signal_model(toy, sig_J, sig_Y, n=40000):
    """Tune the muon resolution scale c0 on the J/psi and Upsilon(1S) core widths, then tabulate the Q resolution and
    the relative acceptance versus Q."""
    tune = []
    for c0 in (0.008, 0.010, 0.012, 0.014, 0.016):
        mA, mB, _, acc = toy.generate(np.full(n, Q_REF), c0)
        tune.append((c0, core_sigma(mA[acc], MJ), core_sigma(mB[acc], MY1)))
    tune = np.array(tune)
    ratio = 0.5 * (tune[:, 1] / sig_J + tune[:, 2] / sig_Y)          # mean of the two width ratios toy / data
    c0 = float(np.interp(1.0, ratio, tune[:, 0]))
    grid = np.array([0.005, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5])
    res, acc_ = [], []
    for q0 in grid:
        _, _, Q, acc = toy.generate(np.full(n, q0), c0)
        res.append(core_sigma(Q[acc], q0))
        acc_.append(acc.mean())
    acc_ = np.array(acc_)
    return {"c0": c0, "tuning": tune.tolist(), "sigma_J_data": sig_J, "sigma_Y_data": sig_Y, "q_grid": grid.tolist(),
            "sigma_core": res, "acceptance": acc_.tolist(), "rel_acceptance": (acc_ / np.interp(Q_REF, grid, acc_)).tolist(),
            "kinematics_events": toy.n_kin}


def template(sm, q0, gamma, res_scale=1.0):
    """Expected fraction of signal events per 10 MeV bin of Q (normalised to 1 inside 0-4 GeV)."""
    g = np.array(sm["q_grid"])
    sig = lambda q: res_scale * np.exp(np.interp(np.log(np.maximum(q, g[0])), np.log(g), np.log(sm["sigma_core"])))
    eps = lambda q: np.interp(q, g, sm["rel_acceptance"])
    if gamma <= 0:
        qt, wt = np.array([q0]), np.array([1.0])
    else:
        lo, hi = max(1e-4, q0 - 12 * gamma), q0 + 12 * gamma
        qt = np.linspace(lo, hi, 2401)
        wt = eps(qt) * np.sqrt(qt) / ((qt - q0) ** 2 + gamma ** 2 / 4)
        wt /= wt.sum()
    s = sig(qt)[:, None]
    cdf = lambda k: (1 - F2) * norm.cdf(QB[None, :], qt[:, None], k * s) + F2 * norm.cdf(QB[None, :], qt[:, None], K2 * k * s)
    f = (wt[:, None] * np.diff(cdf(1.0), axis=1)).sum(0)
    return f / f.sum()


def hypotheses(sm, res_scale=1.0):
    H = []
    for wname, gamma in WIDTHS.items():
        for q0 in np.arange(Q0_RANGE[0], Q0_RANGE[1] + 1e-9, STEPS[wname]):
            H.append((wname, round(float(q0), 4), gamma))
    F = np.array([template(sm, q0, g, res_scale) for _, q0, g in H])
    return H, F


# ---------------------------------------------------------------- background model
FUNCS = {"pow_exp": lambda x, p: np.exp(p[0]) * np.power(np.maximum(x, 1e-12), p[1]) * np.exp(p[2] * x),
         "sqrt_exp2": lambda x, p: np.exp(p[0]) * np.sqrt(np.maximum(x, 0)) * np.exp(p[1] * x + p[2] * x ** 2)}


def background_model(bg_json, func="pow_exp", s1=S1):
    d = json.loads(Path(bg_json).read_text())
    v = d["signal_ups1"]["variants"]["nominal"]
    E = np.array(d["edges"])
    k = int(np.searchsorted(E, Q_MAX + 1e-9)) - 1
    h, e, E = np.array(v["pred_hist"])[:k], np.array(v["pred_err_hist"])[:k], E[:k + 1]
    fun = FUNCS[func]
    xs = np.linspace(0, Q_MAX, 4001)

    def binint(p, edges):
        y = fun(xs, p)
        c = np.concatenate([[0], np.cumsum(0.5 * (y[1:] + y[:-1]) * np.diff(xs))])
        return np.diff(np.interp(edges, xs, c))
    chi = lambda p: np.sum(((binint(p, E) - h) / e) ** 2)
    r = minimize(chi, [0.5, 0.3, 0.6] if func == "pow_exp" else [0.9, 0.36, 0.03], method="Nelder-Mead", options=dict(maxiter=20000, xatol=1e-9, fatol=1e-11))
    r = minimize(chi, r.x, method="BFGS")
    # covariance from the numerical Hessian of chi2 (= -2 ln L)
    eps_ = 1e-3
    Hs = np.zeros((3, 3))
    for a in range(3):
        for b in range(3):
            da, db = np.eye(3)[a] * eps_, np.eye(3)[b] * eps_
            Hs[a, b] = (chi(r.x + da + db) - chi(r.x + da - db) - chi(r.x - da + db) + chi(r.x - da - db)) / (4 * eps_ ** 2)
    cov = 2 * np.linalg.inv(Hs)
    # threshold tilt: relative uncertainty of R = B(Q < 0.5) / B(0.5 < Q < 1.5), linear error propagation
    Rf = lambda p: binint(p, [0, 0.5])[0] / binint(p, [0.5, 1.5])[0]
    gR = np.array([(Rf(r.x + np.eye(3)[a] * eps_) - Rf(r.x - np.eye(3)[a] * eps_)) / (2 * eps_) for a in range(3)])
    rel_R = float(np.sqrt(gR @ cov @ gR) / Rf(r.x))
    b0 = binint(r.x, QB)
    h_lo = np.clip((2.0 - QC) / 1.0, 0, 1)                           # theta1: 1 below 1 GeV, linear to 0 at 2 GeV
    t_th = np.clip(1 - QC / 1.5, 0, 1)                               # theta2: tilt towards threshold, 0 above 1.5 GeV
    # mean tilt factor in 0-0.5 GeV minus that in 0.5-1.5 GeV is ~0.5, so s2 = rel_R / 0.5
    s2 = rel_R / (t_th[QC < 0.5].mean() - t_th[(QC > 0.5) & (QC < 1.5)].mean())
    return {"params": r.x.tolist(), "param_cov": cov.tolist(), "chi2": float(r.fun), "ndf": int(len(h) - 3), "b0": b0, "pred_hist": h, "pred_err": e,
            "edges": E, "rel_R": rel_R, "s1": s1, "func": func, "s2": float(s2), "h_lo": h_lo, "t_th": t_th,
            "total_0_4": float(b0.sum()), "low_1p5_smooth": float(b0[QC < 1.5].sum()), "low_1p5_hist": float(h[E[1:] <= 1.5].sum())}


# ---------------------------------------------------------------- likelihood fits (vectorised over hypotheses)
class Fitter:
    """lambda_i = mu f_i + nu b_i + eta1 b_i h_i + eta2 b_i t_i, with eta_k = nu0 s_k theta_k and Gaussian constraints
    on theta_k (nu0 = background-only fit value of nu). lambda is linear in the parameters, so the negative
    log-likelihood is convex; a projected Newton method with mu >= 0 is used."""

    def __init__(self, bm, F):
        self.F = F
        self.Bc = np.stack([bm["b0"], bm["b0"] * bm["h_lo"], bm["b0"] * bm["t_th"]], 1)   # (bins, 3)
        self.s = np.array([bm["s1"], bm["s2"]])

    def _nll(self, lam, n, eta, sig):
        return (lam - n * np.log(np.maximum(lam, 1e-300))).sum(-1) + 0.5 * ((eta / sig) ** 2).sum(-1)

    def fit_null(self, n):
        p = np.array([n.sum() / self.Bc[:, 0].sum(), 0.0, 0.0])
        for _ in range(3):                                            # nu0 depends on the fit itself: iterate
            sig = np.maximum(p[0], 1e-3) * self.s
            for _ in range(60):
                lam = np.maximum(self.Bc @ p, 1e-12)
                gr = self.Bc.T @ (1 - n / lam) + np.r_[0, p[1:] / sig ** 2]
                He = (self.Bc * (n / lam ** 2)[:, None]).T @ self.Bc + np.diag(np.r_[1e-9, 1 / sig ** 2])
                step = np.linalg.solve(He, gr)
                t = 1.0
                f0 = self._nll(self.Bc @ p, n, p[1:], sig)
                while t > 1e-4:
                    pn = p - t * step
                    lam_n = self.Bc @ pn
                    if (lam_n > 0).all() and self._nll(lam_n, n, pn[1:], sig) <= f0 + 1e-12:
                        break
                    t /= 2
                p = pn
                if np.abs(t * step).max() < 1e-8:
                    break
        lam = self.Bc @ p
        return p, float(self._nll(lam, n, p[1:], sig)), sig

    def fit_signal(self, n, idx=None, iters=80):
        """Best fit with mu >= 0 for every hypothesis (rows of F). Returns mu_hat, q0.
        Only bins with events enter the log term: sum_i lambda_i = mu sum(f) + p . sum_i B_i is known in closed form,
        which makes the fit fast (a few tens of filled bins instead of 400)."""
        F = self.F if idx is None else self.F[idx]
        p0, nll0, sig = self.fit_null(n)
        nz = n > 0
        nn = n[nz]
        H = len(F)
        A = np.concatenate([F[:, nz, None], np.broadcast_to(self.Bc[nz][None], (H, nz.sum(), 3))], 2)   # (H, filled, 4)
        lin = np.concatenate([F.sum(1)[:, None], np.broadcast_to(self.Bc.sum(0), (H, 3))], 1)        # d(sum lambda)/dp
        pen = np.r_[0.0, 0.0, 1 / sig ** 2]

        def nll(pp, rows):
            lam = np.einsum("hbk,hk->hb", A[rows], pp)
            return (lin[rows] * pp).sum(1) - (nn * np.log(np.maximum(lam, 1e-300))).sum(1) + 0.5 * (pp ** 2 * pen).sum(1)
        p = np.tile(np.r_[0.0, p0], (H, 1))
        cur = nll(p, np.arange(H))
        live = np.ones(H, bool)
        for _ in range(iters):
            rows = np.where(live)[0]
            if len(rows) == 0:
                break
            Ar, pr = A[rows], p[rows]
            lam = np.maximum(np.einsum("hbk,hk->hb", Ar, pr), 1e-12)
            gr = lin[rows] - np.einsum("hbk,hb->hk", Ar, nn / lam) + pr * pen
            He = np.einsum("hbk,hb,hbl->hkl", Ar, nn / lam ** 2, Ar) + np.diag(pen + 1e-9)[None]
            stuck = (pr[:, 0] <= 0) & (gr[:, 0] > 0)                  # mu at its bound and pushing below it
            He[stuck, 0, :] = 0
            He[stuck, :, 0] = 0
            He[stuck, 0, 0] = 1
            gr[stuck, 0] = 0
            step = np.linalg.solve(He, gr[:, :, None])[:, :, 0]
            t = np.ones(len(rows))
            done = np.zeros(len(rows), bool)
            for _ in range(25):
                pn = pr - t[:, None] * step
                pn[:, 0] = np.maximum(pn[:, 0], 0)
                lam_n = np.einsum("hbk,hk->hb", Ar, pn)
                bg_ok = (np.einsum("bk,hk->hb", self.Bc, pn[:, 1:]) + 1e-12 > -pn[:, :1] * F[rows]).all(1)   # all bins > 0
                ok = (lam_n > 0).all(1) & bg_ok
                new = np.full(len(rows), np.inf)
                if ok.any():
                    new[ok] = (lin[rows[ok]] * pn[ok]).sum(1) - (nn * np.log(lam_n[ok])).sum(1) + 0.5 * (pn[ok] ** 2 * pen).sum(1)
                acc = ok & (new <= cur[rows] + 1e-10) & ~done
                pr[acc] = pn[acc]
                cur[rows[acc]] = new[acc]
                done |= acc
                t[~done] /= 2
                if done.all():
                    break
            p[rows] = pr
            moved = np.abs(step * t[:, None]).max(1)
            live[rows[(moved < 1e-7) | ~done]] = False
        q0 = np.maximum(2 * (nll0 - cur), 0)
        q0[p[:, 0] <= 0] = 0
        return p[:, 0], q0

    def upper_limit(self, n, idx, mu_max=80, n_mu=321, cl=0.95):
        """Flat prior in mu >= 0 applied to the profile likelihood: 95 % credible upper limit for each hypothesis in idx."""
        F = self.F[idx]
        p0, _, sig = self.fit_null(n)
        mus = np.linspace(0, mu_max, n_mu)
        out = []
        for f in F:
            nl = []
            p = np.r_[p0]
            for mu in mus:
                for _ in range(40):                                   # profile nu, eta1, eta2 at fixed mu
                    lam = np.maximum(mu * f + self.Bc @ p, 1e-12)
                    gr = self.Bc.T @ (1 - n / lam) + np.r_[0, p[1:] / sig ** 2]
                    He = (self.Bc * (n / lam ** 2)[:, None]).T @ self.Bc + np.diag(np.r_[1e-9, 1 / sig ** 2])
                    step = np.linalg.solve(He, gr)
                    t = 1.0
                    f0 = self._nll(mu * f + self.Bc @ p, n, p[1:], sig)
                    while t > 1e-4:
                        pn = p - t * step
                        lam_n = mu * f + self.Bc @ pn
                        if (lam_n > 0).all() and self._nll(lam_n, n, pn[1:], sig) <= f0 + 1e-12:
                            break
                        t /= 2
                    p = pn
                    if np.abs(t * step).max() < 1e-7:
                        break
                nl.append(self._nll(mu * f + self.Bc @ p, n, p[1:], sig))
            nl = np.array(nl)
            post = np.exp(-(nl - nl.min()))
            c = np.cumsum(post)
            c /= c[-1]
            out.append(float(np.interp(cl, c, mus)))
        return np.array(out)


# ---------------------------------------------------------------- pseudo-experiments
def toy_background(bm, rng, nu=None):
    nu = bm["total_0_4"] if nu is None else nu
    th = rng.standard_normal(2)
    shape = bm["b0"] * np.clip(1 + bm["s1"] * th[0] * bm["h_lo"] + bm["s2"] * th[1] * bm["t_th"], 0, None)
    return rng.poisson(nu * shape / shape.sum()).astype(float)


def expected(args):
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    z = np.load(args.pairs)
    X, cols = z["X"], list(z["cols"])
    w = windows(Path("results_mixing"))
    par = json.loads(Path("results_selection/selection_check_global_dxy_0.02_bwin_8.7_11.2.json").read_text())
    pp = par["global_dxy_0.02"]["signal_region"]
    sig_J, sig_Y = pp["jpsi_sigma"][0], pp["ups1_sigma"][0]
    t0 = time.time()
    sm = signal_model(Toy(X, cols, w), sig_J, sig_Y)
    print(f"signal model: c0 = {sm['c0']:.4f}; sigma_core(Q) = " +
          ", ".join(f"{q:g}: {1000 * s:.1f} MeV" for q, s in zip(sm["q_grid"], sm["sigma_core"]) if q in (0.05, 0.3, 1.0, 2.5)) +
          f"  ({time.time() - t0:.0f} s)", flush=True)
    bm = background_model("results_background/background_components.json")
    print(f"background: Q^a exp(bQ) a = {bm['params'][1]:.3f}, b = {bm['params'][2]:.3f}, chi2 {bm['chi2']:.1f}/{bm['ndf']}; "
          f"total 0-4 GeV {bm['total_0_4']:.1f}; below 1.5 GeV {bm['low_1p5_smooth']:.2f} (histogram {bm['low_1p5_hist']:.2f}); "
          f"s1 {bm['s1']:.2f}, s2 {bm['s2']:.2f}", flush=True)
    H, F = hypotheses(sm)
    names = np.array([h[0] for h in H])
    q0s = np.array([h[1] for h in H])
    in_target = (q0s >= TARGET[0] - 1e-9) & (q0s <= TARGET[1] + 1e-9)
    fit = Fitter(bm, F)
    rng = np.random.default_rng(SEED)
    rep = {"signal_model": sm, "hypotheses": {k: int((names == k).sum()) for k in WIDTHS}, "predicted_Q0": PREDICTED,
           "target_window": TARGET, "scan_range": Q0_RANGE,
           "background_model": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in bm.items()
                                if k not in ("h_lo", "t_th", "b0")}}

    # 1) background-only pseudo-experiments: distribution of the maximum q0 (look-elsewhere effect)
    nt = args.toys
    maxq_all, maxq_tgt, q_ref = [], [], {k: [] for k in WIDTHS}
    ref_idx = {k: int(np.where(names == k)[0][np.argmin(np.abs(q0s[names == k] - Q_REF))]) for k in WIDTHS}
    for i in range(nt):
        n = toy_background(bm, rng)
        _, q0 = fit.fit_signal(n)
        maxq_all.append(q0.max())
        maxq_tgt.append(q0[in_target].max())
        for k in WIDTHS:
            q_ref[k].append(q0[ref_idx[k]])
        if (i + 1) % 1000 == 0:
            print(f"  background-only toys {i + 1}/{nt} ({time.time() - t0:.0f} s)", flush=True)
    maxq_all, maxq_tgt = np.array(maxq_all), np.array(maxq_tgt)
    rep["background_only"] = {
        "toys": nt,
        "max_q0_all": {"median": float(np.median(maxq_all)), "q_for_global_2sigma": float(np.quantile(maxq_all, 1 - norm.sf(2))),
                       "q_for_global_3sigma": float(np.quantile(maxq_all, 1 - norm.sf(3))) if norm.sf(3) * nt >= 3 else None},
        "max_q0_target": {"median": float(np.median(maxq_tgt)), "q_for_target_2sigma": float(np.quantile(maxq_tgt, 1 - norm.sf(2))),
                          "q_for_target_3sigma": float(np.quantile(maxq_tgt, 1 - norm.sf(3))) if norm.sf(3) * nt >= 3 else None},
        "local_check_at_Q_ref": {k: {"P(q0 > 1)": float(np.mean(np.array(v) > 1)), "asymptotic": float(norm.sf(1)),
                                     "P(q0 > 4)": float(np.mean(np.array(v) > 4)), "asymptotic_4": float(norm.sf(2))}
                                 for k, v in q_ref.items()}}
    # global p-value as a function of the local significance (for the unblinded result)
    zl = np.linspace(0, 5, 51)
    rep["background_only"]["p_global_vs_local_Z"] = {"local_Z": zl.tolist(),
                                                     "p_global_all": [float(np.mean(maxq_all >= z_ ** 2)) for z_ in zl],
                                                     "p_global_target": [float(np.mean(maxq_tgt >= z_ ** 2)) for z_ in zl]}
    np.savez_compressed(out / "toys_background_only.npz", max_q0_all=maxq_all, max_q0_target=maxq_tgt,
                        **{f"q0_ref_{k}": np.array(v) for k, v in q_ref.items()})
    print("max q0: all median %.2f, target median %.2f" % (np.median(maxq_all), np.median(maxq_tgt)), flush=True)

    # 2) signal injection at Q_REF: median local Z and how often the target-window search would find it
    inj = {}
    for k in WIDTHS:
        f = F[ref_idx[k]]
        inj[k] = []
        for N in args.inject:
            zs, pg = [], []
            for _ in range(args.toys_inj):
                n = toy_background(bm, rng) + rng.poisson(N * f)
                _, q0 = fit.fit_signal(n, idx=np.where(in_target)[0])
                zs.append(np.sqrt(q0[np.argmin(np.abs(q0s[in_target] - Q_REF) + 10 * (names[in_target] != k))]))
                pg.append(np.mean(maxq_tgt >= q0.max()))
            inj[k].append({"N": N, "median_local_Z": float(np.median(zs)), "median_p_target": float(np.median(pg)),
                           "frac_target_3sigma": float(np.mean(np.array(pg) < norm.sf(3)))})
        print(f"  injection {k}: " + "; ".join(f"N={d_['N']}: Z_loc {d_['median_local_Z']:.1f}, p_target {d_['median_p_target']:.3f}"
                                             for d_ in inj[k]) + f" ({time.time() - t0:.0f} s)", flush=True)
    rep["signal_injection_at_Q_ref"] = inj

    # 3) expected upper limits: Asimov (background expectation as data) along Q0, and toys at Q_REF
    asimov = bm["b0"].copy()
    grid_q = np.arange(0.05, 2.51, 0.05)
    lim_idx = [int(np.where(names == k)[0][np.argmin(np.abs(q0s[names == k] - g_))]) for k in WIDTHS for g_ in grid_q]
    lim_idx = np.unique(np.r_[lim_idx, list(ref_idx.values())])
    ul = fit.upper_limit(asimov, lim_idx)
    rep["expected_limits_asimov"] = [{"width": names[i], "Q0": float(q0s[i]), "N95": float(u)} for i, u in zip(lim_idx, ul)]
    ul_t = {k: [] for k in WIDTHS}
    for _ in range(args.toys_ul):
        n = toy_background(bm, rng)
        for k, u in zip(WIDTHS, fit.upper_limit(n, np.array(list(ref_idx.values())))):
            ul_t[k].append(u)
    rep["expected_limits_toys_at_Q_ref"] = {k: {"median": float(np.median(v)), "16%": float(np.quantile(v, 0.16)),
                                                "84%": float(np.quantile(v, 0.84))} for k, v in ul_t.items()}
    print("expected 95% limits at Q_ref (toys): " + json.dumps({k: round(v["median"], 1) for k, v in rep["expected_limits_toys_at_Q_ref"].items()}), flush=True)
    rep["reference_nonresonant_JU_in_window"] = json.loads(Path("results_background/background_components.json").read_text())["signal_ups1"]["yields"]["PU"]["JU"]
    (out / "search_expected.json").write_text(json.dumps(rep, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o)))
    plot(out, rep, sm, bm, F, H, maxq_all, maxq_tgt)
    print(f"done ({time.time() - t0:.0f} s)")


def plot(out, rep, sm, bm, F, H, maxq_all, maxq_tgt):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    BLUE, ORANGE, GREEN, GREY, INK2 = "#257de0", "#e07b25", "#2a9d6a", "#7a7a7a", "#666666"
    COL = {"res": BLUE, "w50": ORANGE, "w150": GREEN}
    LAB = {"res": "Γ = 0 (resolution only)", "w50": "Γ = 50 MeV", "w150": "Γ = 150 MeV"}
    names = np.array([h[0] for h in H])
    q0s = np.array([h[1] for h in H])
    fig, axs = plt.subplots(1, 4, figsize=(21, 4.8), dpi=150)
    # 1) background expectation and example signals (10 events each) near threshold
    ax = axs[0]
    m = QC < 1.6
    ax.fill_between(QB[:-1][m], (bm["b0"] * (1 - bm["s1"] * bm["h_lo"]))[m] * 10, (bm["b0"] * (1 + bm["s1"] * bm["h_lo"]))[m] * 10,
                    step="post", color="#e4e4e4", lw=0, label="background ± 40 % (θ1)")
    ax.stairs(bm["b0"][m] * 10, QB[:m.sum() + 1], baseline=None, color=GREY, lw=1.6, label="background expected (smooth)")
    for k in ("res", "w50", "w150"):
        i = np.where(names == k)[0][np.argmin(np.abs(q0s[names == k] - Q_REF))]
        ax.stairs((bm["b0"] + 10 * F[i])[m] * 10, QB[:m.sum() + 1], baseline=None, color=COL[k], lw=1.3, label=f"+ 10 signal events, {LAB[k]}")
    for lab, q in PREDICTED.items():
        ax.axvline(q, color=INK2, lw=0.8, ls=":")
    ax.set(xlabel="Q (GeV)", ylabel="events per 100 MeV", yscale="log", ylim=(0.05, 300),
           title="Search window J/ψ × Υ(1S): expected background\nand a 10-event signal at Q0 = 0.28 GeV (dotted: predicted 0++, 2++)")
    ax.title.set_fontsize(9)
    ax.legend(frameon=False, fontsize=7.2, loc="upper right")
    # 2) look-elsewhere: distribution of max q0 in background-only pseudo-experiments
    ax = axs[1]
    bins = np.linspace(0, max(16, maxq_all.max() + 1), 50)
    ax.hist(maxq_all, bins, histtype="step", color=BLUE, lw=1.5, label="best spot over the whole scan (0.02–2.5 GeV)")
    ax.hist(maxq_tgt, bins, histtype="step", color=ORANGE, lw=1.5, label="best spot in the target window (0.15–0.45 GeV)")
    for z_ in (2, 3):
        ax.axvline(z_ ** 2, color=GREY, lw=0.8, ls=":")
        ax.text(z_ ** 2, ax.get_ylim()[1] * 0.92, f" local {z_}σ", fontsize=7.5, color=INK2)
    ax.set(xlabel="q0 of the most signal-like spot (local Z = √q0)", ylabel="pseudo-experiments",
           title=f"Background-only pseudo-experiments ({rep['background_only']['toys']}):\nhow large a 'bump' chance alone produces")
    ax.title.set_fontsize(9)
    ax.legend(frameon=False, fontsize=7.5)
    # 3) signal injection
    ax = axs[2]
    for k, lst in rep["signal_injection_at_Q_ref"].items():
        ax.plot([d_["N"] for d_ in lst], [d_["median_local_Z"] for d_ in lst], "o-", color=COL[k], ms=4, label=LAB[k])
    for z_ in (3, 5):
        ax.axhline(z_, color=GREY, lw=0.8, ls=":")
    ax.set(xlabel="signal events injected at Q0 = 0.28 GeV", ylabel="median local significance (σ)",
           title="Expected sensitivity: local significance\nversus signal size (pseudo-experiments)")
    ax.title.set_fontsize(9)
    ax.legend(frameon=False, fontsize=7.5)
    # 4) expected upper limits along Q0 (Asimov)
    ax = axs[3]
    L = rep["expected_limits_asimov"]
    for k in WIDTHS:
        pts = sorted((d_["Q0"], d_["N95"]) for d_ in L if d_["width"] == k)
        ax.plot([p_[0] for p_ in pts], [p_[1] for p_ in pts], color=COL[k], lw=1.5, label=LAB[k])
    ax.axvspan(*TARGET, color="#f3f3f3", lw=0, zorder=0)
    ax.set(xlabel="Q0 of the hypothetical state (GeV)", ylabel="expected 95 % upper limit (signal events)",
           title="Expected upper limit if there is no signal\n(grey: target window around the predicted 1S states)", ylim=(0, None))
    ax.title.set_fontsize(9)
    ax.legend(frameon=False, fontsize=7.5)
    for ax in axs:
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(colors=INK2)
    fig.tight_layout()
    fig.savefig(out / "search_expected.png", facecolor="white")


def unblind(args):
    if not args.i_have_leandros_go:
        sys.exit("Refusing to unblind: the frozen method must be in LAB_NOTEBOOK.md and Leandro must have given his "
                 "explicit go. Re-run with --i-have-leandros-go only then.")
    out = Path(args.out)
    rep = json.loads((out / "search_expected.json").read_text())
    z = np.load(args.pairs)
    X, cols = z["X"], list(z["cols"])
    w = windows(Path("results_mixing"))
    c = lambda n: X[:, cols.index(n)]
    sel = ((c("pass_chosen") > 0) & (c("dz_AB") < JC.DZ_SIG) & in_any(c("m_A"), [w["jpsi_peak"]]) & in_any(c("m_B"), [w["ups1"]]))
    s = lambda n: X[sel, cols.index(n)]
    q = _q(s("EA"), np.stack([s("pxA"), s("pyA"), s("pzA")], 1), s("EB"), np.stack([s("pxB"), s("pyB"), s("pzB")], 1), s("m_A"), s("m_B"))
    n = np.histogram(q, QB)[0].astype(float)
    res = analyse_counts(n, out, rep)
    res.update({"events_in_window": int(sel.sum()), "events_Q_lt_1p5": int((q < 1.5).sum())})
    (out / "search_unblinded.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))


def selftest(args):
    """Runs the unblinding analysis chain on a pseudo-dataset (background toy + 8 signal events at Q0 = 0.28 GeV,
    Gamma = 50 MeV), to check the code without touching the blind data."""
    out = Path(args.out)
    rep = json.loads((out / "search_expected.json").read_text())
    bm = background_model("results_background/background_components.json")
    rng = np.random.default_rng(99)
    n = toy_background(bm, rng) + rng.poisson(8 * template(rep["signal_model"], Q_REF, WIDTHS["w50"]))
    res = analyse_counts(n, out, rep)
    (out / "search_selftest.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))


def analyse_counts(n, out, rep):
    sm = rep["signal_model"]
    bm = background_model("results_background/background_components.json")
    H, F = hypotheses(sm)
    fit = Fitter(bm, F)
    mu, q0 = fit.fit_signal(n)
    names = np.array([h[0] for h in H])
    q0s = np.array([h[1] for h in H])
    in_target = (q0s >= TARGET[0] - 1e-9) & (q0s <= TARGET[1] + 1e-9)
    toys = np.load(out / "toys_background_only.npz")
    i_all, i_t = int(np.argmax(q0)), int(np.where(in_target)[0][np.argmax(q0[in_target])])
    res = {"events_Q_0_4": int(n.sum()), "events_Q_lt_1p5_in_fit": int(n[QC < 1.5].sum()),
           "expected_Q_0_4": bm["total_0_4"], "expected_Q_lt_1p5": bm["low_1p5_smooth"],
           "best_all": {"width": names[i_all], "Q0": float(q0s[i_all]), "N": float(mu[i_all]), "local_Z": float(np.sqrt(q0[i_all])),
                        "p_global": float(np.mean(toys["max_q0_all"] >= q0[i_all]))},
           "best_target": {"width": names[i_t], "Q0": float(q0s[i_t]), "N": float(mu[i_t]), "local_Z": float(np.sqrt(q0[i_t])),
                           "p_target": float(np.mean(toys["max_q0_target"] >= q0[i_t]))}}
    ref = [int(np.where(names == k)[0][np.argmin(np.abs(q0s[names == k] - Q_REF))]) for k in WIDTHS]
    res["upper_limits_at_Q_ref"] = dict(zip(WIDTHS, fit.upper_limit(n, np.array(ref)).tolist()))
    pred = [int(np.where(names == k)[0][np.argmin(np.abs(q0s[names == k] - q))]) for k in WIDTHS for q in PREDICTED.values()]
    res["upper_limits_at_predicted_Q0"] = [{"width": names[i], "Q0": float(q0s[i]), "N95": float(u)}
                                           for i, u in zip(pred, fit.upper_limit(n, np.array(pred)))]
    # pre-declared cross-checks (reported next to the result, never used to choose it): local q0 at the best
    # target-window hypothesis with the resolution scaled by 0.7 and 1.3, the low-Q background uncertainty raised
    # from 40 % to 60 %, and the alternative background function sqrt(Q) exp(bQ + cQ^2)
    i = i_t
    checks = {}
    for lab, kw_s, kw_b in (("resolution_x0.7", 0.7, {}), ("resolution_x1.3", 1.3, {}), ("s1_0.60", 1.0, {"s1": 0.60}),
                            ("background_sqrt_exp2", 1.0, {"func": "sqrt_exp2"})):
        f1 = template(sm, q0s[i], WIDTHS[names[i]], kw_s)[None]
        fit1 = Fitter(background_model("results_background/background_components.json", **kw_b), f1)
        mu1, q01 = fit1.fit_signal(n)
        checks[lab] = {"N": float(mu1[0]), "local_Z": float(np.sqrt(q01[0]))}
    res["cross_checks_best_target"] = checks
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["expected", "selftest", "unblind"])
    ap.add_argument("--pairs", default="results_mixing/pairs.npz")
    ap.add_argument("--out", default="results_search")
    ap.add_argument("--toys", type=int, default=5000)
    ap.add_argument("--toys_inj", type=int, default=300)
    ap.add_argument("--toys_ul", type=int, default=300)
    ap.add_argument("--inject", type=float, nargs="+", default=[2, 4, 6, 8, 10, 15])
    ap.add_argument("--i-have-leandros-go", dest="i_have_leandros_go", action="store_true")
    args = ap.parse_args()
    {"expected": expected, "selftest": selftest, "unblind": unblind}[args.mode](args)


if __name__ == "__main__":
    main()
