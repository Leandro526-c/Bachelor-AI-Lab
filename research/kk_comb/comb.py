"""Comb-aware resonance test: four peaks at m0 * (zeros of J1), widths growing like x^3.

Signal hypothesis (Le Yaouanc & Richard, arXiv:2610.05889): KK graviton masses
M_k = m0 * x_k with x_k = 3.8317, 7.0156, 10.1735, 13.3237 (zeros of the Bessel function J1)
and widths Gamma_k = 0.06 * x_k^3 * (m0 / 100 GeV) GeV (their formula is given for m0 = 100 GeV;
we scale it linearly with m0 so that Gamma/M stays fixed). Each peak: Breit-Wigner convolved
with the detector resolution; its yield mu_k >= 0 is free (the branching ratios to each final
state and the production rates of the four states are not predicted precisely).

Background: either the experiment's published prediction times a smooth correction
exp(t0 + t1 u + t2 u^2), u = ln(m / 700 GeV), or (when no prediction is published) the ATLAS
dijet-like function N (1 - x^(1/3))^b x^(a0 + a1 ln x), x = m / 13 TeV.

Test statistic for one spectrum and one m0: q(m0) = 2 [NLL(background only) - NLL(background + comb)],
with all background parameters refitted in both fits (Poisson likelihood, binned).
"""
import numpy as np
from scipy.optimize import minimize
from scipy.special import voigt_profile

X_J1 = np.array([3.8317060, 7.0155867, 10.1734681, 13.3236919])
SQRT_S = 13000.0


def widths(m0, ratios=None):
    x = X_J1 if ratios is None else X_J1[0] * np.asarray(ratios)
    return 0.06 * x**3 * (m0 / 100.0)


def masses(m0, ratios=None):
    x = X_J1 if ratios is None else X_J1[0] * np.asarray(ratios)
    return m0 * x


def peak_template(spec, M, Gamma, step=0.25):
    """Expected fraction of a unit-yield peak falling in each bin of `spec`."""
    lo, hi = spec.edges[0], spec.edges[-1]
    x = np.arange(lo, hi + step, step)
    pdf = np.zeros_like(x)
    for w, s in spec.resolution(M):
        pdf += w * voigt_profile(x - M, max(s, 1e-3), Gamma / 2.0)
    cdf = np.concatenate([[0.0], np.cumsum(0.5 * (pdf[1:] + pdf[:-1]) * step)])
    return np.diff(np.interp(spec.edges, x, cdf))


class Model:
    """Binned Poisson model for one spectrum."""

    def __init__(self, spec):
        self.spec = spec
        c = spec.centres
        self.w = spec.widths
        if spec.bkg_pred is not None:
            self.kind = "pred"
            self.base = np.clip(spec.bkg_pred, 1e-9, None)
            self.u = np.log(c / 700.0)
            self.feat = np.vstack([np.ones_like(c), self.u, self.u**2])   # 3 x nbins
            self.theta0 = np.zeros(3)
        else:
            self.kind = "func"
            x = c / SQRT_S
            L = np.log(x)
            self.lw = np.log(self.w)
            rows = [np.log(1 - x ** (1 / 3)), L, L**2]          # b, a0, a1
            self.offset = np.zeros_like(c)
            if spec.name in ("atlas_ee", "atlas_mm"):
                # ATLAS dilepton form: Z Breit-Wigner x (1 - x^(1/3))^b x^(a0 + a1 L + a2 L^2 + a3 L^3)
                mz, gz = 91.1876, 2.4952
                self.offset = -np.log((c**2 - mz**2) ** 2 + (mz * gz) ** 2)
                rows.append(L**3)
            raw = np.vstack(rows)
            # standardise the shape features (same function family, better-conditioned fit)
            self.f_mean, self.f_std = raw.mean(axis=1), raw.std(axis=1)
            std = (raw - self.f_mean[:, None]) / self.f_std[:, None]
            self.feat = np.vstack([np.ones_like(c), std])
            self.theta0 = None   # set by init_func_params

    def init_func_params(self, total, n=None):
        """Starting values for the background function, normalised to `total` events.
        If counts n are given, the shape is first fitted by least squares on log(n)."""
        th = np.zeros(self.feat.shape[0])
        b = np.exp(self.feat.T @ th + self.lw + self.offset)
        th[0] = np.log(total / b.sum())
        if n is not None:
            ok = n > 0
            y = np.log(n[ok]) - self.lw[ok] - self.offset[ok]
            th, *_ = np.linalg.lstsq(self.feat[:, ok].T, y, rcond=None)
        self.theta0 = th

    def bkg(self, th):
        if self.kind == "pred":
            return self.base * np.exp(np.clip(self.feat.T @ th, -50, 50))
        return np.exp(np.clip(self.feat.T @ th + self.lw + self.offset, -700, 700))

    def fit(self, n, T=None, start=None):
        """Minimise the NLL for counts n with optional signal templates T (k x nbins, yields >= 0).
        Returns (nll, params) with params = (background parameters, yields in events)."""
        nth = self.feat.shape[0]
        k = 0 if T is None else T.shape[0]
        th_ref = self.theta0 if start is None else start[:nth]
        if k:
            b_ref = self.bkg(th_ref)
            scale = np.sqrt(np.maximum(T @ np.maximum(b_ref, 1.0), 1.0))
            Ts = T * scale[:, None]
        else:
            scale = np.empty(0)
            Ts = None
        if start is None:
            p0 = np.concatenate([self.theta0, np.full(k, 0.5)])
        else:
            p0 = np.concatenate([start[:nth], start[nth:] / scale if k else np.empty(0)])

        def f(p):
            th, mu = p[:nth], p[nth:]
            b = self.bkg(th)
            nu = b + (mu @ Ts if k else 0.0)
            nu = np.maximum(nu, 1e-12)
            nll = np.sum(nu - n * np.log(nu))
            r = 1.0 - n / nu
            g_th = self.feat @ (r * b)
            g_mu = Ts @ r if k else np.empty(0)
            return nll, np.concatenate([g_th, g_mu])

        bounds = [(None, None)] * nth + [(0.0, None)] * k
        res = minimize(f, p0, jac=True, method="L-BFGS-B", bounds=bounds,
                       options={"maxiter": 5000, "ftol": 1e-14, "gtol": 1e-9, "maxcor": 30})
        p = res.x.copy()
        if k:
            p[nth:] *= scale
        return res.fun, p


class CombScan:
    """Pre-computes the comb templates of one spectrum on a grid of m0 values."""

    def __init__(self, spec, m0_grid, ratios=None, margin=1.0):
        self.spec, self.model, self.m0 = spec, Model(spec), np.asarray(m0_grid)
        lo, hi = spec.edges[0], spec.edges[-1]
        self.T, self.active = [], []
        for m0 in self.m0:
            Ms, Gs = masses(m0, ratios), widths(m0, ratios)
            rows, act = [], []
            for M, G in zip(Ms, Gs):
                s_res = max(s for _, s in spec.resolution(M))
                half = margin * np.hypot(s_res, G / 2.0)
                if lo + half < M < hi - half:
                    rows.append(peak_template(spec, M, G))
                    act.append(True)
                else:
                    act.append(False)
            self.T.append(np.array(rows) if rows else None)
            self.active.append(act)

    def q_curve(self, n, theta_start=None):
        """q(m0) for counts n, plus the background-only fit and the fitted yields."""
        md = self.model
        if theta_start is not None:
            md.theta0 = theta_start
        nll0, th0 = md.fit(n)
        md.theta0 = th0
        nll0, th0 = md.fit(n)            # refit from the converged point (stabilises the func model)
        q = np.zeros(len(self.m0))
        mus = []
        start = None
        for i, T in enumerate(self.T):
            if T is None:
                mus.append(np.zeros(0))
                continue
            k = T.shape[0]
            if start is None or len(start) != len(th0) + k:
                start = np.concatenate([th0, np.full(k, 1.0)])
            nll1, p = md.fit(n, T, start)
            # second start from the background-only solution with zero yields, keep the best
            nll1b, pb = md.fit(n, T, np.concatenate([th0, np.zeros(k)]))
            if nll1b < nll1:
                nll1, p = nll1b, pb
            q[i] = max(0.0, 2.0 * (nll0 - nll1))
            mus.append(p[len(th0):])
            start = p
        return q, th0, mus


def local_z(q):
    """Rough local significance sqrt(q) (one-sided); only used for display, never for p-values."""
    return np.sqrt(np.maximum(q, 0.0))
