"""
Data-driven background for the J/psi + Upsilon pair-mass search, built by components, with closure tests.

Why: event mixing (jpsi_upsilon_mixing.py) reproduces pairs from two different collisions but not the fake pairs from
the same collision, which contain more collimated four-muon systems at small Q (LAB_NOTEBOOK.md, 15 Dec 19:55), exactly
where the predicted bc b̄c̄ states lie. Here the background in a target window "P x U" (pair A in window P, pair B in
window U, same vertex) is the sum of four kinds of combinations, each with its own Q shape:
  JU  real J/psi x real Upsilon (non-resonant)  : shape from event mixing inside the target window (independent pairs),
  Jc  real J/psi x continuum dimuon             : shape from the real Q in P x V (V = m_B sidebands),
  cU  continuum dimuon x real Upsilon           : shape from the real Q in S x U (S = m_A sidebands),
  cc  continuum x continuum                     : shape from the real Q in S x V (corner).
The numbers of each kind in every region come from the 2-D (m_A, m_B) fit of jpsi_upsilon_control.py (chosen selection,
m_B window 8.7-11.2 GeV), integrated over the region. The sideband shapes are corrected for their own small admixtures
(e.g. cc inside P x V) before use. Statistical uncertainty: bootstrap of the sideband events.

Assumption to test: the Q shape of each kind does not depend on where m_A, m_B lie inside their windows. Closure tests
apply the full method to pseudo-target windows where the true answer may be looked at (no J/psi peak x Upsilon peak):
  closure_mB : P x [10.65, 10.95] predicted from P x ([8.7, 9.1] + [10.95, 11.2]) and the m_A sidebands;
  closure_mA : [3.30, 3.42] x Upsilon(1S) predicted from ([2.65, 2.90] + [3.42, 3.55]) x Upsilon(1S) and the m_B sidebands.

BLINDING: real Q is never computed for a same-vertex event with A in the J/psi peak and B in an Upsilon peak
(real_q_guarded raises). In the signal window only the prediction is produced.

    python jpsi_upsilon_background.py --out results_background
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import chi2 as chi2_dist

import jpsi_upsilon_control as JC
from jpsi_upsilon_mixing import _q, in_any, mixed_q, windows

EDGES = np.r_[np.arange(0, 3, 0.25), np.arange(3, 6, 0.5), np.arange(6, 10.01, 1.0)]
KINDS = ["JU", "Jc", "cU", "cc"]
LOW = np.r_[EDGES[:-1] < 1.5, False]          # bins with Q < 1.5 GeV (last entry: overflow bin)


def fit_params(sel_dir):
    d = json.loads((sel_dir / "selection_check_global_dxy_0.02_bwin_8.7_11.2.json").read_text())["global_dxy_0.02"]
    par = np.array([d["signal_region"][k][0] for k in JC.NAMES])
    err = np.array([d["signal_region"][k][1] for k in JC.NAMES])
    return par, err, (8.7, 11.2)


def kind_yields(par, b_win, A_ranges, B_ranges):
    """Expected number of each kind of combination with m_A in A_ranges and m_B in B_ranges (2-D fit integrated)."""
    JC.B_WIN = b_win
    def integ(f, ranges):
        tot = 0.0
        for lo, hi in ranges:
            x = np.linspace(lo, hi, 2001)
            tot += np.trapezoid(f(x), x) if hasattr(np, "trapezoid") else np.trapz(f(x), x)
        return tot
    sa = lambda m: JC._two_gauss(m, par[8], par[9])
    ba = lambda m: JC._cont(m, JC.A_WIN, par[12], par[13])
    ub = [lambda m, M=M: JC._two_gauss(m, M + par[10], par[11] * M / JC.M_UPS[0]) for M in JC.M_UPS]
    bb = lambda m: JC._cont(m, b_win, par[14], par[15])
    IA_s, IA_b = integ(sa, A_ranges), integ(ba, A_ranges)
    IB_u = [integ(u, B_ranges) for u in ub]
    IB_b = integ(bb, B_ranges)
    return {"JU": sum(par[k] * IA_s * IB_u[k] for k in range(3)), "Jc": par[3] * IA_s * IB_b,
            "cU": sum(par[4 + k] * IA_b * IB_u[k] for k in range(3)), "cc": par[7] * IA_b * IB_b}


def masks(X, cols, A_ranges, B_ranges):
    c = lambda n: X[:, cols.index(n)]
    return (c("pass_chosen") > 0) & (c("dz_AB") < JC.DZ_SIG) & in_any(c("m_A"), A_ranges) & in_any(c("m_B"), B_ranges)


def real_q_guarded(X, cols, sel, w):
    c = lambda n: X[:, cols.index(n)]
    blind = (c("dz_AB") < JC.DZ_SIG) & in_any(c("m_A"), [w["jpsi_peak"]]) & in_any(c("m_B"), [w["ups1"], w["ups23"]])
    if (sel & blind).any():
        raise PermissionError("selection touches the blind region (same vertex, J/psi peak x Upsilon peak)")
    s = lambda n: X[sel, cols.index(n)]
    return _q(s("EA"), np.stack([s("pxA"), s("pyA"), s("pzA")], 1), s("EB"), np.stack([s("pxB"), s("pyB"), s("pzB")], 1),
              s("m_A"), s("m_B"))


def hist(q, w=None):
    """Q histogram on EDGES plus one overflow bin (Q >= 10 GeV), so that shapes are normalised over all Q and the
    kinds are mixed with their true weights."""
    return np.histogram(q, np.r_[EDGES, np.inf], weights=w)[0].astype(float)


def unit(h):
    return h / h.sum() if h.sum() > 0 else h


Q_LOW = 1.5          # GeV: "collimated" pairs are those with Q below this value


def lowq_sample(X, cols, w, P, exclude_B=()):
    """Same-vertex events with A in P and B anywhere in 8.0-11.5 GeV except the Upsilon peaks (blind for P = J/psi
    peak) and except exclude_B: their m_B and whether Q < Q_LOW. Used to measure how the fraction of collimated
    pairs changes with m_B."""
    c = lambda n: X[:, cols.index(n)]
    sel = ((c("pass_chosen") > 0) & (c("dz_AB") < JC.DZ_SIG) & in_any(c("m_A"), P) & (c("m_B") > 8.0) & (c("m_B") < 11.5)
           & ~in_any(c("m_B"), [w["ups1"], w["ups23"]] + list(exclude_B)))
    q = real_q_guarded(X, cols, sel, w)
    return X[sel, cols.index("m_B")], (q < Q_LOW).astype(float)


def fit_logistic(x, y, wts=None):
    """Fraction of collimated pairs p(m_B) = 1 / (1 + exp(-(a + b (m_B - 9.45)))), weighted maximum likelihood."""
    from scipy.optimize import minimize
    wts = np.ones(len(x)) if wts is None else wts
    def nll(u):
        z_ = u[0] + u[1] * (x - 9.45)
        return np.sum(wts * (np.logaddexp(0, z_) - y * z_))
    return minimize(nll, [-4.5, 0.0], method="BFGS").x


def p_logistic(ab, x):
    return 1 / (1 + np.exp(-(ab[0] + ab[1] * (np.asarray(x) - 9.45))))


def p_target(ab, ranges):
    xs = np.concatenate([np.linspace(lo, hi, 101) for lo, hi in ranges])
    return float(p_logistic(ab, xs).mean())


MA0 = 3.093          # GeV: reference m_A of the 2-D logistic (centre of the J/psi peak window)


def lowq_sample_cont(X, cols, w, S, exclude=None):
    """Same-vertex events with A in the m_A sidebands S (A is a continuum dimuon, not a J/psi) and B anywhere in
    8.0-11.5 GeV (all allowed: the blind region needs A in the J/psi peak), except the rectangle exclude = (A_ranges,
    B_ranges) (the target of a closure test). Returns m_A, m_B and whether Q < Q_LOW. Used to measure how the fraction
    of collimated pairs of the continuum-J/psi kinds (cU, cc) changes with both masses."""
    c = lambda n: X[:, cols.index(n)]
    sel = ((c("pass_chosen") > 0) & (c("dz_AB") < JC.DZ_SIG) & in_any(c("m_A"), S) & (c("m_B") > 8.0) & (c("m_B") < 11.5))
    if exclude is not None:
        sel &= ~(in_any(c("m_A"), exclude[0]) & in_any(c("m_B"), exclude[1]))
    q = real_q_guarded(X, cols, sel, w)
    return X[sel, cols.index("m_A")], X[sel, cols.index("m_B")], (q < Q_LOW).astype(float)


def fit_logistic2(mA, mB, y, wts=None):
    """p(m_A, m_B) = 1 / (1 + exp(-(a + b (m_B - 9.45) + c (m_A - MA0)))), weighted maximum likelihood."""
    from scipy.optimize import minimize
    wts = np.ones(len(y)) if wts is None else wts
    def nll(u):
        z_ = u[0] + u[1] * (mB - 9.45) + u[2] * (mA - MA0)
        return np.sum(wts * (np.logaddexp(0, z_) - y * z_))
    return minimize(nll, [-2.5, 0.0, 0.0], method="BFGS").x


def p_logistic2(u, mA, mB):
    return 1 / (1 + np.exp(-(u[0] + u[1] * (np.asarray(mB) - 9.45) + u[2] * (np.asarray(mA) - MA0))))


def p_target2(u, A_ranges, B_ranges):
    xa = np.concatenate([np.linspace(lo, hi, 41) for lo, hi in A_ranges])
    xb = np.concatenate([np.linspace(lo, hi, 41) for lo, hi in B_ranges])
    ga, gb = np.meshgrid(xa, xb)
    return float(p_logistic2(u, ga, gb).mean())


def predict(X, cols, w, par, b_win, P, S, U, V, n_boot=500, seed=7, mix_from=None, lowq=None, lowq_c=None,
            ju_like_jc=False):
    """Background Q histogram in P x U (same vertex) and its bootstrap uncertainty.
    lowq = (m_B array, is_low array) of the sample used to fit p(m_B): if given, the P x V events that give the Jc
    shape are reweighted so that their fraction of collimated pairs is the one expected inside U (collimated pairs by
    p_U / p(m_B), the others by (1 - p_U) / (1 - p(m_B)); the shape inside each class is kept). The fit of p(m_B) is
    repeated in every bootstrap replica. lowq_c = (m_A, m_B, is_low) of continuum-J/psi events: if given, the
    fraction of collimated pairs of the cc and cU shapes is moved from its value in the sideband where the shape is
    measured (S x V, S x U) to the one expected where the shape is used (P x V and S x U for the subtractions, P x U
    for the prediction), using the 2-D logistic p(m_A, m_B); refit in every bootstrap replica. ju_like_jc: systematic variant in which the real J/psi x Upsilon pairs have
    the same fraction of collimated pairs as the corrected Jc kind instead of the event-mixing value."""
    n = {r: kind_yields(par, b_win, A, B) for r, (A, B) in {"PU": (P, U), "PV": (P, V), "SU": (S, U), "SV": (S, V)}.items()}
    q = {r: real_q_guarded(X, cols, masks(X, cols, A, B), w) for r, (A, B) in {"PV": (P, V), "SU": (S, U), "SV": (S, V)}.items()}
    counts = {r: int(masks(X, cols, A, B).sum()) for r, (A, B) in {"PU": (P, U), "PV": (P, V), "SU": (S, U), "SV": (S, V)}.items()}
    # independent J/psi x Upsilon shape: mixing inside the target window (A_i with B_j, i != j)
    mix_sel = masks(X, cols, *(mix_from or (P, U)))
    f_JU = unit(hist(mixed_q(X, cols, mix_sel, k=100)))
    rng = np.random.default_rng(seed)
    mB_PV = X[masks(X, cols, P, V), cols.index("m_B")]
    mAB = {r: (X[masks(X, cols, A, B), cols.index("m_A")], X[masks(X, cols, A, B), cols.index("m_B")])
           for r, (A, B) in {"SU": (S, U), "SV": (S, V)}.items()}
    lowbin = np.r_[EDGES[:-1] < Q_LOW, False]
    info = {}

    def jc_weights(wl=None):
        if lowq is None:
            return np.ones(len(q["PV"])), None, None
        ab = fit_logistic(lowq[0], lowq[1], wl)
        pt, pi = p_target(ab, U), p_logistic(ab, mB_PV)
        low = q["PV"] < Q_LOW
        return np.where(low, pt / pi, (1 - pt) / (1 - pi)), ab, pt

    def reclass(f, frac_low):
        """Same shape inside each class (Q < Q_LOW, Q >= Q_LOW), with a new fraction of the low class."""
        g = f.copy()
        lo_, hi_ = f[lowbin].sum(), f[~lowbin].sum()
        if lo_ > 0:
            g[lowbin] *= frac_low / lo_
        g[~lowbin] *= (1 - frac_low) / hi_
        return g

    def cont_ratios(wl=None):
        """Ratios p(target) / p(source) of the collimated fraction for the continuum-J/psi kinds."""
        if lowq_c is None:
            return None, None
        u = fit_logistic2(lowq_c[0], lowq_c[1], lowq_c[2], wl)
        ps = {r: float(p_logistic2(u, *mAB[r]).mean()) for r in mAB}
        pt = {"PV": p_target2(u, P, V), "PU": p_target2(u, P, U)}
        return {"cc@PV": pt["PV"] / ps["SV"], "cc@SU": ps["SU"] / ps["SV"], "cc@PU": pt["PU"] / ps["SV"],
                "cU@PU": pt["PU"] / ps["SU"]}, (u, ps, pt)

    def scale_low(f, ratio):
        return reclass(f, min(f[lowbin].sum() * ratio, 0.95)) if ratio is not None else f

    def shapes(hPV, hSU, hSV, cr=None):
        get = (lambda k: cr[k]) if cr is not None else (lambda k: None)
        f_cc0 = unit(hSV)
        f_cc = scale_low(f_cc0, get("cc@SU"))
        # P x V = Jc + cc (+ small JU, cU tails); S x U = cU + cc (+ small Jc, JU); scale each sideband histogram to
        # the fitted total of its region, subtract the other kinds, renormalise.
        def extract(h, region, kind, known):
            tot = sum(n[region].values())
            g = h * tot / max(h.sum(), 1) - sum(n[region][k] * known[k] for k in known)
            return unit(np.clip(g, 0, None))
        f_ccPV = scale_low(f_cc0, get("cc@PV"))
        f_Jc = extract(hPV, "PV", "Jc", {"cc": f_ccPV, "JU": f_JU, "cU": f_ccPV})
        f_cU = extract(hSU, "SU", "cU", {"cc": f_cc, "JU": f_JU, "Jc": f_Jc})
        fJU = reclass(f_JU, f_Jc[lowbin].sum()) if ju_like_jc else f_JU
        return {"JU": fJU, "Jc": f_Jc, "cU": scale_low(f_cU, get("cU@PU")), "cc": scale_low(f_cc0, get("cc@PU"))}

    def total(f):
        return sum(n["PU"][k] * f[k] for k in KINDS)

    wj, ab, pt = jc_weights()
    if ab is not None:
        info = {"logistic_a_b": [float(ab[0]), float(ab[1])], "p_target": pt,
                "p_sideband_mean": float(np.mean(p_logistic(ab, mB_PV))), "fit_events": int(len(lowq[0])),
                "fit_low_Q_events": int(lowq[1].sum())}
    cr, cinfo = cont_ratios()
    if cinfo is not None:
        info["logistic2_a_b_c"] = [float(x) for x in cinfo[0]]
        info["p_cont_source"], info["p_cont_target"], info["cont_ratios"] = cinfo[1], cinfo[2], cr
        info["fit2_events"], info["fit2_low_Q_events"] = int(len(lowq_c[2])), int(lowq_c[2].sum())
    f = shapes(hist(q["PV"], wj), hist(q["SU"]), hist(q["SV"]), cr)
    pred = total(f)
    boots = []
    for _ in range(n_boot):
        wts = {r: rng.poisson(1.0, len(q[r])) for r in q}
        wl = rng.poisson(1.0, len(lowq[0])) if lowq is not None else None
        wj_b = jc_weights(wl)[0]
        cr_b = cont_ratios(rng.poisson(1.0, len(lowq_c[2])) if lowq_c is not None else None)[0]
        boots.append(total(shapes(hist(q["PV"], wts["PV"] * wj_b), hist(q["SU"], wts["SU"]), hist(q["SV"], wts["SV"]), cr_b)))
    boots = np.array(boots)
    low_by_kind = {k: float(n["PU"][k] * f[k][lowbin].sum()) for k in KINDS}
    return {"yields": n, "events": counts, "pred": pred, "pred_err": boots.std(0), "shapes": f,
            "sideband_events": {r: int(len(q[r])) for r in q}, "lowq_model": info, "low_by_kind": low_by_kind}


def closure_chi2(obs, pred, err, min_exp=5):
    o, e, v, ao, ae, av = [], [], [], 0.0, 0.0, 0.0
    for i in range(len(obs)):
        ao += obs[i]; ae += pred[i]; av += err[i] ** 2
        if ae >= min_exp:
            o.append(ao); e.append(ae); v.append(av); ao = ae = av = 0.0
    if ae > 0 and o:
        o[-1] += ao; e[-1] += ae; v[-1] += av
    o, e, v = map(np.array, (o, e, v))
    chi2 = float(((o - e) ** 2 / (e + v)).sum())
    return {"chi2": chi2, "ndf": len(o), "p": float(chi2_dist.sf(chi2, len(o)))}


def lowsum(h):
    return float(h[LOW].sum())


def lowerr(e):
    return float(np.sqrt((e[LOW] ** 2).sum()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", default="results_mixing/pairs.npz")
    ap.add_argument("--out", default="results_background")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    z = np.load(args.pairs)
    X, cols = z["X"], list(z["cols"])
    w = windows(Path("results_mixing"))
    par, err, b_win = fit_params(Path("results_selection"))
    P, S, U, V = [w["jpsi_peak"]], w["jpsi_sidebands"], [w["ups1"]], w["ups_sidebands"]
    rep = {"edges": EDGES.tolist(), "windows": w, "Q_low_GeV": Q_LOW}
    res = {}

    # how the fraction of collimated pairs changes with m_B (A in the J/psi peak, outside the blind windows)
    mB_s, low_s = lowq_sample(X, cols, w, P)
    ab = fit_logistic(mB_s, low_s)
    rep["lowq_vs_mB"] = {"events": int(len(mB_s)), "low_Q": int(low_s.sum()), "logistic_a_b": ab.tolist(),
                         "p_at": {f"{m:.2f}": float(p_logistic(ab, m)) for m in (8.0, 8.9, 9.45, 10.0, 10.8, 11.5)},
                         "binned": [{"m_B": [lo, hi], "events": int(((mB_s > lo) & (mB_s < hi)).sum()),
                                     "low_Q": int(low_s[(mB_s > lo) & (mB_s < hi)].sum())}
                                    for lo, hi in [(8.0, 8.5), (8.5, 9.0), (9.0, 9.3), (9.6, 9.85), (10.5, 11.0), (11.0, 11.5)]]}
    print("p(m_B):", json.dumps(rep["lowq_vs_mB"]["p_at"]), flush=True)

    # same for the continuum-J/psi kinds (A in the m_A sidebands, B anywhere): 2-D logistic in m_A and m_B
    cA, cB, cL = lowq_sample_cont(X, cols, w, S)
    u2 = fit_logistic2(cA, cB, cL)
    bins_A = [(2.65, 2.775), (2.775, 2.90), (3.30, 3.425), (3.425, 3.55)]
    rep["lowq_cont_vs_mA_mB"] = {
        "events": int(len(cL)), "low_Q": int(cL.sum()), "logistic2_a_b_c": u2.tolist(),
        "p_at": {f"mA={a:.2f},mB={b:.2f}": float(p_logistic2(u2, a, b)) for a in (2.75, 3.093, 3.45) for b in (8.5, 9.45, 10.5)},
        "binned_mA": [{"m_A": [lo, hi], "events": int(((cA > lo) & (cA < hi)).sum()), "low_Q": int(cL[(cA > lo) & (cA < hi)].sum())}
                      for lo, hi in bins_A],
        "binned_mA_B_in_ups": [{"m_A": [lo, hi], "events": int(((cA > lo) & (cA < hi) & in_any(cB, [w["ups1"], w["ups23"]])).sum()),
                                "low_Q": int(cL[(cA > lo) & (cA < hi) & in_any(cB, [w["ups1"], w["ups23"]])].sum())} for lo, hi in bins_A]}
    print("p_cont(m_A, m_B):", json.dumps({k: round(v, 4) for k, v in rep["lowq_cont_vs_mA_mB"]["p_at"].items()}), flush=True)

    # closure tests: pseudo-target windows outside the blind region, real Q compared with the prediction
    tests = {"closure_mB": (P, S, [(10.65, 10.95)], [(8.7, 9.1), (10.95, 11.2)]),
             "closure_mA": ([(3.30, 3.42)], [(2.65, 2.90), (3.42, 3.55)], U, V)}
    for name, (P_, S_, U_, V_) in tests.items():
        obs = hist(real_q_guarded(X, cols, masks(X, cols, P_, U_), w))
        mix = unit(hist(mixed_q(X, cols, masks(X, cols, P_, U_), k=100))) * obs.sum()
        entry = {"windows": {"P": P_, "S": S_, "U": U_, "V": V_}, "observed_total": float(obs.sum()),
                 "obs_Q_lt_1.5": lowsum(obs), "mix_Q_lt_1.5": lowsum(mix),
                 "shape_chi2_mixing_only": closure_chi2(obs, mix, np.zeros_like(mix))}
        # corrected: both smooth models refitted without the events of the target window
        variants = {"uncorrected": {}, "corrected": {"lowq_c": lowq_sample_cont(X, cols, w, S, exclude=(P_, U_))}}
        if name == "closure_mB":      # J/psi x continuum kind present only when A is in the J/psi peak
            variants["corrected"]["lowq"] = lowq_sample(X, cols, w, P_, exclude_B=U_)
        for vname, kw in variants.items():
            r = predict(X, cols, w, par, b_win, P_, S_, U_, V_, **kw)
            r["obs"], r["mix_only"] = obs, mix
            res[f"{name}_{vname}"] = r
            entry[vname] = {"yields": r["yields"], "events": r["events"], "predicted_total": float(r["pred"].sum()),
                            "chi2_absolute": closure_chi2(obs, r["pred"], r["pred_err"]),
                            "pred_Q_lt_1.5": lowsum(r["pred"]), "pred_err_Q_lt_1.5": lowerr(r["pred_err"]),
                            "lowq_model": r["lowq_model"]}
            print(name, vname, "seen", obs.sum(), "predicted %.1f" % r["pred"].sum(),
                  "chi2 %.1f/%d" % (entry[vname]["chi2_absolute"]["chi2"], entry[vname]["chi2_absolute"]["ndf"]),
                  "| Q<1.5: seen %d, predicted %.2f +- %.2f, mixing %.2f" % (lowsum(obs), lowsum(r["pred"]), lowerr(r["pred_err"]), lowsum(mix)),
                  flush=True)
        rep[name] = entry

    # signal window: prediction only (blind); nominal = corrected, plus systematic variants
    sig = {}
    both = dict(lowq=(mB_s, low_s), lowq_c=(cA, cB, cL))
    for vname, kw in {"nominal": both, "uncorrected": {}, "only_m_B_correction": dict(lowq=(mB_s, low_s)),
                      "JU_collimated_like_Jc": dict(both, ju_like_jc=True)}.items():
        r = predict(X, cols, w, par, b_win, P, S, U, V, **kw)
        res[f"signal_ups1_{vname}"] = r
        sig[vname] = {"predicted_total": float(r["pred"].sum()), "pred_Q_lt_1.5": lowsum(r["pred"]),
                      "pred_err_Q_lt_1.5": lowerr(r["pred_err"]), "lowq_model": r["lowq_model"],
                      "pred_hist": r["pred"].tolist(), "pred_err_hist": r["pred_err"].tolist(), "low_Q_by_kind": r["low_by_kind"]}
        print("signal window", vname, "Q<1.5: %.2f +- %.2f (stat)" % (lowsum(r["pred"]), lowerr(r["pred_err"])), flush=True)
    mix = unit(hist(mixed_q(X, cols, masks(X, cols, P, U), k=100))) * res["signal_ups1_nominal"]["pred"].sum()
    res["signal_ups1_nominal"]["mix_only"] = mix
    nom = sig["nominal"]["pred_Q_lt_1.5"]
    syst = {"correction_on_off": abs(nom - sig["uncorrected"]["pred_Q_lt_1.5"]),
            "JU_collimated_like_Jc": abs(sig["JU_collimated_like_Jc"]["pred_Q_lt_1.5"] - nom)}
    # remaining non-closure below Q_LOW, beyond the expected spread (Poisson + prediction stat.), as a relative
    # uncertainty: closure_mB tests the J/psi-side kinds (Jc, JU), closure_mA the continuum-J/psi kinds (cU, cc)
    def residual(c, obs):
        nc = abs(obs - c["pred_Q_lt_1.5"])
        nc_sig = np.hypot(c["pred_err_Q_lt_1.5"], np.sqrt(max(c["pred_Q_lt_1.5"], 1.0)))   # expected spread
        return float(max(nc - nc_sig, 0.0) / max(c["pred_Q_lt_1.5"], 1e-9))
    lk = res["signal_ups1_nominal"]["low_by_kind"]
    rel = {"closure_mB": residual(rep["closure_mB"]["corrected"], rep["closure_mB"]["obs_Q_lt_1.5"]),
           "closure_mA": residual(rep["closure_mA"]["corrected"], rep["closure_mA"]["obs_Q_lt_1.5"])}
    syst["closure_mB_residual_on_Jc_JU"] = rel["closure_mB"] * (lk["Jc"] + lk["JU"])
    syst["closure_mA_residual_on_cU_cc"] = rel["closure_mA"] * (lk["cU"] + lk["cc"])
    rep["signal_ups1"] = {"variants": sig, "mix_only_Q_lt_1.5": lowsum(mix), "yields": res["signal_ups1_nominal"]["yields"],
                          "events": res["signal_ups1_nominal"]["events"], "systematics_Q_lt_1.5": syst,
                          "low_Q_by_kind": lk, "relative_non_closure": rel,
                          "total_Q_lt_1.5": [nom, sig["nominal"]["pred_err_Q_lt_1.5"], float(np.sqrt(sum(v ** 2 for v in syst.values())))]}
    print("signal window, Q < 1.5 GeV: %.2f +- %.2f (stat) +- %.2f (syst); systematics %s; mixing alone %.2f"
          % (nom, sig["nominal"]["pred_err_Q_lt_1.5"], rep["signal_ups1"]["total_Q_lt_1.5"][2],
             json.dumps({k: round(v, 2) for k, v in syst.items()}), lowsum(mix)), flush=True)
    (out / "background_components.json").write_text(json.dumps(rep, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o)))
    plot(out, rep, res)


def plot(out, rep, res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    BLUE, GREY, ORANGE, INK2 = "#257de0", "#7a7a7a", "#e07b25", "#666666"
    wdt = np.diff(EDGES)
    cen = 0.5 * (EDGES[1:] + EDGES[:-1])
    cut = lambda r: {key: (v[:-1] if isinstance(v, np.ndarray) and v.shape == (len(EDGES),) else v) for key, v in r.items()}
    fig, axs = plt.subplots(1, 5, figsize=(25, 4.6), dpi=150)
    # 1) fraction of collimated pairs versus m_B
    ax = axs[0]
    L = rep["lowq_vs_mB"]
    for b_ in L["binned"]:
        n_, k_ = b_["events"], b_["low_Q"]
        p_ = k_ / max(n_, 1)
        ax.errorbar(np.mean(b_["m_B"]), 100 * p_, xerr=np.diff(b_["m_B"])[0] / 2, yerr=100 * np.sqrt(max(p_ * (1 - p_), 1 / n_) / n_),
                    fmt="o", ms=4, color=BLUE)
    xs = np.linspace(8.0, 11.5, 200)
    ax.plot(xs, 100 * p_logistic(L["logistic_a_b"], xs), color=GREY, lw=1.5, label="smooth fit (logistic)")
    for lo, hi in (rep["windows"]["ups1"], rep["windows"]["ups23"]):
        ax.axvspan(lo, hi, color="#f0f0f0", lw=0, zorder=0)
    ax.set(xlabel="m(μμ) of pair B (GeV); grey bands: Υ peaks (not used)", ylabel="% of pairs with Q < 1.5 GeV",
           title="Collimated pairs (pair A in the J/ψ peak)\nbecome rarer as m_B increases", ylim=(0, None))
    ax.title.set_fontsize(9.5)
    ax.legend(frameon=False, fontsize=8)
    # 2) fraction of collimated pairs versus m_A, continuum-J/psi kinds
    ax = axs[1]
    L2 = rep["lowq_cont_vs_mA_mB"]
    for key, mk, lab, dx in (("binned_mA", "o", "all m_B", 0.0), ("binned_mA_B_in_ups", "s", "m_B in Υ peaks only", 0.015)):
        for j, b_ in enumerate(L2[key]):
            n_, k_ = b_["events"], b_["low_Q"]
            p_ = k_ / max(n_, 1)
            ax.errorbar(np.mean(b_["m_A"]) + dx, 100 * p_, xerr=np.diff(b_["m_A"])[0] / 2, yerr=100 * np.sqrt(max(p_ * (1 - p_), 1 / n_) / n_),
                        fmt=mk, ms=4, color=BLUE, mfc=BLUE if mk == "o" else "white", label=lab if j == 0 else None)
    xa = np.linspace(2.65, 3.55, 200)
    ax.plot(xa, 100 * p_logistic2(L2["logistic2_a_b_c"], xa, 9.45), color=GREY, lw=1.5, label="smooth fit at m_B = 9.45 GeV")
    ax.axvspan(*rep["windows"]["jpsi_peak"], color="#f0f0f0", lw=0, zorder=0)
    ax.set(xlabel="m(μμ) of pair A (GeV); grey band: J/ψ peak (not used)", ylabel="% of pairs with Q < 1.5 GeV",
           title="Collimated pairs when pair A is not a J/ψ:\nabout 8 %, more on the high-mass side", ylim=(0, None))
    ax.title.set_fontsize(9.5)
    ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    # 3-4) closure tests
    titles = {"closure_mB": "closure test 1: J/ψ peak × m_B 10.65–10.95 GeV",
              "closure_mA": "closure test 2: m_A 3.30–3.42 GeV × Υ(1S)"}
    for ax, name in zip(axs[2:4], ("closure_mB", "closure_mA")):
        s_ = rep[name]
        best = "corrected" if "corrected" in s_ else "uncorrected"
        r = cut(res[f"{name}_{best}"])
        ax.fill_between(EDGES, np.r_[(r["pred"] - r["pred_err"]) / wdt, 0], np.r_[(r["pred"] + r["pred_err"]) / wdt, 0],
                        step="post", color="#d6e6f8", lw=0, label=f"components, {best} (± stat.)")
        ax.stairs(r["pred"] / wdt, EDGES, color=BLUE, lw=1.8)
        if best == "corrected":
            ru = cut(res[f"{name}_uncorrected"])
            ax.stairs(ru["pred"] / wdt, EDGES, color=BLUE, lw=1, ls=":", label="components, uncorrected")
        ax.stairs(r["mix_only"] / wdt, EDGES, color=ORANGE, lw=1.5, ls="--", label="event mixing only")
        ax.errorbar(cen, r["obs"] / wdt, yerr=np.sqrt(r["obs"]) / wdt, fmt="o", ms=3.5, color="black", label="real pairs")
        cc, cm = s_[best]["chi2_absolute"], s_["shape_chi2_mixing_only"]
        ax.set_title(f"{titles[name]} (answer known)\nχ²/ndf {cc['chi2']:.0f}/{cc['ndf']} (mixing {cm['chi2']:.0f}/{cm['ndf']}); "
                     f"Q < 1.5: seen {s_['obs_Q_lt_1.5']:.0f}, predicted {s_[best]['pred_Q_lt_1.5']:.1f} ± {s_[best]['pred_err_Q_lt_1.5']:.1f}",
                     fontsize=9)
        ax.set(xlabel="Q (GeV)", ylabel="pairs per GeV")
        ax.legend(frameon=False, fontsize=7.5)
    # 5) signal window, prediction only
    ax = axs[4]
    r = cut(res["signal_ups1_nominal"])
    ax.fill_between(EDGES, np.r_[(r["pred"] - r["pred_err"]) / wdt, 0], np.r_[(r["pred"] + r["pred_err"]) / wdt, 0],
                    step="post", color="#d6e6f8", lw=0, label="components, corrected (± stat.)")
    ax.stairs(r["pred"] / wdt, EDGES, color=BLUE, lw=1.8)
    ax.stairs(r["mix_only"] / wdt, EDGES, color=ORANGE, lw=1.5, ls="--", label="event mixing only")
    ax.axvspan(0.15, 0.45, color="#f3f3f3", lw=0, zorder=0)
    t = rep["signal_ups1"]["total_Q_lt_1.5"]
    ax.text(0.55, 0.92, "grey band: predicted bc b̄c̄ states", transform=ax.transAxes, fontsize=8, color=INK2, ha="center")
    ax.set_title(f"search window J/ψ × Υ(1S): predicted background only (data blind)\n"
                 f"Q < 1.5 GeV: {t[0]:.1f} ± {t[1]:.1f} (stat.) ± {t[2]:.1f} (syst.) events", fontsize=9)
    ax.set(xlabel="Q = m(4μ) − m(μμ)_A − m(μμ)_B (GeV)", ylabel="pairs per GeV")
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    for ax in axs:
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(colors=INK2)
    fig.tight_layout()
    fig.savefig(out / "background_components.png", facecolor="white")


if __name__ == "__main__":
    main()
