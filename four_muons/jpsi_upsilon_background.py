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


def predict(X, cols, w, par, b_win, P, S, U, V, n_boot=500, seed=7, mix_from=None):
    """Background Q histogram in P x U (same vertex) and its bootstrap uncertainty."""
    n = {r: kind_yields(par, b_win, A, B) for r, (A, B) in {"PU": (P, U), "PV": (P, V), "SU": (S, U), "SV": (S, V)}.items()}
    q = {r: real_q_guarded(X, cols, masks(X, cols, A, B), w) for r, (A, B) in {"PV": (P, V), "SU": (S, U), "SV": (S, V)}.items()}
    counts = {r: int(masks(X, cols, A, B).sum()) for r, (A, B) in {"PU": (P, U), "PV": (P, V), "SU": (S, U), "SV": (S, V)}.items()}
    # independent J/psi x Upsilon shape: mixing inside the target window (A_i with B_j, i != j)
    mix_sel = masks(X, cols, *(mix_from or (P, U)))
    f_JU = unit(hist(mixed_q(X, cols, mix_sel, k=100)))
    rng = np.random.default_rng(seed)

    def shapes(hPV, hSU, hSV):
        f_cc = unit(hSV)
        # P x V = Jc + cc (+ small JU, cU tails); S x U = cU + cc (+ small Jc, JU); scale each sideband histogram to
        # the fitted total of its region, subtract the other kinds, renormalise.
        def extract(h, region, kind, known):
            tot = sum(n[region].values())
            g = h * tot / max(h.sum(), 1) - sum(n[region][k] * known[k] for k in known)
            return unit(np.clip(g, 0, None))
        f_Jc = extract(hPV, "PV", "Jc", {"cc": f_cc, "JU": f_JU, "cU": f_cc})
        f_cU = extract(hSU, "SU", "cU", {"cc": f_cc, "JU": f_JU, "Jc": f_Jc})
        return {"JU": f_JU, "Jc": f_Jc, "cU": f_cU, "cc": f_cc}

    def total(f):
        return sum(n["PU"][k] * f[k] for k in KINDS)

    f = shapes(hist(q["PV"]), hist(q["SU"]), hist(q["SV"]))
    pred = total(f)
    boots = []
    for _ in range(n_boot):
        wts = {r: rng.poisson(1.0, len(q[r])) for r in q}
        boots.append(total(shapes(hist(q["PV"], wts["PV"]), hist(q["SU"], wts["SU"]), hist(q["SV"], wts["SV"]))))
    boots = np.array(boots)
    return {"yields": n, "events": counts, "pred": pred, "pred_err": boots.std(0), "shapes": f,
            "sideband_events": {r: int(len(q[r])) for r in q}}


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
    rep = {"edges": EDGES.tolist(), "windows": w}
    res = {}

    # closure tests: pseudo-target windows outside the blind region, real Q compared with the prediction
    tests = {"closure_mB": (P, S, [(10.65, 10.95)], [(8.7, 9.1), (10.95, 11.2)]),
             "closure_mA": ([(3.30, 3.42)], [(2.65, 2.90), (3.42, 3.55)], U, V)}
    for name, (P_, S_, U_, V_) in tests.items():
        r = predict(X, cols, w, par, b_win, P_, S_, U_, V_)
        q_obs = real_q_guarded(X, cols, masks(X, cols, P_, U_), w)
        obs = hist(q_obs)
        r["obs"] = obs
        # same comparison for pure mixing inside the pseudo-target window, normalised to the same total
        mix = unit(hist(mixed_q(X, cols, masks(X, cols, P_, U_), k=100))) * obs.sum()
        r["mix_only"] = mix
        c_abs = closure_chi2(obs, r["pred"], r["pred_err"])
        c_comp = closure_chi2(obs, r["pred"] * obs.sum() / r["pred"].sum(), r["pred_err"] * obs.sum() / r["pred"].sum())
        c_mix = closure_chi2(obs, mix, np.zeros_like(mix))
        rep[name] = {"windows": {"P": P_, "S": S_, "U": U_, "V": V_}, "yields": r["yields"], "events": r["events"],
                     "observed_total": float(obs.sum()), "predicted_total": float(r["pred"].sum()),
                     "chi2_components_absolute": c_abs, "shape_chi2_components": c_comp, "shape_chi2_mixing_only": c_mix,
                     "obs_Q_lt_1.5": float(obs[LOW].sum()), "pred_Q_lt_1.5": float(r["pred"][LOW].sum()),
                     "pred_err_Q_lt_1.5": float(np.sqrt((r["pred_err"][LOW] ** 2).sum())),
                     "mix_Q_lt_1.5": float(mix[LOW].sum())}
        res[name] = r
        print(name, json.dumps({k: v for k, v in rep[name].items() if k not in ("windows", "yields")}, default=float), flush=True)

    # signal window: prediction only (blind)
    r = predict(X, cols, w, par, b_win, P, S, U, V)
    mix = unit(hist(mixed_q(X, cols, masks(X, cols, P, U), k=100))) * r["pred"].sum()
    res["signal_ups1"] = r
    res["signal_ups1"]["mix_only"] = mix
    rep["signal_ups1"] = {"yields": r["yields"], "events": r["events"], "sideband_events": r["sideband_events"],
                          "predicted_total": float(r["pred"].sum()),
                          "pred_Q_lt_1.5": float(r["pred"][LOW].sum()),
                          "pred_err_Q_lt_1.5": float(np.sqrt((r["pred_err"][LOW] ** 2).sum())),
                          "mix_only_Q_lt_1.5": float(mix[LOW].sum()),
                          "pred_hist": r["pred"].tolist(), "pred_err_hist": r["pred_err"].tolist(), "mix_only_hist": mix.tolist()}
    print("signal_ups1 (prediction only):", json.dumps({k: v for k, v in rep["signal_ups1"].items() if "hist" not in k}, default=float), flush=True)
    (out / "background_components.json").write_text(json.dumps(rep, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o)))
    plot(out, rep, res)


def plot(out, rep, res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    BLUE, GREY, ORANGE, INK2 = "#257de0", "#7a7a7a", "#e07b25", "#666666"
    wdt = np.diff(EDGES)
    cen = 0.5 * (EDGES[1:] + EDGES[:-1])
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.6), dpi=150)
    titles = {"closure_mB": "closure test 1: J/ψ peak × m_B in 10.65–10.95 GeV\n(real J/ψ + fake Υ, answer known)",
              "closure_mA": "closure test 2: m_A in 3.30–3.42 GeV × Υ(1S)\n(fake J/ψ + real Υ, answer known)"}
    for ax, name in zip(axs[:2], ("closure_mB", "closure_mA")):
        r, s = res[name], rep[name]
        r = {key: (v[:-1] if isinstance(v, np.ndarray) and v.shape == (len(EDGES),) else v) for key, v in r.items()}
        k = 1.0
        ax.fill_between(EDGES, np.r_[(r["pred"] - r["pred_err"]) * k / wdt, 0], np.r_[(r["pred"] + r["pred_err"]) * k / wdt, 0],
                        step="post", color="#d6e6f8", lw=0, label="components (± stat.)")
        ax.stairs(r["pred"] * k / wdt, EDGES, color=BLUE, lw=1.8)
        ax.stairs(r["mix_only"] / wdt, EDGES, color=ORANGE, lw=1.5, ls="--", label="event mixing only")
        ax.errorbar(cen, r["obs"] / wdt, yerr=np.sqrt(r["obs"]) / wdt, fmt="o", ms=3.5, color="black", label="real pairs")
        cc, cm = s["chi2_components_absolute"], s["shape_chi2_mixing_only"]
        ax.set_title(f"{titles[name]}\nχ²/ndf: components {cc['chi2']:.0f}/{cc['ndf']}, mixing only {cm['chi2']:.0f}/{cm['ndf']}", fontsize=9.5)
        ax.set(xlabel="Q (GeV)", ylabel="pairs per GeV")
        ax.legend(frameon=False, fontsize=8)
    ax = axs[2]
    r = {key: (v[:-1] if isinstance(v, np.ndarray) and v.shape == (len(EDGES),) else v) for key, v in res["signal_ups1"].items()}
    ax.fill_between(EDGES, np.r_[(r["pred"] - r["pred_err"]) / wdt, 0], np.r_[(r["pred"] + r["pred_err"]) / wdt, 0],
                    step="post", color="#d6e6f8", lw=0, label="components (± stat.)")
    ax.stairs(r["pred"] / wdt, EDGES, color=BLUE, lw=1.8)
    ax.stairs(r["mix_only"] / wdt, EDGES, color=ORANGE, lw=1.5, ls="--", label="event mixing only")
    ax.axvspan(0.15, 0.45, color="#f3f3f3", lw=0, zorder=0)
    ax.text(0.5, ax.get_ylim()[1] * 0.9 if ax.get_ylim()[1] > 0 else 1, "predicted\nbc b̄c̄", fontsize=8, color=INK2)
    ax.set_title("search window J/ψ × Υ(1S): predicted background only\n(data still blind)", fontsize=9.5)
    ax.set(xlabel="Q = m(4μ) − m(μμ)_A − m(μμ)_B (GeV)", ylabel="pairs per GeV")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    for ax in axs:
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(colors=INK2)
    fig.tight_layout()
    fig.savefig(out / "background_components.png", facecolor="white")


if __name__ == "__main__":
    main()
