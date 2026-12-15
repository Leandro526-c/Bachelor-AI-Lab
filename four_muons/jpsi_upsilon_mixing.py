"""
Event-mixing background for the J/psi + Upsilon pair-mass search, and its validation on signal-free regions.

Variable: Q = m(4 mu) - m(mumu)_A - m(mumu)_B, the energy released above the two dimuon masses. The search variable
will be M = Q + m(J/psi, PDG) + m(Upsilon, PDG); Q removes most of the dimuon mass resolution and is defined in the
same way for peaks and sidebands.

Mixing: the J/psi-side pair A of one event is combined with the Upsilon-side pair B of ANOTHER event of the same
region. Such combinations cannot contain a resonance, and if A and B are produced independently (two parton
scatterings, two pile-up collisions, a J/psi with an unrelated dimuon) their Q distribution is the background shape.
What mixing cannot reproduce are correlations between A and B (same hard scattering, trigger conditions on both
pairs); the validation below measures how much that matters.

BLINDING. The real Q (A and B of the same event) is computed only in signal-free regions:
  pileup      : the two pairs come from two different collisions (0.5 < dz_AB < 5 cm), so no single particle can have
                decayed into both; A in the J/psi peak, B in an Upsilon peak (same windows as the signal region);
  mB_sideband : same vertex (dz_AB < 0.3 cm), A in the J/psi peak, B outside the Upsilon peaks (8.7-9.1 or 10.65-11.2 GeV);
  mA_sideband : same vertex, A outside the J/psi peak (2.65-2.90 or 3.30-3.55 GeV), B in an Upsilon peak.
In the signal region (same vertex, A in the J/psi peak, B in an Upsilon peak) only mixed combinations are built; the
function real_q refuses this region.

    python jpsi_upsilon_mixing.py extract --skims skims skims_doublemuon skims_charmonium --out results_mixing
    python jpsi_upsilon_mixing.py validate --out results_mixing
"""
import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.stats import chi2 as chi2_dist, ks_2samp

from jpsi_upsilon_control import A_WIN, B_WIN, DZ_PAIR, DZ_SB, DZ_SIG, M_JPSI, M_UPS
from jpsi_upsilon_selection import CHOSEN, events, dedup
from quarkonium_pairs import four_vectors, mass

COLS = ["run", "lumi", "event", "stream", "trig", "npv", "dz_AB", "m_A", "m_B",
        "EA", "pxA", "pyA", "pzA", "EB", "pxB", "pyB", "pzB", "pass_chosen"]
SIGNAL_FREE = ("pileup", "mB_sideband", "mA_sideband")


def one_file(args):
    path, stream = args
    rows = []
    for (run, lumi, event, npv, trig), mu in events(path):
        nm = len(mu["pt"])
        p = four_vectors(mu["pt"], mu["eta"], mu["phi"], np.full(nm, 0.10566))
        q, dz = mu["charge"], mu["dz"]
        good = (mu["isGlobal"] > 0) & (np.abs(mu["dxy"]) < CHOSEN["dxy"])          # chosen selection, 15 Dec
        pairs = []
        for i in range(nm):
            for j in range(i + 1, nm):
                if q[i] != q[j] and abs(dz[i] - dz[j]) < DZ_PAIR:
                    pp = p[i] + p[j]
                    pairs.append((i, j, float(mass(pp)), float(np.hypot(pp[1], pp[2])), float(0.5 * (dz[i] + dz[j])), pp))
        A = [a for a in pairs if A_WIN[0] < a[2] < A_WIN[1]]
        B = [b for b in pairs if B_WIN[0] < b[2] < B_WIN[1]]
        for a in sorted(A, key=lambda a: abs(a[2] - M_JPSI)):          # same choice as jpsi_upsilon_control
            BB = [b for b in B if len({a[0], a[1], b[0], b[1]}) == 4]
            if BB:
                b = max(BB, key=lambda b: b[3])
                ok = all(good[k] for k in (a[0], a[1], b[0], b[1]))
                rows.append([run, lumi, event, stream, trig, npv, abs(a[4] - b[4]), a[2], b[2]]
                            + list(a[5]) + list(b[5]) + [float(ok)])
                break
    return rows


def extract(args):
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    jobs = [(str(f), k) for k, d in enumerate(args.skims) for f in sorted(Path(d).glob("*.npz"))]
    with Pool(args.cores) as pool:
        res = pool.map(one_file, jobs, chunksize=1)
    X, dup = dedup(res, len(COLS))
    np.savez_compressed(out / "pairs.npz", X=X, cols=COLS, streams=args.skims)
    print(f"{len(jobs)} files; {len(X)} candidates ({dup} duplicates removed), {int(X[:, -1].sum())} pass the chosen selection",
          flush=True)


# ---------------------------------------------------------------- regions
def windows(out):
    """Peak windows from the fits of the selection study (chosen selection): J/psi peak +-90 MeV around the fitted
    mean, Upsilon(nS) peaks +-2 sigma (widths proportional to mass, common shift from the pile-up sideband fit)."""
    ref = json.loads((out.parent / "results_selection" / "selection_study.json").read_text())["reference"]
    chk = json.loads((out.parent / "results_selection" / "selection_check_global_dxy_0.02.json").read_text())["global_dxy_0.02"]
    jm = ref["jpsi_mean"]
    sh, s1 = chk["sideband"]["ups_shift"][0], chk["sideband"]["ups1_sigma"][0]
    ups = [(M + sh - 2 * s1 * M / M_UPS[0], M + sh + 2 * s1 * M / M_UPS[0]) for M in M_UPS]
    return {"jpsi_peak": (jm - 0.09, jm + 0.09), "jpsi_sidebands": [(2.65, 2.90), (3.30, 3.55)],
            "ups1": ups[0], "ups23": (ups[1][0], ups[2][1]), "ups_sidebands": [(8.7, 9.1), (10.65, 11.2)]}


def in_any(x, ranges):
    ok = np.zeros(len(x), bool)
    for lo, hi in ranges:
        ok |= (x > lo) & (x < hi)
    return ok


def regions(X, cols, w, chosen=True):
    c = lambda n: X[:, cols.index(n)]
    mA, mB, dz = c("m_A"), c("m_B"), c("dz_AB")
    base = c("pass_chosen") > 0 if chosen else np.ones(len(X), bool)
    jp = in_any(mA, [w["jpsi_peak"]])
    js = in_any(mA, w["jpsi_sidebands"])
    up = in_any(mB, [w["ups1"], w["ups23"]])
    us = in_any(mB, w["ups_sidebands"])
    same, pu = dz < DZ_SIG, (dz > DZ_SB[0]) & (dz < DZ_SB[1])
    return {"pileup": base & pu & jp & up, "mB_sideband": base & same & jp & us, "mA_sideband": base & same & js & up,
            "signal_ups1": base & same & jp & in_any(mB, [w["ups1"]]),
            "signal_ups23": base & same & jp & in_any(mB, [w["ups23"]])}


# ---------------------------------------------------------------- Q values
def _q(EA, PA, EB, PB, mA, mB):
    E = EA + EB
    P = PA + PB
    return np.sqrt(np.maximum(E ** 2 - (P ** 2).sum(1), 0)) - mA - mB


def real_q(X, cols, sel, region):
    """Q of A and B from the SAME event. Allowed only in signal-free regions (blinding)."""
    if region not in SIGNAL_FREE:
        raise PermissionError(f"region '{region}' is blind: the real J/psi Upsilon mass is not computed")
    c = lambda n: X[sel, cols.index(n)]
    return _q(c("EA"), np.stack([c("pxA"), c("pyA"), c("pzA")], 1), c("EB"), np.stack([c("pxB"), c("pyB"), c("pzB")], 1),
              c("m_A"), c("m_B"))


def mixed_q(X, cols, sel, k=100, seed=1):
    """Q of A from event i with B from event j != i, same region. Events are shuffled, then A_i is combined with
    B_(i+s) for k distinct non-zero shifts s: every A and every B is used k times, never with its own partner."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(np.where(sel)[0])
    n = len(idx)
    k = min(k, n - 1)
    shifts = rng.choice(np.arange(1, n), size=k, replace=False)
    c = lambda n_: X[idx, cols.index(n_)]
    EA, PA, mA = c("EA"), np.stack([c("pxA"), c("pyA"), c("pzA")], 1), c("m_A")
    EB, PB, mB = c("EB"), np.stack([c("pxB"), c("pyB"), c("pzB")], 1), c("m_B")
    out = [_q(EA, PA, np.roll(EB, -s), np.roll(PB, -s, 0), mA, np.roll(mB, -s)) for s in shifts]
    return np.concatenate(out)


def compare(qr, qm, qmax=10.0, min_exp=10):
    """Binned chi2 (bins merged until >= min_exp expected events, mixed template normalised to the real count) and
    a two-sample Kolmogorov-Smirnov test, on 0 < Q < qmax GeV."""
    qr, qm = qr[qr < qmax], qm[qm < qmax]
    fine = np.linspace(0, qmax, 201)
    hr, _ = np.histogram(qr, fine)
    hm, _ = np.histogram(qm, fine)
    expv = hm * len(qr) / max(len(qm), 1)
    edges, o, e, acc_o, acc_e = [0.0], [], [], 0, 0.0
    for i in range(len(hr)):
        acc_o += hr[i]
        acc_e += expv[i]
        if acc_e >= min_exp:
            o.append(acc_o); e.append(acc_e); edges.append(fine[i + 1]); acc_o, acc_e = 0, 0.0
    if acc_e > 0 and o:
        o[-1] += acc_o; e[-1] += acc_e; edges[-1] = qmax
    o, e = np.array(o, float), np.array(e)
    chi2 = float(((o - e) ** 2 / e).sum())
    ndf = len(o) - 1
    ks = ks_2samp(qr, qm)
    return {"n_real": int(len(qr)), "n_mixed": int(len(qm)), "chi2": chi2, "ndf": ndf,
            "p_chi2": float(chi2_dist.sf(chi2, ndf)) if ndf > 0 else float("nan"),
            "ks_stat": float(ks.statistic), "p_ks": float(ks.pvalue),
            "frac_real_Q_below_1GeV": float(np.mean(qr < 1)), "frac_mixed_Q_below_1GeV": float(np.mean(qm < 1)),
            "frac_real_Q_below_3GeV": float(np.mean(qr < 3)), "frac_mixed_Q_below_3GeV": float(np.mean(qm < 3))}


def topology(X, cols, sel, q, qcut=1.5):
    """Low-Q pairs versus the others: angular distance dR between the two dimuons and their pT (diagnostic)."""
    c = lambda n: X[sel, cols.index(n)]
    PA, PB = np.stack([c("pxA"), c("pyA"), c("pzA")], 1), np.stack([c("pxB"), c("pyB"), c("pzB")], 1)
    ptA, ptB = np.hypot(PA[:, 0], PA[:, 1]), np.hypot(PB[:, 0], PB[:, 1])
    dphi = np.abs(np.angle(np.exp(1j * (np.arctan2(PA[:, 1], PA[:, 0]) - np.arctan2(PB[:, 1], PB[:, 0])))))
    dR = np.hypot(np.arcsinh(PA[:, 2] / ptA) - np.arcsinh(PB[:, 2] / ptB), dphi)
    lo = q < qcut
    med = lambda v, m: float(np.median(v[m])) if m.any() else float("nan")
    return {"n_low_Q": int(lo.sum()), "median_dR_low_Q": med(dR, lo), "median_dR_other": med(dR, ~lo),
            "median_ptA_low_Q": med(ptA, lo), "median_ptA_other": med(ptA, ~lo),
            "median_ptB_low_Q": med(ptB, lo), "median_ptB_other": med(ptB, ~lo), "frac_Q_above_10GeV": float(np.mean(q > 10))}


def validate(args):
    out = Path(args.out)
    z = np.load(out / "pairs.npz")
    X, cols = z["X"], list(z["cols"])
    w = windows(out)
    rep = {"windows": w, "k_mix": args.k}
    curves = {}
    for chosen in (True, False):
        tag = "chosen" if chosen else "baseline"
        R = regions(X, cols, w, chosen)
        rep[tag] = {"counts": {r: int(s.sum()) for r, s in R.items()}}
        for r in SIGNAL_FREE:
            qr = real_q(X, cols, R[r], r)
            qm = mixed_q(X, cols, R[r], args.k)
            rep[tag][r] = compare(qr, qm)
            rep[tag][r]["topology_Q_below_1.5GeV"] = topology(X, cols, R[r], qr)
            curves[f"{tag}_{r}_real"], curves[f"{tag}_{r}_mixed"] = qr, qm
            s = rep[tag][r]
            print(f"{tag:8s} {r:12s} n={s['n_real']:5d}  chi2/ndf = {s['chi2']:.1f}/{s['ndf']} (p = {s['p_chi2']:.3f})  "
                  f"KS p = {s['p_ks']:.3f}  Q<1 GeV real {s['frac_real_Q_below_1GeV']:.3f} mixed {s['frac_mixed_Q_below_1GeV']:.3f}",
                  flush=True)
        for r in ("signal_ups1", "signal_ups23"):        # background templates only (mixed), no real Q
            curves[f"{tag}_{r}_mixed"] = mixed_q(X, cols, R[r], args.k)
        print(tag, "counts:", rep[tag]["counts"], flush=True)
    np.savez_compressed(out / "q_curves.npz", **curves)
    (out / "mixing_validation.json").write_text(json.dumps(rep, indent=1, default=float))
    plot(out, rep, curves)


def plot(out, rep, curves):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    BLUE, GREY, INK2 = "#257de0", "#7a7a7a", "#666666"
    titles = {"pileup": "two different collisions\n(pile-up, J/ψ peak × Υ peaks)",
              "mB_sideband": "same collision, fake Υ\n(J/ψ peak × m_B sidebands)",
              "mA_sideband": "same collision, fake J/ψ\n(m_A sidebands × Υ peaks)"}
    fig, axs = plt.subplots(2, 3, figsize=(15, 6.4), dpi=150, gridspec_kw=dict(height_ratios=[3, 1]), sharex=True)
    edges = np.r_[np.arange(0, 3, 0.25), np.arange(3, 6, 0.5), np.arange(6, 10.01, 1.0)]
    for j, r in enumerate(SIGNAL_FREE):
        qr, qm = curves[f"chosen_{r}_real"], curves[f"chosen_{r}_mixed"]
        hr, _ = np.histogram(qr, edges)
        hm, _ = np.histogram(qm, edges)
        wdt = np.diff(edges)
        scale = (qr < edges[-1]).sum() / max((qm < edges[-1]).sum(), 1)
        cen = 0.5 * (edges[1:] + edges[:-1])
        ax = axs[0, j]
        ax.stairs(hm * scale / wdt, edges, color=GREY, lw=1.8, label="mixed events (prediction)")
        ax.errorbar(cen, hr / wdt, yerr=np.sqrt(hr) / wdt, fmt="o", ms=3.5, color=BLUE, label="real pairs")
        s = rep["chosen"][r]
        ax.set_title(f"{titles[r]}: {s['n_real']} pairs, χ²/ndf = {s['chi2']:.0f}/{s['ndf']}, KS p {'< 0.001' if s['p_ks'] < 0.001 else '= %.2f' % s['p_ks']}", fontsize=9.5)
        ax.set_ylabel("pairs per GeV")
        ax.legend(frameon=False, fontsize=8)
        rat = np.where(hm > 0, hr / np.maximum(hm * scale, 1e-9), np.nan)
        err = np.where(hm > 0, np.sqrt(hr) / np.maximum(hm * scale, 1e-9), np.nan)
        axs[1, j].errorbar(cen, rat, yerr=err, fmt="o", ms=3, color=BLUE)
        axs[1, j].axhline(1, color=GREY, lw=1)
        axs[1, j].set(ylim=(0, 2.5), xlabel="Q = m(4μ) − m(μμ)_A − m(μμ)_B (GeV)", ylabel="real / mixed")
        for ax_ in (axs[0, j], axs[1, j]):
            for sp in ("top", "right"):
                ax_.spines[sp].set_visible(False)
            ax_.tick_params(colors=INK2)
    fig.tight_layout()
    fig.savefig(out / "mixing_validation.png", facecolor="white")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["extract", "validate"])
    ap.add_argument("--skims", nargs="+", default=["skims", "skims_doublemuon", "skims_charmonium"])
    ap.add_argument("--out", default="results_mixing")
    ap.add_argument("--cores", type=int, default=4)
    ap.add_argument("--k", type=int, default=100, help="number of mixed partners per pair A")
    args = ap.parse_args()
    {"extract": extract, "validate": validate}[args.mode](args)


if __name__ == "__main__":
    main()
