"""Figure of the unblinded comb test (reads unblind.json, unblind_curves.npz, unblind_pattern_T.npy).

Panels: (a) combined Q(m0) on the real spectra; (b) each spectrum's q at the best m0 and at m0 = 100 GeV;
(c) leave-one-peak-out contributions of the 4 comb peaks; (d) pattern test.
Usage: python plot_unblind.py [--out unblind.png]
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import comb
import config

BLUE, GREY, INK, INK2 = "#257de0", "#9c9c9c", "#191919", "#666666"
LABELS = {"atlas_gg": "ATLAS γγ", "atlas_ee": "ATLAS ee", "atlas_mm": "ATLAS μμ",
          "cms_ee": "CMS ee", "cms_mm": "CMS μμ", "atlas_4l": "ATLAS 4ℓ (ZZ)"}


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GREY)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="unblind.png")
    args = ap.parse_args()
    rep = json.load(open("unblind.json"))
    d = np.load("unblind_curves.npz")
    Tp = np.load("unblind_pattern_T.npy")
    grid, Q = d["grid"], d["Q"]
    c = rep["combined"]
    m_best = c["m0_global"]
    ib, i100 = int(np.argmin(abs(grid - m_best))), int(np.argmin(abs(grid - 100.0)))

    fig, axs = plt.subplots(2, 2, figsize=(11, 7.6), dpi=200)
    fig.patch.set_facecolor("white")

    ax = axs[0, 0]
    style(ax)
    ax.axvspan(*config.M0_TARGET, color="#eef4fc", lw=0)
    ax.plot(grid, Q, color=BLUE, lw=2)
    ax.plot([m_best], [Q[ib]], "o", ms=7, color=BLUE, mec="white", mew=2)
    ax.annotate(f"best m0 = {m_best:g} GeV\nT = {c['T_global']:.1f}, global p = {c['p_global']:.3f}",
                (m_best, Q[ib]), xytext=(112, Q[ib]), textcoords="data", fontsize=9, color=INK, va="top",
                arrowprops=dict(arrowstyle="-", color=GREY, lw=0.8))
    ax.text(np.mean(config.M0_TARGET), ax.get_ylim()[0] + 0.5, "claimed\nwindow", ha="center", va="bottom",
            fontsize=8, color=INK2)
    ax.set_xlabel("m0 (GeV): comb peaks at m0 × 3.83, 7.02, 10.17, 13.32", fontsize=9, color=INK2)
    ax.set_ylabel("Q(m0) = Σ 2ΔlnL over 6 spectra", fontsize=9, color=INK2)
    ax.set_title("(a) Comb evidence on the real spectra", fontsize=10, color=INK, loc="left")

    ax = axs[0, 1]
    style(ax)
    names = config.SPECTRA
    y = np.arange(len(names))
    qb = [d[f"q_{n}"][ib] for n in names]
    q1 = [d[f"q_{n}"][i100] for n in names]
    ax.barh(y + 0.2, qb, height=0.36, color=BLUE, label=f"at best m0 = {m_best:g} GeV")
    ax.barh(y - 0.2, q1, height=0.36, color=GREY, label="at m0 = 100 GeV")
    ax.set_yticks(y, [LABELS[n] for n in names], fontsize=9, color=INK)
    ax.invert_yaxis()
    ax.set_xlabel("q (2ΔlnL) of each spectrum", fontsize=9, color=INK2)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color="#e6e6e6", lw=0.8)
    ax.set_title("(b) Which spectra drive it", fontsize=10, color=INK, loc="left")

    ax = axs[1, 0]
    style(ax)
    lb = c["peak_contributions_at_m0_global"]
    l1 = c["peak_contributions_at_m0_100"]
    x = np.arange(4)
    ax.bar(x - 0.2, lb, width=0.36, color=BLUE, label=f"m0 = {m_best:g} GeV")
    ax.bar(x + 0.2, l1, width=0.36, color=GREY, label="m0 = 100 GeV")
    ax.set_xticks(x, [f"peak {k + 1}\n{m_best * comb.X_J1[k]:.0f} / {100 * comb.X_J1[k]:.0f} GeV" for k in range(4)],
                  fontsize=8, color=INK)
    ax.set_ylabel("loss of 2ΔlnL if this peak is removed", fontsize=9, color=INK2)
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("(c) Leave-one-peak-out", fontsize=10, color=INK, loc="left")

    ax = axs[1, 1]
    style(ax)
    pt = rep["pattern_test"]
    ax.hist(Tp, bins=30, color=GREY, edgecolor="white", lw=1)
    ax.axvline(pt["T_comb"], color=BLUE, lw=2)
    ax.text(pt["T_comb"], ax.get_ylim()[1] * 0.95,
            f"  Bessel comb\n  {100 * pt['fraction_patterns_at_least_as_good']:.0f} % of random\n  patterns do as well",
            fontsize=8.5, color=INK, va="top")
    ax.set_xlabel("best T of a random 4-peak pattern (same span)", fontsize=9, color=INK2)
    ax.set_ylabel(f"patterns (of {pt['n_patterns']})", fontsize=9, color=INK2)
    ax.set_title("(d) Pattern test", fontsize=10, color=INK, loc="left")

    fig.tight_layout()
    fig.savefig(args.out, facecolor="white")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
