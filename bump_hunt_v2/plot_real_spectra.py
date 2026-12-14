"""
Figures for real_spectra.py: the CMS dimuon spectrum with the windows used, and, for each known resonance,
the fraction of thinned replicas in which each method finds it, against the fraction of data kept.

    python plot_real_spectra.py --results results_real --spectrum ../real_data/cms2011_dimuon_fine.csv
"""
import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from real_spectra import CONTROLS, REBIN, TARGETS, WINDOW

STYLE = {"meta": ("meta-judge", "#1f6feb", "-o"), "old": ("old scan (Z > 3.5)", "#d1242f", "-s"),
         "poly": ("S_poly", "#8c959f", "--^")}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results_real")
    p.add_argument("--spectrum", default="../real_data/cms2011_dimuon_fine.csv")
    args = p.parse_args()
    out = Path(args.results)
    r = json.load(open(out / "real_spectra.json"))
    summ = r["summary"]

    d = pd.read_csv(args.spectrum, comment="#")
    L = len(d) // REBIN * REBIN
    n = d["events"].to_numpy()[:L].reshape(-1, REBIN).sum(1)
    lo, hi = d["m_low_GeV"].to_numpy()[:L:REBIN], d["m_high_GeV"].to_numpy()[REBIN - 1:L:REBIN]
    m = np.sqrt(lo * hi)

    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.step(m, n, where="mid", color="black", lw=1)
    for nm, a in TARGETS.items():
        ax.axvspan(lo[a], hi[a + WINDOW - 1], color="#1f6feb", alpha=0.12)
        ax.text(np.sqrt(lo[a] * hi[a + WINDOW - 1]), n.max() * 1.6, nm, ha="center", fontsize=8, color="#1f6feb")
    for nm, a in CONTROLS.items():
        ax.axvspan(lo[a], hi[a + WINDOW - 1], color="#8c959f", alpha=0.15)
    ax.set(xscale="log", yscale="log", xlabel="dimuon mass M (GeV)", ylabel=f"events per bin (Δln M = {np.log(hi[0] / lo[0]):.4f})",
           title="CMS Open Data 2011, 100,000 dimuon events: target windows (blue) and control windows (grey)")
    ax.set_ylim(top=n.max() * 4)
    fig.tight_layout()
    fig.savefig(out / "1_spectrum_and_windows.png", dpi=130)

    names = list(TARGETS) + list(CONTROLS)
    methods = [k for k in STYLE if k in next(iter(summ[names[0]].values()))]
    fig, axes = plt.subplots(2, 4, figsize=(15, 7), sharex=True, sharey=True)
    for ax, nm in zip(axes.flat, names):
        fr = sorted(summ[nm], key=float)
        x = [float(f) for f in fr]
        for k in methods:
            lab, col, ls = STYLE[k]
            ax.plot(x, [100 * summ[nm][f][k] for f in fr], ls, color=col, label=lab, ms=4)
        ax.set(xscale="log", title=nm + ("" if nm in TARGETS else "  (false alarms)"), ylim=(-5, 105))
        ax.grid(alpha=0.3)
    for ax in axes[1]:
        ax.set_xlabel("fraction of the data kept")
    axes[0, 0].set_ylabel("% of replicas: resonance found")
    axes[1, 0].set_ylabel("% of replicas: BUMP announced")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("How little data does each method need? (30 random thinnings per fraction)")
    fig.tight_layout()
    fig.savefig(out / "2_found_vs_data.png", dpi=130)
    print("figures written in", out)


if __name__ == "__main__":
    main()
