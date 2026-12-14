"""Figures for level 1: (1) which known planets are recovered, as a function of depth and period;
(2) phase-folded light curves of a few instructive cases."""
import sys, os, glob, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import transit_search as ts

rec, res_csv, lcdir, outdir = sys.argv[1:5]
r = pd.read_csv(rec); res = pd.read_csv(res_csv)
os.makedirs(outdir, exist_ok=True)

# 1. recovery map
S = r[r.searchable & r.exp_depth.notna()]
fig, ax = plt.subplots(figsize=(7, 4.5))
style = {"recovered": ("#1b9e77", "o", "recovered"), "alias": ("#d95f02", "s", "found at 2x or 1/2 period"),
         "missed": ("#7570b3", "x", "missed")}
for st, (c, m, lab) in style.items():
    s = S[S.status == st]
    ax.scatter(s.period, s.exp_depth * 1e6, c=c, marker=m, s=45, label=f"{lab} ({len(s)})")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("orbital period [days]"); ax.set_ylabel("expected transit depth [ppm]")
ax.set_title("TESS sector 1: known planets with >= 2 transits, classical BLS search")
ax.legend(frameon=False, fontsize=9); fig.tight_layout()
fig.savefig(os.path.join(outdir, "1_recovery_map.png"), dpi=150); plt.close(fig)

# 2. folded light curves
def fold_plot(ax, tic, period, t0, dur, title):
    f = glob.glob(os.path.join(lcdir, f"*{tic:016d}*s_lc.fits"))[0]
    t, y, _ = ts.load_lc(f); t, y = ts.detrend(t, y)
    ph = ((t - t0 + 0.5 * period) % period) - 0.5 * period
    w = np.abs(ph) < 3 * dur
    ax.plot(ph[w] * 24, (y[w] - 1) * 1e3, ".", ms=1.5, c="0.6")
    b = np.linspace(-3 * dur, 3 * dur, 61); k = np.digitize(ph[w], b)
    mb = [np.median(y[w][k == i]) if np.sum(k == i) > 3 else np.nan for i in range(1, len(b))]
    ax.plot(0.5 * (b[1:] + b[:-1]) * 24, (np.array(mb) - 1) * 1e3, "-", c="k", lw=1.5)
    ax.set_title(title, fontsize=9); ax.set_xlabel("hours from mid-transit"); ax.set_ylabel("flux - 1 [ppt]")

cases = [x.split(":", 1) for x in sys.argv[5:]]   # tic:label
fig, axs = plt.subplots(1, len(cases), figsize=(4 * len(cases), 3.4))
for ax, (tic, label) in zip(np.atleast_1d(axs), cases):
    c = res[(res.tic == int(tic))].sort_values("sde", ascending=False).iloc[0]
    fold_plot(ax, int(tic), c.period, c.t0, c.duration,
              f"{label}\nP = {c.period:.3f} d, SDE {c.sde:.1f}, SNR {c.snr:.0f}")
fig.tight_layout(); fig.savefig(os.path.join(outdir, "2_folded_examples.png"), dpi=150)
