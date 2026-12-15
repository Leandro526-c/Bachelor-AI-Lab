"""Transit search for ultra-short periods (USP, 0.15 to 0.55 days) on TESS SPOC 2-min light curves.

Same chain as transit_search.py, with three changes forced by the short orbits:
  * finer binning (BIN_MIN = 4 min instead of 10): a transit at P = 0.2-0.5 d lasts 15 min to ~2 h,
    so 10-min bins would leave only 2-3 points in a short transit;
  * shorter box durations (17 min to 2.2 h) instead of 43 min to 6 h;
  * shorter detrending window (WINDOW = 0.5 d, still more than 5 times the longest USP transit),
    because many stars around these periods vary on timescales of hours.
The period grid starts at 0.15 d (shortest TOI: 0.152 d) and ends at 0.55 d, overlapping the
0.5 d lower limit of the main search.
"""
import numpy as np
from astropy.timeseries import BoxLeastSquares
from scipy.ndimage import median_filter

import transit_search as ts

WINDOW = 0.5
BIN_MIN = 4.0
PMIN, PMAX = 0.15, 0.55
DURATIONS = np.array([0.012, 0.018, 0.025, 0.035, 0.05, 0.07, 0.09])   # days (17 min to 2.2 h)
SDE_MIN, SNR_MIN = 9.0, 7.0


def search(t, f, max_signals=2, sde_min=SDE_MIN, snr_min=SNR_MIN, stop_below=True,
           bin_min=BIN_MIN, durations=DURATIONS, pmin=PMIN, pmax=PMAX):
    tb, fb, nb = ts.bin_lc(t, f, bin_min)
    sig = 1.4826 * np.median(np.abs(fb - np.median(fb)))
    dy = np.full_like(fb, sig)
    out, mask = [], np.ones(len(tb), bool)
    for i in range(max_signals):
        tt, ff, ee = tb[mask], fb[mask], dy[mask]
        if len(tt) < 500:
            break
        bls = BoxLeastSquares(tt, ff, ee)
        periods = bls.autoperiod(durations, minimum_period=pmin, maximum_period=pmax,
                                 minimum_n_transit=3, frequency_factor=1.0)
        res = bls.power(periods, durations, objective="snr")
        p = np.asarray(res.power)
        flat = p - median_filter(p, size=2001, mode="nearest")
        j = int(np.argmax(flat))
        sde = (flat[j] - flat.mean()) / flat.std()
        P, T0, D = res.period[j], res.transit_time[j], res.duration[j]
        st = bls.compute_stats(P, D, T0)
        depth, derr = st["depth"]
        odd, even = st["depth_odd"], st["depth_even"]
        oe = abs(odd[0] - even[0]) / np.hypot(odd[1], even[1])
        half = st["depth_half"]       # depth at half the period: a binary with equal eclipses shows ~ the same depth
        cand = dict(signal=i, period=P, t0=T0, duration=D, depth=depth,
                    snr=depth / derr if derr > 0 else 0.0, sde=sde, odd_even_sigma=oe,
                    depth_half=half[0], noise_bin=sig, n_points=len(tt))
        out.append(cand)
        if stop_below and not (sde >= sde_min and cand["snr"] >= snr_min):
            break
        mask &= ~bls.transit_mask(tb, P, 1.5 * D, T0)
    return out


def run_file(path, window=WINDOW, **kw):
    try:
        t, f, e = ts.load_lc(path)
        t, f = ts.detrend(t, f, window=window)
        return [dict(file=path, **c) for c in search(t, f, **kw)]
    except Exception as err:
        return [dict(file=path, error=repr(err))]
