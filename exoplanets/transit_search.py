"""Classical transit search on TESS SPOC 2-min light curves (baseline for the exoplanet track).

Steps for one star:
  1. keep good cadences (QUALITY == 0, finite PDCSAP flux), normalise by the median;
  2. remove slow stellar/instrumental variations with a running median over WINDOW days
     (a transit lasts hours, so a 1-day window leaves it almost untouched);
  3. clip upward outliers (flares), bin to BIN_MIN minutes to make the search faster;
  4. Box Least Squares (BLS) over periods PMIN..PMAX with at least 2 transits;
  5. score the best peak with the SDE (how far it stands above the rest of the periodogram);
  6. mask that signal and search again (multi-planet systems), up to MAX_SIGNALS times.
"""
import numpy as np, pandas as pd
from astropy.io import fits
from astropy.timeseries import BoxLeastSquares
from scipy.ndimage import median_filter

WINDOW = 1.0          # days, running-median detrending window
BIN_MIN = 10.0        # minutes, binning before BLS
PMIN, PMAX = 0.5, 13.5  # days; 13.5 d = half a sector, so >= 2 transits. 0.3 d was tried: more false alarms (notebook 2026-12-15)
DURATIONS = np.array([0.03, 0.05, 0.08, 0.12, 0.18, 0.25])  # days (43 min to 6 h)
MAX_SIGNALS = 3
SDE_MIN, SNR_MIN = 9.0, 7.0   # detection thresholds (usual values in transit surveys)


def load_lc(path):
    with fits.open(path, memmap=False) as h:
        d = h[1].data
        t, f, e, q = d["TIME"], d["PDCSAP_FLUX"], d["PDCSAP_FLUX_ERR"], d["QUALITY"]
        ok = (q == 0) & np.isfinite(t) & np.isfinite(f) & np.isfinite(e)
        t, f, e = t[ok].astype(float), f[ok].astype(float), e[ok].astype(float)
    med = np.median(f)
    return t, f / med, e / med


def detrend(t, f, window=WINDOW):
    s = pd.Series(f, index=pd.to_timedelta(t - t[0], unit="D"))
    trend = s.rolling(f"{int(window * 24 * 60)}min", center=True, min_periods=10).median().values
    r = f / trend
    resid = r - 1
    sig = 1.4826 * np.median(np.abs(resid - np.median(resid)))
    keep = resid < 4 * sig          # flares and other upward outliers
    return t[keep], r[keep]


def bin_lc(t, f, minutes=BIN_MIN):
    w = minutes / 1440.0
    k = np.floor((t - t[0]) / w).astype(int)
    n = np.bincount(k)
    good = n > 0
    tb = np.bincount(k, t)[good] / n[good]
    fb = np.bincount(k, f)[good] / n[good]
    return tb, fb, n[good]


def search(t, f, max_signals=MAX_SIGNALS, sde_min=SDE_MIN, snr_min=SNR_MIN, stop_below=True):
    """Return a list of dicts (one per signal, strongest first). The search stops at the first signal below
    the thresholds, unless stop_below=False (used to collect noise examples for training)."""
    tb, fb, nb = bin_lc(t, f)
    sig = 1.4826 * np.median(np.abs(fb - np.median(fb)))
    dy = np.full_like(fb, sig)
    out = []
    mask = np.ones(len(tb), bool)
    for i in range(max_signals):
        tt, ff, ee = tb[mask], fb[mask], dy[mask]
        if len(tt) < 200:
            break
        bls = BoxLeastSquares(tt, ff, ee)
        periods = bls.autoperiod(DURATIONS, minimum_period=PMIN, maximum_period=PMAX,
                                 minimum_n_transit=2, frequency_factor=1.0)
        res = bls.power(periods, DURATIONS, objective="snr")
        p = np.asarray(res.power)
        flat = p - median_filter(p, size=1001, mode="nearest")   # remove the slow rise of the periodogram
        j = int(np.argmax(flat))
        sde = (flat[j] - flat.mean()) / flat.std()
        P, T0, D = res.period[j], res.transit_time[j], res.duration[j]
        st = bls.compute_stats(P, D, T0)
        depth, derr = st["depth"]
        odd, even = st["depth_odd"], st["depth_even"]
        oe = abs(odd[0] - even[0]) / np.hypot(odd[1], even[1])
        ntr = int(np.sum(st["per_transit_count"] > 0))
        cand = dict(signal=i, period=P, t0=T0, duration=D, depth=depth,
                    snr=depth / derr if derr > 0 else 0.0, sde=sde, n_transits=ntr,
                    odd_even_sigma=oe, noise_10min=sig)
        out.append(cand)
        if stop_below and not (sde >= sde_min and cand["snr"] >= snr_min):
            break   # nothing significant left
        mask &= ~bls.transit_mask(tb, P, 1.5 * D, T0)
    return out


def run_file(path, sde_min=SDE_MIN, snr_min=SNR_MIN):
    try:
        t, f, e = load_lc(path)
        t, f = detrend(t, f)
        return [dict(file=path, **c) for c in search(t, f, sde_min=sde_min, snr_min=snr_min)]
    except Exception as err:
        return [dict(file=path, error=repr(err))]
