"""Turn a detrended light curve + a candidate (period, epoch, duration) into the "histogram" that the
judges read: NB bins, several channels, like the multi-channel histograms of the bump hunt.

Shape channels (in units of the measured transit depth, so a planet of any depth gives the same picture):
  0 local     : the folded dip, from -2.5 to +2.5 durations around mid-transit (U or V shape)
  1 secondary : the same window half an orbit later (a binary star often shows a second eclipse there)
  2 odd       : local view with odd-numbered transits only
  3 even      : local view with even-numbered transits only (binary seen at half its period: depths differ)
  4 global    : the whole orbit (other dips, stellar variability)
  5 mask      : 1 for every bin (the judges were trained with a mask channel)
Numbers repeated over all bins (the networks see them in every bin):
  6 depth      : log10 of the depth (very deep = binary star)
  7 snr        : log10 of the signal-to-noise ratio
  8 rstar      : log10 of the star radius (with the depth: radius of the companion)
  9 dur_ratio  : log10(measured duration / duration expected for a planet with this period around this star)
 10 tmag       : TESS magnitude (fainter star = more likely blended with a neighbour)
Extra channels for the families that, in the bump hunt, read the data relative to a background:
 11 local view in units of the noise per bin (significance of each bin)   [J2/J4 "gp" analogue]
 12 global view in units of the noise per bin                              [J2/J4 "gp" analogue]
 13 local view minus a parabola fitted outside the dip, in noise units      [J3/J6 "poly" analogue]
 14 the fitted parabola, in units of the depth                             [J3/J6 "poly" analogue]
"""
import numpy as np
from transit_model import a_over_rstar, duration as planet_duration

NB = 128
N_CHANNELS_ALL = 15
CHANNELS = {"raw": list(range(11)), "gp": list(range(11)) + [11, 12], "poly": list(range(11)) + [13, 14]}


def _binned(x, y, lo, hi, nb=NB):
    """Median per bin, empty bins filled by interpolation; also returns counts per bin."""
    edges = np.linspace(lo, hi, nb + 1)
    k = np.digitize(x, edges) - 1
    ok = (k >= 0) & (k < nb)
    k, yy = k[ok], y[ok]
    order = np.argsort(k, kind="stable")
    k, yy = k[order], yy[order]
    counts = np.bincount(k, minlength=nb)
    med = np.full(nb, np.nan)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    for i in np.nonzero(counts)[0]:
        med[i] = np.median(yy[starts[i]:starts[i] + counts[i]])
    good = np.isfinite(med)
    if good.sum() >= 2:
        med = np.interp(np.arange(nb), np.nonzero(good)[0], med[good])
    else:
        med = np.where(good, med, 1.0)
    return med, counts


def make_views(t, f, period, t0, dur, rstar=1.0, tmag=10.0):
    """Returns (x[15, NB], in_transit_bins[NB] bool, info dict)."""
    rstar = rstar if (rstar is not None and np.isfinite(rstar) and rstar > 0) else 1.0
    tmag = tmag if (tmag is not None and np.isfinite(tmag)) else 10.0
    phase = ((t - t0) / period + 0.5) % 1.0 - 0.5            # 0 at mid-transit
    x = phase * period                                        # days from mid-transit
    W = min(2.5 * dur, 0.25 * period)
    intr = np.abs(x) < 0.5 * dur
    out_win = np.abs(x) > W
    base = f[out_win] if out_win.sum() > 50 else f
    sigma = 1.4826 * np.median(np.abs(base - np.median(base)))
    sigma = max(sigma, 1e-6)
    core = np.abs(x) < 0.25 * dur
    depth = 1 - np.median(f[core]) if core.sum() >= 3 else 1 - np.median(f[intr]) if intr.sum() >= 3 else 0.0
    n_in = max(int(intr.sum()), 1)
    snr = depth / sigma * np.sqrt(n_in)
    d_norm = max(depth, 3 * sigma / np.sqrt(n_in), 1e-5)     # avoid dividing by ~0 for pure-noise candidates

    local, c_loc = _binned(x, f, -W, W)
    ph2 = ((t - t0) / period) % 1.0 - 0.5                     # 0 at phase 0.5
    second, _ = _binned(ph2 * period, f, -W, W)
    epoch = np.round((t - t0) / period).astype(int)
    odd, _ = _binned(x[epoch % 2 == 1], f[epoch % 2 == 1], -W, W)
    even, _ = _binned(x[epoch % 2 == 0], f[epoch % 2 == 0], -W, W)
    glob, c_glob = _binned(x, f, -0.5 * period, 0.5 * period)

    X = np.zeros((N_CHANNELS_ALL, NB), np.float32)
    for i, v in enumerate([local, second, odd, even, glob]):
        X[i] = np.clip((v - 1) / d_norm, -5, 5)
    X[5] = 1.0
    exp_dur = planet_duration(period, a_over_rstar(period, rstar), np.sqrt(max(depth, 1e-6)), 0.0)
    X[6] = (np.log10(max(depth, 1e-6)) + 3) / 1.5
    X[7] = np.log10(max(snr, 0.1)) - 1
    X[8] = 2 * np.log10(rstar)
    X[9] = 2 * np.log10(max(dur, 1e-3) / max(exp_dur, 1e-3))
    X[10] = (tmag - 10) / 3
    s_loc = sigma / np.sqrt(np.maximum(c_loc, 1))
    s_glob = sigma / np.sqrt(np.maximum(c_glob, 1))
    X[11] = np.clip((local - 1) / s_loc, -50, 50) / 10
    X[12] = np.clip((glob - 1) / s_glob, -50, 50) / 10
    xc = np.linspace(-W, W, NB + 1)
    xc = 0.5 * (xc[1:] + xc[:-1])
    outside = np.abs(xc) > dur
    if outside.sum() >= 6:
        coef = np.polyfit(xc[outside] / W, local[outside], 2)
        par = np.polyval(coef, xc / W)
    else:
        par = np.ones(NB)
    X[13] = np.clip((local - par) / s_loc, -50, 50) / 10
    X[14] = np.clip((par - 1) / d_norm, -5, 5)
    in_bins = np.abs(xc) < 0.5 * dur
    return X, in_bins, dict(depth=depth, snr=snr, sigma=sigma, n_in=n_in, exp_duration=exp_dur)
