"""Hand checks for the last survivors of the vetting (level 4).

These are the tests that were run by hand on the 7 survivors on 15 Dec 2026; they catch three
false-positive types that vet_candidates.py let through:
  * dips that sit at the edges of data segments (ramps after gaps, instrumental),
  * a period that does not continue into the neighbouring sector (the strict version of
    "seen again": predicted transit times, not a +-1 % period window),
  * pulsating stars, where a fold at a multiple of the pulsation period looks like a dip.

Usage:
  python hand_check.py TIC SECTOR PERIOD T0 DURATION_H DEPTH_PPM [--folder DIR] [--joint s0107,s0108]
Prints: single-event list per sector (with distance to segment edges and momentum dumps), depth at
the predicted times in every sector within 80 days, optional joint BLS across sectors, and the
strongest Lomb-Scargle periods.
"""
import argparse, glob, os
import numpy as np
from astropy.io import fits
from astropy.timeseries import BoxLeastSquares, LombScargle

import tess_s3
import transit_search as ts


def sector_of(path):
    return path.split("-")[1]


def prepare(path):
    with fits.open(path, memmap=False) as h:
        d = h[1].data
        dumps = d["TIME"][(d["QUALITY"] & 32) > 0]          # reaction-wheel momentum dumps
    t, f, _ = ts.load_lc(path)
    t, f = ts.detrend(t, f)
    tb, fb, _ = ts.bin_lc(t, f)
    sig = 1.4826 * np.median(np.abs(fb - np.median(fb)))
    g = np.where(np.diff(tb) > 0.25)[0]
    edges = np.concatenate([[tb[0], tb[-1]], tb[g], tb[g + 1]])
    return tb, fb, sig, edges, dumps


def box(tb, fb, sig, c, dur):
    m = np.abs(tb - c) < dur / 2
    if m.sum() < 0.6 * dur * 144:
        return np.nan, np.nan, int(m.sum())
    d = 1 - fb[m].mean()
    return d, d / sig * np.sqrt(m.sum()), int(m.sum())


def single_events(tb, fb, sig, edges, dumps, dur, n_max=4, snr_min=4.5):
    centres = np.arange(tb[0] + dur / 2, tb[-1] - dur / 2, 1 / 48)
    snr = np.array([box(tb, fb, sig, c, dur)[1] for c in centres])
    snr = np.nan_to_num(snr)
    ev = []
    for i in np.argsort(-snr):
        if snr[i] < snr_min or len(ev) >= n_max:
            break
        if all(abs(centres[i] - e[0]) > dur for e in ev):
            ev.append((centres[i], snr[i], box(tb, fb, sig, centres[i], dur)[0],
                       np.min(np.abs(edges - centres[i])),
                       np.min(np.abs(dumps - centres[i])) if len(dumps) else np.nan))
    return ev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tic", type=int); ap.add_argument("sector", type=int)
    ap.add_argument("period", type=float); ap.add_argument("t0", type=float)
    ap.add_argument("duration_h", type=float); ap.add_argument("depth_ppm", type=float)
    ap.add_argument("--folder", default="data/hand_check")
    ap.add_argument("--joint", default="", help="comma list of sectors (e.g. s0107,s0108) for a joint BLS")
    a = ap.parse_args()
    P, T0, dur, depth = a.period, a.t0, a.duration_h / 24, a.depth_ppm * 1e-6
    folder = os.path.join(a.folder, f"TIC{a.tic}")
    keys = []
    for s in range(1, 110):
        keys += [k for k in tess_s3.list_keys(tess_s3.star_prefix(a.tic, s)) if k.endswith("-s_lc.fits")]
    paths = [p for p in tess_s3.download(keys, folder) if p]
    data = {sector_of(p): prepare(p) for p in sorted(paths)}
    home = f"s{a.sector:04d}"

    print("1) strongest single dips of the candidate duration, per sector")
    for sec, (tb, fb, sig, edges, dumps) in data.items():
        print(f"  {sec}: {tb[0]:.1f}-{tb[-1]:.1f} BTJD, rms {sig * 1e6:.0f} ppm per 10 min")
        for c, snr, d, de, dd in single_events(tb, fb, sig, edges, dumps, dur):
            flag = "  <- at a segment edge" if de < 0.25 else ""
            print(f"     t={c:.3f}  SNR {snr:.1f}  depth {d * 1e6:.0f} ppm  edge {de:.2f} d  dump {dd:.2f} d{flag}")

    print("2) depth at the predicted transit times (sectors within 80 days of the discovery sector)")
    t_home = data[home][0].mean() if home in data else T0
    for sec, (tb, fb, sig, edges, dumps) in data.items():
        if abs(tb.mean() - t_home) > 80:
            continue
        for n in range(int(np.ceil((tb[0] - T0) / P)), int(np.floor((tb[-1] - T0) / P)) + 1):
            c = T0 + n * P
            d, snr, npts = box(tb, fb, sig, c, dur)
            exp = depth / sig * np.sqrt(max(npts, 1))
            txt = "no data" if not np.isfinite(d) else f"depth {d * 1e6:.0f} ppm, SNR {snr:.1f} (expected {exp:.1f})"
            print(f"  {sec} t={c:.2f}: {txt}, edge {np.min(np.abs(edges - c)):.2f} d")

    if a.joint:
        secs = a.joint.split(",")
        t = np.concatenate([data[s][0] for s in secs]); f = np.concatenate([data[s][1] for s in secs])
        e = np.concatenate([np.full_like(data[s][0], data[s][2]) for s in secs])
        lab = np.concatenate([np.full(len(data[s][0]), s) for s in secs])
        r = BoxLeastSquares(t, f, e).power(np.linspace(P * 0.996, P * 1.004, 4000),
                                            np.array([0.7, 1.0, 1.4]) * dur, objective="snr")
        j = int(np.argmax(r.power))
        Pj, Tj, Dj = r.period[j], r.transit_time[j], r.duration[j]
        print(f"3) joint BLS {a.joint}: P={Pj:.5f}, duration {Dj * 24:.2f} h, SNR {r.power[j]:.1f}")
        intr = np.abs((((t - Tj) / Pj + 0.5) % 1 - 0.5) * Pj) < Dj / 2
        for s in secs:
            m = lab == s
            dd = np.median(f[m & ~intr]) - f[m & intr].mean()
            print(f"   {s}: depth {dd * 1e6:.0f} +- {data[s][2] / np.sqrt(max((m & intr).sum(), 1)) * 1e6:.0f} ppm")

    print("4) Lomb-Scargle on the detrended curve (pulsations shorter than ~1 d): 5 separate peaks per sector")
    for sec, (tb, fb, sig, edges, dumps) in data.items():
        fr, pw = LombScargle(tb, fb).autopower(minimum_frequency=1 / 15, maximum_frequency=48, samples_per_peak=10)
        top = []
        for i in np.argsort(-pw):
            if all(abs(1 / fr[i] - q) / q > 0.1 for q in top):
                top.append(1 / fr[i])
            if len(top) == 5:
                break
        print(f"  {sec}: " + ", ".join(f"{q:.4f} d" for q in top) + f"   (candidate P / best = {P / top[0]:.2f})")


if __name__ == "__main__":
    main()
