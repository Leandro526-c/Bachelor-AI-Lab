"""Level 3, step 3 (level 4 of the plan): detailed checks of the NEW candidates that pass the jury.
For each one, numbers that astronomers use to reject impostors, and a one-page "vetting sheet" (PNG):
  1. implied radius of the companion (depth x star radius): above ~25 Earth radii (2.2 Jupiter) it is a star;
  2. odd/even depth difference and secondary eclipse at phase 0.5, in sigma (binary star);
  3. centroid shift: does the light centre move during the dip? (MOM_CENTR1/2 columns of the light curve).
     If yes, the dip probably comes from a neighbouring star on the same pixels (blended binary);
  4. crowding: CROWDSAP = fraction of the light in the aperture that comes from the target;
  5. other sectors: is the same period seen again, with a similar depth, in the other sectors where the
     star was observed? (a real planet must be; an instrumental artefact usually is not);
  6. SPOC Data Validation files in any sector (already found by the NASA pipeline);
  7. known eclipsing binary (TESS EB catalogue, Prsa et al. 2022, VizieR J/ApJS/258/16), if VizieR answers.
  8. variability (added after level 4): Lomb-Scargle of the light curve with the transits masked; if the
     candidate period is 1-6 times one of the 5 main variability periods (or half of one), the "dip" is
     probably the star pulsating or a contact binary (TIC 166870522 in level 4); a strong brightening at
     phase 0.5 (< -5 sigma) also marks a variable star (a planet cannot brighten its star there);
  9. similar "secondary": if the eclipse at phase 0.5 has 0.5-2 times the depth of the transit, the true period
     may be half the BLS period (TOI-2431 b was found at twice its period): the checks are redone at P/2, where
     a binary with unequal eclipses then fails the odd/even test.
 10. dips only every k-th orbit (added after the USP hunt): the depth is measured separately for the transits
     of each class j = 0..k-1 of the epoch number modulo k (k = 3..6). If one class carries the dip and the
     others not (difference > 5 sigma, others < 30 % of it), the true period is k x the BLS period: an
     eclipsing binary seen at a sub-multiple of its period (TIC 178284729 and 120490636 in sector 107, true
     periods 2.236 d and 2.539 d, found by the USP search at 1/5 of them). Odd/even (k = 2) is check 2.
Corrections of 16 Dec (audit on 173 confirmed planets kept by the jury in sectors 107-109, of which the old rules
rejected 61): (a) red noise: the depth errors used by checks 2, 9 and 10 are scaled by a factor measured on the light
curve itself (spread of box depths at random times, transits masked) instead of assuming white noise; (b) centroid:
a significant shift is no longer enough, the implied position of the dimming source, shift / (depth x CROWDSAP), must be
more than 1 pixel (21 arcsec) from the light centre, since for a deep transit on the target a tiny shift is
significant; (c) secondary: rejected only if also > 10 % of the transit depth (a hot planet can show a small secondary);
(d) odd/even: rejected only if also > 20 % of the depth; (e) when one parity (check 2) or one class modulo k (check 10)
carries the whole dip, the checks are redone at 2x or kx the period instead of rejecting (two confirmed planets were
found at half their period).
A simple, explicit verdict is derived from these numbers; the sheet is what a human must look at.
With --usp: settings of the ultra-short-period search (usp_search.py) for the other-sector search.
Usage: python vet_candidates.py --sector 109 --folder data/hunt --results results_hunt --top 30 [--usp]
"""
import argparse, os, re, sys, urllib.request, urllib.parse
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from astropy.io import fits
from astropy.timeseries import BoxLeastSquares, LombScargle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tess_s3
import transit_search as ts
import usp_search as us

R_EARTH_PER_RSUN = 109.1
G_SI, MSUN_KG, RSUN_M = 6.674e-11, 1.989e30, 6.957e8


def generous_mass(rstar, logg=np.nan):
    """Stellar mass on the high side (a higher mass puts the orbit further out, so the physical test below can only
    err towards keeping a signal): 1.5 x the mass from log g when the TIC has it, else 1.5 R + 0.3 (dwarfs) or
    2.5 Msun (evolved stars, R > 1.5 Rsun)."""
    if np.isfinite(logg) and np.isfinite(rstar):
        m = 10 ** logg * 1e-2 * (rstar * RSUN_M) ** 2 / G_SI / MSUN_KG
        return float(np.clip(1.5 * m, 0.1, 3.0))
    if np.isfinite(rstar):
        return 2.5 if rstar > 1.5 else 1.5 * rstar + 0.3
    return 2.5


def a_over_rstar_generous(P, rstar, logg=np.nan):
    """Orbit size in stellar radii for the generous mass; nan without a star radius. Below 1.5 the companion would
    orbit at or inside the stellar surface (Roche limit), so the signal cannot be a transiting planet. Added 16 Dec:
    TIC 178946294 (63 ppm at P = 0.49 d on a 2.7 Rsun star, a/R* ~ 1) passed every other check."""
    try:
        rstar = float(rstar)
    except (TypeError, ValueError):
        return np.nan
    if not np.isfinite(rstar) or rstar <= 0:
        return np.nan
    a = (G_SI * generous_mass(rstar, logg) * MSUN_KG * (P * 86400) ** 2 / (4 * np.pi ** 2)) ** (1 / 3)
    return float(a / (rstar * RSUN_M))
MODE = dict(window=ts.WINDOW, bin_min=ts.BIN_MIN, dur_max=0.24, centroid_max=3.0)     # changed by --usp


def variability(t, fd, P, t0, dur, n_peaks=5):
    """Variability with the transits masked: the n_peaks strongest separate Lomb-Scargle periods. Returns
    (period, semi-amplitude, ratio candidate/variability) for the first of them whose period, times 0.5-6,
    equals the candidate period (within 0.5 %); else the strongest peak with ratio None."""
    x = (((t - t0) / P + 0.5) % 1 - 0.5) * P
    m = np.abs(x) > 0.75 * dur
    tt, ff = t[m], fd[m]
    if len(tt) < 200:
        return np.nan, np.nan, None
    ls = LombScargle(tt, ff)
    fr, pw = ls.autopower(minimum_frequency=1 / 15, maximum_frequency=72, samples_per_peak=10)
    peaks = []
    for j in np.argsort(-pw):
        if all(abs(fr[j] / fr[i] - 1) > 0.02 for i in peaks):
            peaks.append(j)
        if len(peaks) == n_peaks:
            break
    grid = np.linspace(0, 1, 200)
    best = None
    for j in peaks:
        pv = 1 / fr[j]
        mod = ls.model(tt.min() + grid * pv, fr[j])
        amp = float((mod.max() - mod.min()) / 2)
        if best is None:
            best = (float(pv), amp, None)
        for k in (0.5, 1, 2, 3, 4, 5, 6):
            if abs(P / (k * pv) - 1) < 0.005:
                return float(pv), amp, k
    return best


def load_full(path):
    with fits.open(path, memmap=False) as h:
        d = h[1].data
        crowd, flfr = h[1].header.get("CROWDSAP"), h[1].header.get("FLFRCSAP")
        ok = (d["QUALITY"] == 0) & np.isfinite(d["TIME"]) & np.isfinite(d["PDCSAP_FLUX"]) \
            & np.isfinite(d["MOM_CENTR1"]) & np.isfinite(d["MOM_CENTR2"])
        t = d["TIME"][ok].astype(float)
        f = d["PDCSAP_FLUX"][ok].astype(float); f /= np.median(f)
        cx, cy = d["MOM_CENTR1"][ok].astype(float), d["MOM_CENTR2"][ok].astype(float)
    return t, f, cx, cy, crowd, flfr


def running_median(t, y, window=1.0):
    s = pd.Series(y, index=pd.to_timedelta(t - t[0], unit="D"))
    return s.rolling(f"{int(window * 1440)}min", center=True, min_periods=10).median().values


def depth_and_error(f, sel, ref, beta=1.0):
    """Box depth and its error; beta >= 1 scales the white-noise error for red noise (see red_noise_factor)."""
    if sel.sum() < 3 or ref.sum() < 10:
        return np.nan, np.nan
    d = np.median(f[ref]) - np.mean(f[sel])
    e = beta * 1.4826 * np.median(np.abs(f[ref] - np.median(f[ref]))) / np.sqrt(sel.sum())
    return d, e


def red_noise_factor(t, fd, P, t0, dur, n=400, seed=0):
    """Ratio of the real scatter of single box depths (same width as the in-transit window, at random times away
    from the transits and from phase 0.5) to their white-noise error; at least 1. Added 16 Dec: the odd/even and
    secondary tests used white-noise errors and rejected shallow real planets (TOI-431 b) and deep ones alike."""
    if len(t) < 2 or t[-1] - t[0] <= 6 * dur:      # masked sector with almost nothing left (4 stars stopped here)
        return 1.0
    rng = np.random.default_rng(seed)
    ph = ((t - t0) / P) % 1
    away = lambda tc: min(abs(((tc - t0) / P) % 1 - q) for q in (0, 0.5, 1)) * P > 1.5 * dur
    deps, errs = [], []
    for tc in rng.uniform(t[0] + 3 * dur, t[-1] - 3 * dur, n):
        if not away(tc):
            continue
        sel = np.abs(t - tc) < 0.4 * dur
        ref = (np.abs(t - tc) > 0.75 * dur) & (np.abs(t - tc) < 3 * dur)
        if sel.sum() >= 5 and ref.sum() >= 20:
            d, e = depth_and_error(fd, sel, ref)
            deps.append(d); errs.append(e)
    if len(deps) < 30:
        return 1.0
    deps = np.array(deps)
    return float(max(1.0, 1.4826 * np.median(np.abs(deps - np.median(deps))) / np.median(errs)))


def checks(path, P, t0, dur):
    t, f, cx, cy, crowd, flfr = load_full(path)
    trend = running_median(t, f)
    fd = f / trend
    cxd, cyd = cx - running_median(t, cx), cy - running_median(t, cy)
    x = (((t - t0) / P + 0.5) % 1 - 0.5) * P
    intr = np.abs(x) < 0.4 * dur
    near = (np.abs(x) > 0.75 * dur) & (np.abs(x) < 3 * dur)
    ep = np.round((t - t0) / P).astype(int)
    out = {}
    beta = red_noise_factor(t, fd, P, t0, dur)
    out["red_noise_factor"] = beta
    out["depth"], out["depth_err"] = depth_and_error(fd, intr, near, beta)
    d_odd, e_odd = depth_and_error(fd, intr & (ep % 2 == 1), near, beta)
    d_even, e_even = depth_and_error(fd, intr & (ep % 2 == 0), near, beta)
    out["depth_odd"], out["depth_even"] = d_odd, d_even
    out["odd_even_sigma"] = abs(d_odd - d_even) / np.hypot(e_odd, e_even)
    out["odd_even_frac"] = abs(d_odd - d_even) / out["depth"] if out["depth"] > 0 else np.nan
    x2 = (((t - t0) / P) % 1 - 0.5) * P
    sec, near2 = np.abs(x2) < 0.4 * dur, (np.abs(x2) > 0.75 * dur) & (np.abs(x2) < 3 * dur)
    d2, e2 = depth_and_error(fd, sec, near2, beta)
    out["secondary_depth"], out["secondary_sigma"] = d2, d2 / e2 if e2 > 0 else np.nan
    out["secondary_frac"] = d2 / out["depth"] if out["depth"] > 0 else np.nan
    sx = 1.4826 * np.median(np.abs(cxd[near] - np.median(cxd[near]))) / np.sqrt(max(intr.sum(), 1))
    sy = 1.4826 * np.median(np.abs(cyd[near] - np.median(cyd[near]))) / np.sqrt(max(intr.sum(), 1))
    dx, dy = np.mean(cxd[intr]) - np.median(cxd[near]), np.mean(cyd[intr]) - np.median(cyd[near])
    out["centroid_shift_pix"] = float(np.hypot(dx, dy))
    out["centroid_sigma"] = float(np.hypot(dx / sx, dy / sy)) if sx > 0 and sy > 0 else np.nan
    out["crowdsap"], out["flfrcsap"] = crowd, flfr
    # implied distance (pixels) between the light centre and the source of the dimming: a dip of depth D on a source
    # at offset r moves the centre by about D x r (D measured on the aperture light, i.e. PDCSAP depth x CROWDSAP)
    dap = out["depth"] * (crowd if crowd else 1.0)
    out["source_offset_pix"] = out["centroid_shift_pix"] / dap if dap > 0 else np.nan
    out["n_transits"] = int(len(np.unique(ep[intr])))
    out["var_period"], out["var_amplitude"], out["var_ratio"] = variability(t, fd, P, t0, dur)
    out["every_k"], out["every_k_sigma"], out["every_k_class"] = every_kth(fd, intr, near, ep, beta=beta)
    return out, (t, fd, x, x2, ep, cxd, cyd, intr)


def every_kth(fd, intr, near, ep, ks=(3, 4, 5, 6), min_epochs=2, beta=1.0):
    """Check 10: is the dip carried by only one class of epochs modulo k? Returns (k, sigma, class j) of the
    strongest such pattern, or (None, nan, None). Needs at least min_epochs transits in every class."""
    best = (None, np.nan, None)
    for k in ks:
        cls = []
        for j in range(k):
            sel = intr & (ep % k == j)
            if len(np.unique(ep[sel])) < min_epochs:
                break
            cls.append(depth_and_error(fd, sel, near, beta))
        else:
            d = np.array(cls)
            if not np.all(np.isfinite(d)):
                continue
            j = int(np.argmax(d[:, 0]))
            rest = np.delete(np.arange(k), j)
            w = 1 / d[rest, 1] ** 2
            d_rest, e_rest = np.sum(w * d[rest, 0]) / np.sum(w), 1 / np.sqrt(np.sum(w))
            sig = (d[j, 0] - d_rest) / np.hypot(d[j, 1], e_rest)
            if d[j, 0] > 0 and d_rest < 0.3 * d[j, 0] and (best[0] is None or sig > best[1]):
                best = (k, float(sig), j)
    return best


def spoc_periods(xml_key):
    """Orbital periods of all signals ("planets") that the SPOC Data Validation report lists for this star."""
    try:
        x = urllib.request.urlopen(tess_s3.BASE + xml_key, timeout=60).read().decode(errors="ignore")
    except Exception:
        return []
    out = []
    for m in re.finditer(r'<dv:planetResults[^>]*planetNumber="(\d+)">(.*?)</dv:planetResults>', x, re.S):
        r = re.search(r'name="orbitalPeriodDays"[^>]*value="([^"]+)"', m.group(2))
        if r:
            out.append(float(r.group(1)))
    return out


def other_sectors(tic, sector, P, dur, depth, folder, max_sectors=4):
    """Look for the same period in other sectors. Returns (list of dicts, has_dv_any, SPOC periods)."""
    found, has_dv, dv_periods = [], False, set()
    for s in range(1, 110):
        keys = tess_s3.list_keys(tess_s3.star_prefix(tic, s), suffix="")
        if any(k.endswith("_dvt.fits") for k in keys):
            has_dv = True
        for k in keys:
            if k.endswith("_dvr.xml"):
                dv_periods.update(round(p, 4) for p in spoc_periods(k))
        if s == sector:
            continue
        lc = [k for k in keys if k.endswith("-s_lc.fits")]
        if lc and len(found) < max_sectors:
            p = tess_s3.download(lc[:1], folder)[0]
            if p is None:
                continue
            t, f, _ = ts.load_lc(p)
            t, f = ts.detrend(t, f, window=MODE["window"])
            tb, fb, _ = ts.bin_lc(t, f, MODE["bin_min"])
            sig = 1.4826 * np.median(np.abs(fb - np.median(fb)))
            bls = BoxLeastSquares(tb, fb, np.full_like(fb, sig))
            periods = np.linspace(0.99 * P, 1.01 * P, 400)
            durs = np.clip(np.array([0.7, 1.0, 1.4]) * dur, 0.02, 0.9 * periods.min())
            r = bls.power(periods, durs, objective="snr")
            j = int(np.argmax(r.power))
            st = bls.compute_stats(r.period[j], r.duration[j], r.transit_time[j])
            dep, de = st["depth"]
            n_in = dur * 1440 / MODE["bin_min"] * (tb[-1] - tb[0]) / P   # expected binned points in transit
            found.append(dict(sector=s, period=float(r.period[j]), depth=float(dep), snr=float(dep / de) if de > 0 else 0.0,
                              expected_snr=float(depth / sig * np.sqrt(max(n_in, 1)))))
    return found, has_dv, sorted(dv_periods)


def known_eb(tic):
    try:
        url = "https://vizier.cds.unistra.fr/viz-bin/asu-tsv?" + urllib.parse.urlencode(
            {"-source": "J/ApJS/258/16", "TIC": str(int(tic)), "-out.max": "5"})
        txt = urllib.request.urlopen(url, timeout=30).read().decode(errors="ignore")
        rows = [l for l in txt.splitlines() if l and not l.startswith("#") and str(int(tic)) in l]
        return "yes" if rows else "no"
    except Exception:
        return "unknown"


def sheet(fn, r, ck, arrays, others):
    t, fd, x, x2, ep, cxd, cyd, intr = arrays
    P, dur = r.period, r.duration
    fig, axs = plt.subplots(2, 3, figsize=(15, 8))
    w = np.abs(x) < 3 * dur
    ax = axs[0, 0]
    ax.plot(x[w] * 24, (fd[w] - 1) * 1e3, ".", ms=1.5, c="0.6")
    for par, c, lab in ((1, "C0", "odd"), (0, "C3", "even")):
        s = w & (ep % 2 == par)
        b = np.linspace(-3 * dur, 3 * dur, 41); k = np.digitize(x[s], b)
        m = [np.median(fd[s][k == i]) if np.sum(k == i) > 3 else np.nan for i in range(1, len(b))]
        ax.plot(0.5 * (b[1:] + b[:-1]) * 24, (np.array(m) - 1) * 1e3, "-", c=c, label=lab)
    ax.set_title("folded dip (odd / even)"); ax.set_xlabel("hours"); ax.set_ylabel("ppt"); ax.legend(frameon=False)
    ax = axs[0, 1]
    w2 = np.abs(x2) < 3 * dur
    ax.plot(x2[w2] * 24, (fd[w2] - 1) * 1e3, ".", ms=1.5, c="0.6")
    ax.set_title(f"phase 0.5: secondary {ck['secondary_sigma']:.1f} sigma"); ax.set_xlabel("hours")
    ax = axs[0, 2]
    ax.plot(x / P, (fd - 1) * 1e3, ".", ms=1, c="0.5"); ax.set_title("whole orbit"); ax.set_xlabel("phase")
    ax = axs[1, 0]
    ax.plot(t, (fd - 1) * 1e3, ".", ms=1, c="0.5"); ax.plot(t[intr], (fd[intr] - 1) * 1e3, ".", ms=2, c="C3")
    ax.set_title("light curve, in-transit points in red"); ax.set_xlabel("BTJD")
    ax = axs[1, 1]
    ax.plot(cxd[~intr] * 1e3, cyd[~intr] * 1e3, ".", ms=1, c="0.7", label="out of transit")
    ax.plot(cxd[intr] * 1e3, cyd[intr] * 1e3, ".", ms=2, c="C3", label="in transit")
    ax.set_title(f"centroid (millipixel): shift {ck['centroid_sigma']:.1f} sigma"); ax.legend(frameon=False, fontsize=8)
    ax = axs[1, 2]; ax.axis("off")
    txt = [f"TIC {r.tic}   sector {r.sector}", f"P = {P:.5f} d, T0 = {r.t0:.4f} BTJD, duration {dur * 24:.2f} h",
           f"depth {ck['depth'] * 1e6:.0f} +- {ck['depth_err'] * 1e6:.0f} ppm, {ck['n_transits']} transits",
           f"jury probability {r.meta:.3f}, BLS SDE {r.sde:.1f}, period x{r.get('period_factor', 1):g} of the BLS one", f"R* = {r.rstar:.2f} Rsun -> Rp = {r.rp_check:.1f} Earth radii",
           f"Tmag {r.tmag:.2f}, CROWDSAP {ck['crowdsap']}, red-noise factor {ck['red_noise_factor']:.2f}",
           f"odd/even {ck['odd_even_sigma']:.1f} sigma ({100 * ck['odd_even_frac']:.0f} % of depth), dimming source {ck['source_offset_pix']:.2f} px from light centre",
           f"SPOC TCE periods (any sector): {r.spoc_periods or 'none'}", f"known EB (Prsa+2022): {r.known_eb}", "other sectors:"]
    txt += [f"  s{o['sector']}: P {o['period']:.4f}, depth {o['depth'] * 1e6:.0f} ppm, SNR {o['snr']:.1f} (expected {o['expected_snr']:.1f})" for o in others] or ["  none with 2-min data"]
    txt += [f"VERDICT: {r.verdict}"]
    ax.text(0, 1, "\n".join(txt), va="top", family="monospace", fontsize=9)
    fig.tight_layout(); fig.savefig(fn, dpi=110); plt.close(fig)


def verdict(ck, rp, others, r):
    """Rejection reasons first, then warnings. Returns (verdict, list of warnings)."""
    if not (ck["depth"] > 0) or ck["n_transits"] < 1:
        return "rejected: no dip at the given ephemeris", []
    a_r = a_over_rstar_generous(r.period, r.get("rstar", np.nan))
    if np.isfinite(a_r) and a_r < 1.5:
        return f"rejected: orbit at or inside the star (a/R* = {a_r:.2f} even for a generous stellar mass)", []
    if rp > 25 or (ck["secondary_sigma"] > 3 and ck["secondary_frac"] > 0.10) \
            or (ck["odd_even_sigma"] > 3 and ck["odd_even_frac"] > 0.20):
        return "rejected: binary star (size, secondary eclipse or odd/even)", []
    if ck.get("every_k") is not None and ck["every_k_sigma"] > 5:
        return (f"rejected: dip only every {ck['every_k']}th orbit ({ck['every_k_sigma']:.0f} sigma): binary star at "
                f"{ck['every_k']} x the period, or beating stellar variability"), []
    if ck["centroid_sigma"] > MODE["centroid_max"] and ck["source_offset_pix"] > 1.0:
        return (f"rejected: probably a blended neighbour (centroid moves; dimming source "
                f"{ck['source_offset_pix']:.1f} px from the light centre)"), []
    if ck["secondary_sigma"] < -5:
        return "rejected: variable star (strong brightening half an orbit after the dip)", []
    if ck.get("var_ratio") is not None and ck["var_amplitude"] > 0.3 * ck["depth"]:
        return (f"rejected: variable star (period = {ck['var_ratio']:g} x the variability period "
                f"{ck['var_period']:.4f} d, amplitude {1e6 * ck['var_amplitude']:.0f} ppm)"), []
    seen = [o for o in others if o["snr"] >= 5 and 0.5 < o["depth"] / max(ck["depth"], 1e-9) < 2]
    missing = [o for o in others if o["expected_snr"] >= 7 and o not in seen]
    if missing and not seen:
        return "rejected: not seen again in other sectors where it should be (artefact?)", []
    too_strong = [o for o in others if np.isfinite(o["expected_snr"]) and o["snr"] > 3 * max(o["expected_snr"], 1) + 5]
    warn = []
    if ck["n_transits"] < 2:
        warn.append("single transit in this sector: period not measured")
    if too_strong:
        warn.append("other sectors show a much stronger signal than expected (another phenomenon?)")
    if r.duration >= MODE["dur_max"]:
        warn.append("duration at the edge of the search grid (stellar variability?)")
    if ck["crowdsap"] is not None and ck["crowdsap"] < 0.8:
        warn.append(f"only {100 * ck['crowdsap']:.0f} % of the aperture light is from the target (blend risk)")
    if ck["centroid_sigma"] > 3 and ck["source_offset_pix"] > 0.5:
        warn.append(f"centroid shift {ck['centroid_sigma']:.1f} sigma, source {ck['source_offset_pix']:.1f} px away (possible blend)")
    if not np.isfinite(r.rstar):
        warn.append("no star radius in the TIC (giant star or unreliable parameters)")
    host = ";".join(x for x in (str(r.get("toi_host_other_period", "") or ""), str(r.get("planet_host_other_period", "") or ""))
                    if x and x != "nan")
    if host and host != "nan":
        return (f"known star: already hosts {host} at another period; with {ck['n_transits']} transit(s) here, "
                "our period is probably a wrong pairing of the known transits (check by hand)"), warn
    if r.spoc_same:
        return "known to SPOC: the NASA pipeline found the same period (TCE, not a TOI yet)", warn
    if warn:
        return "weak candidate (" + "; ".join(warn) + ")", warn
    return "candidate (passes these checks)" + (f", seen again in {len(seen)} other sector(s)" if seen else ""), warn


def checks_with_period_fix(path, r):
    """Checks at the BLS period, then at a corrected period when the numbers say the BLS period is wrong:
    P/2 when the 'secondary' is as deep as the transit (two equal eclipses), 2P when one parity carries the dip
    (check 2), kP when one class of epochs modulo k carries it (check 10). Added 16 Dec for the last two: before,
    such signals were rejected as binaries, but the audit found confirmed planets (TOI-470 b, HD 15337 c, and
    several known planets in the USP track) detected at a fraction of their period. Returns (ck, arrays, r) with
    r.period, r.t0 updated and r.period_factor = new period / BLS period."""
    r = r.copy(); r["period_factor"] = 1.0
    ck, arrays = checks(path, r.period, r.t0, r.duration)
    if ck["secondary_sigma"] > 3 and 0.5 < ck["secondary_depth"] / max(ck["depth"], 1e-9) < 2:
        r["period"] = r.period / 2; r["period_factor"] = 0.5          # equal "eclipses": true period is P/2
        return (*checks(path, r.period, r.t0, r.duration), r)
    for _ in range(2):        # at most two corrections (e.g. x2 then x3 for a signal found at 1/6 of its period)
        k, j = None, 0
        if ck["odd_even_sigma"] > 3 and min(ck["depth_odd"], ck["depth_even"]) < 0.3 * max(ck["depth_odd"], ck["depth_even"]):
            k, j = 2, (1 if ck["depth_odd"] > ck["depth_even"] else 0)
        elif ck.get("every_k") is not None and ck["every_k_sigma"] > 5:
            k, j = int(ck["every_k"]), int(ck["every_k_class"])
        if not k:
            break
        r["t0"] = r.t0 + j * r.period; r["period"] = r.period * k; r["period_factor"] *= k
        ck, arrays = checks(path, r.period, r.t0, r.duration)
        # overshoot (e.g. k = 4 for a planet at 2x the BLS period): the transit then also sits at phase 0.5
        if ck["secondary_sigma"] > 3 and 0.5 < ck["secondary_depth"] / max(ck["depth"], 1e-9) < 2:
            r["period"] = r.period / 2; r["period_factor"] /= 2
            ck, arrays = checks(path, r.period, r.t0, r.duration)
            break
    return ck, arrays, r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sector", type=int, required=True)
    ap.add_argument("--folder", default="data/hunt")
    ap.add_argument("--results", default="results_hunt")
    ap.add_argument("--top", type=int, default=30)
    ap.add_argument("--include_known", action="store_true", help="also vet known TOIs (to check the checks)")
    ap.add_argument("--suffix", default="", help="suffix of the output csv (e.g. _all)")
    ap.add_argument("--usp", action="store_true", help="ultra-short-period candidates (usp_search settings)")
    a = ap.parse_args()
    if a.usp:
        # centroid limit 4 sigma for USPs: with dozens of transits per sector the centroid error is small, and
        # 3 of 19 confirmed USP planets show 3.5-5.7 sigma (TOI-431.02, 1442.01, 561.02) while most false
        # positives show more than 4 (notebook, USP step 1)
        MODE.update(window=us.WINDOW, bin_min=us.BIN_MIN, dur_max=0.9 * us.DURATIONS.max(), centroid_max=4.0)
    c = pd.read_csv(os.path.join(a.results, f"s{a.sector:04d}_candidates.csv"))
    sel = c[c.passes_jury & (c.new | a.include_known)].head(a.top)
    sdir = os.path.join(a.folder, f"s{a.sector:04d}")
    shdir = os.path.join(a.results, f"s{a.sector:04d}_sheets"); os.makedirs(shdir, exist_ok=True)
    rows = []
    for _, r in sel.iterrows():
        try:
            ck, arrays, r = checks_with_period_fix(os.path.join(sdir, "lc", r.lc_file), r)
            others, has_dv, dvp = other_sectors(r.tic, a.sector, r.period, r.duration, ck["depth"], os.path.join(a.folder, "other"))
            rp = np.sqrt(max(ck["depth"], 0)) * (r.rstar if np.isfinite(r.rstar) else 1.0) * R_EARTH_PER_RSUN
            r = r.copy()
            r["rp_check"], r["spoc_any"], r["known_eb"], r["sector"] = rp, has_dv, known_eb(r.tic), a.sector
            r["spoc_periods"] = ";".join(f"{p:.4f}" for p in dvp)
            r["spoc_same"] = any(any(abs(r.period / p - k) / k < 0.01 for k in (1, 0.5, 2, 1 / 3, 3)) for p in dvp if p > 0)
            r["verdict"], _ = verdict(ck, rp, others, r)
            sheet(os.path.join(shdir, f"TIC{r.tic}_P{r.period:.3f}.png"), r, ck, arrays, others)
            rows.append({**r.to_dict(), **{f"vet_{k}": v for k, v in ck.items()},
                         "other_sectors": "; ".join(f"s{o['sector']}:SNR{o['snr']:.1f}/exp{o['expected_snr']:.1f}" for o in others)})
            print(f"TIC {r.tic} P={r.period:.4f} d: {r['verdict']}", flush=True)
        except Exception as err:
            print(f"TIC {r.tic}: vetting failed ({err!r})", flush=True)
    out = os.path.join(a.results, f"s{a.sector:04d}_vetted{a.suffix}.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    print("written", out)


if __name__ == "__main__":
    main()
