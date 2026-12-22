"""Multi-sector ("stacked") transit search, judged by the jury on the stacked light curve and by the
"multiverse" meta-judge (the meta-judge's opinion on every sector, combined).

Why (16 Dec): the single-sector hunt of sectors 104-109 found no new candidate. In the 2-min stars, what is still
unclaimed is mostly too shallow to stand out in one sector, or too long-period to show two transits in one sector.
Leandro chose this plan on a decision card ("Multivers + secteurs cumulés"); the multiverse meta-judge is his idea.
This script looks at one star with ALL its SPOC 2-min sectors at once.

For one star:
  1. every sector is loaded and detrended on its own (running median over WINDOW days, flares clipped);
  2. search A, short periods (0.5-13.5 d, small planets): the BLS signal-to-noise of each sector is computed on one
     common period grid and the squares are added over sectors ("incoherent" stacking: the epoch is free in each
     sector, so gaps of years do not matter, and the S/N of a real planet grows like the square root of the
     number of sectors);
  3. search B, long periods (10 d to half the season): coherent BLS on each block of consecutive sectors (one
     observing season), so that a planet with a single transit per sector is still caught;
  4. each peak is linked across ALL sectors by a fine period scan around it: the true period must predict the
     transits of the other years; the best joint ephemeris is kept;
  5. strict tests at the joint ephemeris: depth in every sector and in every single transit (a planet has the same
     depth everywhere; an artefact is carried by one or two events, often at a segment edge or on a jump of the
     sky background), odd/even and secondary eclipse on the stacked data, physical check (orbit outside the star
     for a generous stellar mass), centroid shift in every sector;
  6. views for the judges (views.make_views): one for the stacked light curve and one per sector at the joint
     ephemeris; the scoring step (--score) runs the trained judges (models_vet/) on them: "stack_meta" is the
     meta-judge on the stacked view, "multiverse" the sum over sectors of the meta-judge log-odds.
The strongest linked signal is then masked and the search repeated (up to MAX_SIGNALS signals per star).
  7. search C, long periods (13.5-400 d), run last on the masked data (added 16 Dec after the validation on known
     planets: search B misses periods longer than half a season, and many stars have seasons of only 1-2
     sectors): single box-shaped dips are found in each sector, pairs of similar dips give the periods dt/n,
     periods contradicted by the data (no dip at a predicted transit) are excluded, and the best allowed period
     is refined with the epoch kept on the first dip. A pair alone can leave several allowed periods: the number
     is recorded (n_aliases_allowed, p_min_allowed, p_max_allowed).

Usage:
  python stack_search.py --make_targets --min_sectors 8                                      (star list, S3 listing)
  python stack_search.py --targets stack_targets.csv --out results_stack --threads 10 --hours 12   (search, CPU)
  python stack_search.py --score --out results_stack --models models_vet --level2 results_level2 --toi data/toi.csv
"""
import argparse, glob, json, os, shutil, sys, tempfile, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np, pandas as pd
from astropy.io import fits
from astropy.timeseries import BoxLeastSquares
from scipy.ndimage import median_filter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tess_s3, transit_search as ts, views, vet_candidates as vc

WINDOW = 1.25                     # days; detrending window (longest searched transits last ~8 h)
BIN_MIN = 10.0                    # minutes, binning before the BLS
A_PMIN, A_PMAX = 0.5, 13.5        # search A (incoherent, all sectors)
A_DURS = np.array([0.03, 0.05, 0.08, 0.12, 0.18, 0.25])
B_PMIN, B_PMAX = 10.0, 100.0      # search B (coherent, per season); upper end also limited to half the season
B_DURS = np.array([0.06, 0.09, 0.13, 0.18, 0.25, 0.33, 0.45])
SECTOR_BASELINE = 27.4            # days; fixes the common period grid of search A
MAX_SIGNALS = 4                   # A/B signals per star (multi-planet systems)
SNR_KEEP = 7.0                    # joint S/N below which the search of a star stops
N_LINK = 8                        # strongest A/B peaks linked across all sectors at each step
N_TRY = 3                         # linked peaks given the strict tests, best joint S/N first
C_DURS = np.array([0.08, 0.12, 0.18, 0.26, 0.36])   # search C: widths of the single-event box (days)
C_PMIN, C_PMAX = 13.5, 400.0      # search C: periods allowed for a pair of single events
C_EVENT_Z = 6.0                   # search C: single-event threshold, in units of the empirical scatter of box S/N
C_MAX_PAIRS = 30
C_MAX_SIGNALS = 2
C_RED = 1.3                       # search C: fixed red-noise allowance on the per-epoch depth errors (my pick)
C_MASK_SNR = 10.0                 # search C runs on data where only signals with S/N >= this are masked

SIGNAL_COLS = ["tic", "signal", "period", "t0", "duration", "snr_link", "found_by", "period_factor", "sde", "season",
               "n_aliases_allowed", "p_min_allowed", "p_max_allowed", "event_sectors",
               "rstar", "tmag", "teff", "logg", "crowdsap", "sectors_used", "n_sectors_data", "n_sectors_tr",
               "n_transits", "depth", "depth_err", "snr", "beta_med", "sector_chi2_dof", "n_sec_expected",
               "n_sec_seen", "n_sec_missing", "top_transit_frac", "edge_or_bkg_frac", "n_transits_positive",
               "odd_even_sigma", "odd_even_frac", "secondary_sigma", "secondary_frac", "a_rstar_generous",
               "rp_earth", "centroid_chi2", "centroid_dof", "source_offset_pix", "per_sector"]
LOG_COLS = ["tic", "status", "n_sectors", "n_signals", "rstar", "tmag", "seconds"]


# ----------------------------------------------------------------------------------------------- data
def load_sector(path):
    """Detrended 2-min light curve of one sector + background flux + star parameters from the header."""
    with fits.open(path, memmap=False) as h:
        d, h0 = h[1].data, h[0].header
        t, f, q, bk = d["TIME"], d["PDCSAP_FLUX"], d["QUALITY"], d["SAP_BKG"]
        ok = (q == 0) & np.isfinite(t) & np.isfinite(f)
        t, f, bk = t[ok].astype(float), f[ok].astype(float), np.nan_to_num(np.asarray(bk[ok], float))
        star = dict(rstar=h0.get("RADIUS"), teff=h0.get("TEFF"), logg=h0.get("LOGG"), tmag=h0.get("TESSMAG"),
                    crowd=h[1].header.get("CROWDSAP"))
    if len(t) < 500:
        return None
    f = f / np.median(f)
    r = f / vc.running_median(t, f, WINDOW)
    good = np.isfinite(r)
    t, r, bk = t[good], r[good], bk[good]
    res = r - 1
    sig = 1.4826 * np.median(np.abs(res - np.median(res)))
    keep = res < 4 * sig                       # flares and other upward outliers
    return dict(t=t[keep], f=r[keep], bk=bk[keep], star=star, path=path)


def num(x, default=np.nan):
    try:
        x = float(x)
        return x if np.isfinite(x) else default
    except (TypeError, ValueError):
        return default


def bkg_jump_scale(t, bk, a_in, r1, r2, n=150, seed=0):
    """Typical size of the background-flux change "median in a window of half-width a_in minus median at
    r1-r2 from its centre", measured at random times of the sector (robust sigma). Background jumps are judged
    against it: the point-to-point noise of SAP_BKG, used before, is far smaller than the slow scattered-light
    trends, so that most transits of bright stars were flagged (16 Dec validation: TOI-2134 b and c)."""
    if len(t) < 100 or t[-1] - t[0] < 4 * r2:
        return np.nan
    rng = np.random.default_rng(seed)
    out = []
    for tc in rng.uniform(t[0] + r2, t[-1] - r2, n):
        i0, i1 = np.searchsorted(t, [tc - a_in, tc + a_in])
        j0, j1, j2, j3 = np.searchsorted(t, [tc - r2, tc - r1, tc + r1, tc + r2])
        if i1 - i0 < 3 or (j1 - j0) + (j3 - j2) < 10:
            continue
        out.append(np.median(bk[i0:i1]) - np.median(np.r_[bk[j0:j1], bk[j2:j3]]))
    if len(out) < 30:
        return np.nan
    out = np.asarray(out)
    return float(1.4826 * np.median(np.abs(out - np.median(out)))) + 1e-9


# ----------------------------------------------------------------------------------------------- searches
def period_grid_A():
    df = A_DURS.min() / SECTOR_BASELINE ** 2               # astropy's own rule for one sector
    return np.sort(1 / np.arange(1 / A_PMAX, 1 / A_PMIN, df))


def period_grid_B(T, pmin, pmax, oversample=2.0):
    """Geometric grid: a period step shifts the last transit of a season of length T by less than the shortest
    plausible duration at that period (0.04 d x P^(1/3)) divided by the oversampling."""
    P = [pmin]
    while P[-1] < pmax:
        P.append(P[-1] * (1 + 0.04 * P[-1] ** (1 / 3) / (oversample * T)))
    return np.array(P)


def binned(t, f):
    tb, fb, _ = ts.bin_lc(t, f, BIN_MIN)
    sig = 1.4826 * np.median(np.abs(fb - np.median(fb)))
    return tb, fb, np.full_like(fb, max(sig, 1e-6))


def sde_peaks(periods, power, n=3, sep=0.01):
    flat = power - median_filter(power, size=min(1001, (len(power) // 2) * 2 - 1), mode="nearest")
    sd = flat.std() if flat.std() > 0 else 1.0
    out = []
    for j in np.argsort(-flat):
        if all(abs(periods[j] / periods[k] - 1) > sep for k, _ in out):
            out.append((j, float((flat[j] - flat.mean()) / sd)))
        if len(out) == n:
            break
    return out


def search_A(secs, PA):
    """Incoherent stacking: sum over sectors of the squared BLS S/N on the common grid."""
    S2 = np.zeros(len(PA))
    nsec = 0
    for s in secs.values():
        tb, fb, dy = binned(s["t"], s["f"])
        if len(tb) < 300:
            continue
        r = BoxLeastSquares(tb, fb, dy).power(PA, A_DURS, objective="snr")
        p = np.clip(np.nan_to_num(np.asarray(r.power)), 0, None)
        S2 += p ** 2
        nsec += 1
    if nsec == 0:
        return []
    power = np.sqrt(S2)
    return [dict(search="A", period=float(PA[j]), duration=np.nan, sde=sde, stack_power=float(power[j]),
                 sigP=0.5 * 0.1 * PA[j] / SECTOR_BASELINE) for j, sde in sde_peaks(PA, power, n=5)]


def seasons(sectors):
    """Blocks of consecutive sectors (a gap of at most one sector), with at least two sectors."""
    out, cur = [], [sectors[0]]
    for s in sectors[1:]:
        if s - cur[-1] <= 2:
            cur.append(s)
        else:
            out.append(cur)
            cur = [s]
    out.append(cur)
    return [b for b in out if len(b) >= 2]


def search_B(secs):
    out = []
    for block in seasons(sorted(secs)):
        t = np.concatenate([secs[s]["t"] for s in block])
        f = np.concatenate([secs[s]["f"] for s in block])
        T = t.max() - t.min()
        pmax = min(B_PMAX, T / 2)
        if pmax < 1.5 * B_PMIN:
            continue
        tb, fb, dy = binned(t, f)
        P = period_grid_B(T, B_PMIN, pmax)
        r = BoxLeastSquares(tb, fb, dy).power(P, B_DURS, objective="snr")
        p = np.nan_to_num(np.asarray(r.power))
        for j, sde in sde_peaks(P, p, n=2):
            out.append(dict(search="B", period=float(P[j]), duration=float(r.duration[j]), sde=sde,
                            stack_power=float(p[j]), season=f"{block[0]}-{block[-1]}",
                            sigP=0.5 * float(r.duration[j]) * P[j] / T))
    return out


def link(tb, fb, dy, peak):
    """Fine period scan (+-3 sigma) on all sectors together; returns the best joint (P, t0, duration, S/N)."""
    P0, sigP = peak["period"], peak["sigP"]
    span = tb.max() - tb.min()
    durs = A_DURS if not np.isfinite(peak["duration"]) else \
        np.unique(np.clip(np.array([0.6, 0.8, 1.0, 1.25, 1.6]) * peak["duration"], 0.02, 0.5))
    dP = 0.25 * durs.min() * P0 / span
    n = int(np.clip(6 * sigP / dP, 50, 20000))
    periods = np.linspace(max(P0 - 3 * sigP, 0.3), P0 + 3 * sigP, n)
    durs = durs[durs < 0.3 * periods.min()]
    if len(durs) == 0:
        return None
    r = BoxLeastSquares(tb, fb, dy).power(periods, durs, objective="snr")
    j = int(np.argmax(r.power))
    return float(r.period[j]), float(r.transit_time[j]), float(r.duration[j]), float(r.power[j])


# ----------------------------------------------------------------------------------------------- search C
def single_events(s, n_keep=3):
    """Strongest box-shaped single dips of one sector (search C). The box S/N of every position and width is
    divided by the empirical scatter (MAD) of all box S/N of that sector and width, so that red noise does not
    produce events; dips near a segment edge or on a jump of the sky background are dropped."""
    tb, fb, _ = ts.bin_lc(s["t"], s["f"], BIN_MIN)
    if len(tb) < 300:
        return []
    r = fb - 1.0
    sig = 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-9
    cs = np.r_[0.0, np.cumsum(r)]
    gaps = np.nonzero(np.diff(tb) > 0.5)[0]
    edges = np.r_[tb[0], tb[gaps], tb[gaps + 1], tb[-1]]
    dt = BIN_MIN / 1440.0
    cands = []
    for w in C_DURS:
        lo, hi = np.searchsorted(tb, tb - w / 2), np.searchsorted(tb, tb + w / 2)
        n = np.maximum(hi - lo, 1)
        depth = -(cs[hi] - cs[lo]) / n
        snr = depth / (sig / np.sqrt(n))
        snr[(hi - lo) < 0.7 * w / dt] = np.nan
        v = snr[np.isfinite(snr)]
        if len(v) < 100:
            continue
        scale = 1.4826 * np.median(np.abs(v - np.median(v)))
        if not scale > 0:
            continue
        z = (snr - np.median(v)) / scale
        for i in np.nonzero(z >= C_EVENT_Z)[0]:
            cands.append((float(z[i]), float(tb[i]), float(w), float(depth[i])))
    cands.sort(key=lambda c: -c[0])
    scales = {}
    out, seen = [], []
    for z, tc, w, dep in cands:
        if any(abs(tc - x) < 1.0 for x in seen):        # same dip as a stronger box already examined
            continue
        seen.append(tc)
        if np.min(np.abs(edges - tc)) < max(0.3, w):
            continue
        sel = np.abs(s["t"] - tc) < w / 2
        ref = (np.abs(s["t"] - tc) > 0.75 * w) & (np.abs(s["t"] - tc) < 0.75 * w + 0.5)
        if sel.sum() < 5 or ref.sum() < 20:
            continue
        if w not in scales:
            scales[w] = bkg_jump_scale(s["t"], s["bk"], w / 2, 0.75 * w, 0.75 * w + 0.5)
        # only a background INCREASE fakes a dip (over-subtraction); a bright star's own transit lowers the
        # background estimate a little (light of the star in the background pixels), which is not a reason to drop
        if np.median(s["bk"][sel]) - np.median(s["bk"][ref]) > 4 * scales[w]:   # NaN scale: not judged
            continue
        out.append(dict(tc=tc, dur=w, depth=dep, z=z))
        if len(out) == n_keep:
            break
    return out


def binned_all(secs):
    """10-min binned data of all sectors, sorted in time, with the noise of each sector."""
    TB, FB, SG = [], [], []
    for d in secs.values():
        tb, fb, _ = ts.bin_lc(d["t"], d["f"], BIN_MIN)
        TB.append(tb); FB.append(fb)
        SG.append(np.full_like(fb, 1.4826 * np.median(np.abs(fb - np.median(fb))) + 1e-9))
    tb, fb, sg = map(np.concatenate, (TB, FB, SG))
    o = np.argsort(tb)
    return tb[o], fb[o], sg[o]


def epoch_depths(tb, fb, sg, P, t0, dur):
    """Depth and error of every epoch that has data (in transit |x| < 0.4 dur, reference 0.75-3 dur)."""
    ph = (tb - t0) / P
    ep = np.round(ph).astype(np.int64)
    x = (ph - ep) * P
    intr = np.abs(x) < 0.4 * dur
    near = (np.abs(x) > 0.75 * dur) & (np.abs(x) < 3 * dur)
    e0 = ep.min()
    k = ep - e0
    m = int(k.max()) + 1
    ni, nn = np.bincount(k[intr], minlength=m), np.bincount(k[near], minlength=m)
    si, sn = np.bincount(k[intr], fb[intr], minlength=m), np.bincount(k[near], fb[near], minlength=m)
    vi, vn = np.bincount(k[intr], sg[intr] ** 2, minlength=m), np.bincount(k[near], sg[near] ** 2, minlength=m)
    g = (ni >= 3) & (nn >= 6)
    d = sn[g] / nn[g] - si[g] / ni[g]
    e = C_RED * np.sqrt(vi[g] / ni[g] ** 2 + vn[g] / nn[g] ** 2)
    return np.nonzero(g)[0] + e0, d, e


def search_C(secs, tb, fb, sg, avoid=()):
    """Long periods (13.5-400 d): pairs of single events in different parts of the data (often different
    sectors, years apart). Each pair allows the periods dt/n; a period is excluded when the data show no dip at
    one of the other transits it predicts (depth + 3 err < D/2 with err < D/4), counting only epochs whose
    predicted time is known to better than a quarter of the duration. The allowed period with the best joint
    S/N is kept, with the number of allowed periods (a pair alone often leaves several). Events that fall on a
    transit of a signal already kept for this star (avoid: list of (P, t0, dur)) are ignored."""
    ev = []
    for s, d in sorted(secs.items()):
        for e in single_events(d):
            if any(abs((((e["tc"] - t0k) / Pk + 0.5) % 1 - 0.5) * Pk) < dk + e["dur"] / 2 for Pk, t0k, dk in avoid):
                continue
            e["sector"] = s
            ev.append(e)
    pairs = []
    for i in range(len(ev)):
        for j in range(i + 1, len(ev)):
            a, b = sorted((ev[i], ev[j]), key=lambda e: e["tc"])
            if b["tc"] - a["tc"] < C_PMIN or not (0.5 <= a["depth"] / b["depth"] <= 2):
                continue
            if max(a["dur"], b["dur"]) / min(a["dur"], b["dur"]) > 1.6:
                continue
            pairs.append((float(np.hypot(a["z"], b["z"])), a, b))
    pairs = sorted(pairs, key=lambda q: -q[0])[:C_MAX_PAIRS]
    out = []
    for _, a, b in pairs:
        dt = b["tc"] - a["tc"]
        dur = float(np.sqrt(a["dur"] * b["dur"]))
        D = 0.5 * (a["depth"] + b["depth"])
        sig_t = dur / 8                                       # timing error of one event (my pick)
        best, allowed = None, []
        for n in range(max(1, int(np.ceil(dt / C_PMAX))), int(dt // C_PMIN) + 1):
            P = dt / n
            eps, d, e = epoch_depths(tb, fb, sg, P, a["tc"], dur)
            u = eps / n
            use = sig_t * np.sqrt((1 - u) ** 2 + u ** 2) < dur / 4
            if use.sum() < 2:
                continue
            d, e = d[use], e[use]
            if np.any((d + 3 * e < 0.5 * D) & (e < D / 4)):
                continue
            w = 1 / e ** 2
            snr = float(np.sum(w * d) / np.sqrt(np.sum(w)))
            allowed.append(P)
            if best is None or snr > best[1]:
                best = (P, snr, n)
        if best:
            out.append(dict(search="C", period=best[0], t0=a["tc"], duration=dur, sde=best[1], stack_power=best[1],
                            sigP=sig_t * np.sqrt(2) / best[2], n_aliases_allowed=len(allowed),
                            p_min_allowed=min(allowed), p_max_allowed=max(allowed),
                            event_sectors=f"{a['sector']}/{b['sector']}"))
    return out


def refine_C(tb, fb, sg, pk):
    """Fine scan of period, epoch and duration around a search-C peak, with the epoch kept on the first event
    (a free BLS epoch could jump to another dip); score = joint S/N over all epochs with data."""
    best = None
    for P in np.linspace(pk["period"] - 3 * pk["sigP"], pk["period"] + 3 * pk["sigP"], 41):
        for dt0 in np.linspace(-0.25, 0.25, 11) * pk["duration"]:
            for dur in np.array([0.7, 1.0, 1.4]) * pk["duration"]:
                eps, d, e = epoch_depths(tb, fb, sg, P, pk["t0"] + dt0, dur)
                if len(d) < 2:
                    continue
                w = 1 / e ** 2
                snr = float(np.sum(w * d) / np.sqrt(np.sum(w)))
                if best is None or snr > best[3]:
                    best = (float(P), float(pk["t0"] + dt0), float(dur), snr)
    return best


def epoch_score(tb, fb, sg, P, t0, dur):
    """Joint depth and S/N of all epochs with data, and the number of predicted transits that the data
    contradict (depth + 3 err < D/2 with err < D/4)."""
    eps, d, e = epoch_depths(tb, fb, sg, P, t0, dur)
    if len(d) < 2:
        return None
    w = 1 / e ** 2
    D = float(np.sum(w * d) / np.sum(w))
    return dict(snr=float(D * np.sqrt(np.sum(w))), depth=D, n_contra=int(np.sum((d + 3 * e < 0.5 * D) & (e < D / 4))),
                eps=eps, d=d, e=e)


def period_fix(tb, fb, sg, P, t0, dur, kmax=40, pmax=C_PMAX, gain=1.2):
    """Searches A and B can fold the few transits of a long-period planet at P/k, the other epochs being
    empty (16 Dec validation: TOI-2134 c, 95.85 d, found at 31.95 d = P/3; TOI-904 c, 84.0 d, found at
    7.636 d = P/11). Try k x P for every class j of epochs (k = 2..kmax, k x P <= pmax) and keep the class with
    the highest joint S/N if (a) it beats the S/N at P by the factor `gain` (dropping empty epochs raises the
    S/N; for a real planet at P a subset of its transits always lowers it, ~1/sqrt(k)), (b) the data contradict
    none of its predicted transits, and (c) the other classes are empty (joint depth below 30 % of the kept one
    and below half of it by 2 sigma, at least 2 epochs). Returns (P, t0, k)."""
    s1 = epoch_score(tb, fb, sg, P, t0, dur)
    if s1 is None or s1["depth"] <= 0:
        return P, t0, 1
    best = None
    for k in range(2, kmax + 1):
        if k * P > pmax:
            break
        for j in range(k):
            r = epoch_score(tb, fb, sg, k * P, t0 + j * P, dur)
            if r is None or r["n_contra"] or r["depth"] <= 0 or r["snr"] < gain * s1["snr"]:
                continue
            if best is not None and r["snr"] <= best[0]:
                continue
            other = (s1["eps"] - j) % k != 0               # epochs of the P ephemeris outside class j
            if other.sum() < 2:
                continue
            w = 1 / s1["e"][other] ** 2
            Do, Eo = np.sum(w * s1["d"][other]) / np.sum(w), 1 / np.sqrt(np.sum(w))
            if Do < 0.3 * r["depth"] and Do + 2 * Eo < 0.5 * r["depth"]:
                best = (r["snr"], k * P, t0 + j * P, k)
    if best:
        return best[1], best[2], best[3]
    return P, t0, 1


# ----------------------------------------------------------------------------------------------- strict tests
def strict_tests(secs, P, t0, dur, star):
    """Depths per sector and per transit at the joint ephemeris, consistency, odd/even, secondary, centroids."""
    sec_rows, tr_rows, betas = [], [], []
    T_all, F_all, EP_all, X_all, X2_all = [], [], [], [], []
    for s, d in sorted(secs.items()):
        t, f, bk = d["t"], d["f"], d["bk"]
        x = (((t - t0) / P + 0.5) % 1 - 0.5) * P
        x2 = (((t - t0) / P) % 1 - 0.5) * P
        ep = np.round((t - t0) / P).astype(int)
        T_all.append(t); F_all.append(f); EP_all.append(ep); X_all.append(x); X2_all.append(x2)
        intr = np.abs(x) < 0.4 * dur
        near = (np.abs(x) > 0.75 * dur) & (np.abs(x) < 3 * dur)
        if len(np.unique(ep[intr])) == 0:
            continue
        beta = vc.red_noise_factor(t, f, P, t0, dur, n=200)
        betas.append(beta)
        ds, es = vc.depth_and_error(f, intr, near, beta)
        sec_rows.append(dict(sector=s, depth=ds, err=es, beta=beta, n_tr=int(len(np.unique(ep[intr])))))
        gaps = np.nonzero(np.diff(t) > 0.5)[0]
        edges = np.r_[t[0], t[gaps], t[gaps + 1], t[-1]]
        bk_sig = bkg_jump_scale(t, bk, 0.4 * dur, 0.75 * dur, 3 * dur)
        for e in np.unique(ep[intr]):
            sel, ref = intr & (ep == e), near & (ep == e)
            d1, e1 = vc.depth_and_error(f, sel, ref, beta)
            if not np.isfinite(d1):
                continue
            tc = t0 + e * P
            jump = np.median(bk[sel]) - np.median(bk[ref])
            tr_rows.append(dict(sector=s, epoch=int(e), tc=tc, depth=d1, err=e1, edge=float(np.min(np.abs(edges - tc))),
                                bkg_jump_sig=float(jump / (bk_sig * 4)) if np.isfinite(bk_sig) else 0.0))
    out = dict(n_sectors_data=len(secs), n_sectors_tr=len(sec_rows), n_transits=len(tr_rows))
    if not sec_rows:
        return out, None, None
    S = pd.DataFrame(sec_rows).dropna()
    Tt = pd.DataFrame(tr_rows)
    if len(S) == 0:
        return out, S, Tt
    w = 1 / S.err ** 2
    D = float(np.sum(w * S.depth) / np.sum(w)); E = float(1 / np.sqrt(np.sum(w)))
    out.update(depth=D, depth_err=E, snr=D / E if E > 0 else 0.0, beta_med=float(np.median(betas)))
    out["sector_chi2_dof"] = float(np.sum(((S.depth - D) / S.err) ** 2) / max(len(S) - 1, 1))
    expect = (D / S.err) >= 5
    out["n_sec_expected"] = int(expect.sum())
    out["n_sec_seen"] = int((expect & (S.depth - 2 * S.err > 0.5 * D)).sum())
    out["n_sec_missing"] = int((expect & (S.depth + 2 * S.err < 0.5 * D)).sum())
    if len(Tt):
        q = np.clip(Tt.depth, 0, None) ** 2 / Tt.err ** 2
        out["top_transit_frac"] = float(q.max() / q.sum()) if q.sum() > 0 else 1.0
        bad = (Tt.edge < 0.3) | (Tt.bkg_jump_sig > 1)          # background increase only (see single_events)
        out["edge_or_bkg_frac"] = float(q[bad].sum() / q.sum()) if q.sum() > 0 else np.nan
        out["n_transits_positive"] = int((Tt.depth > 2 * Tt.err).sum())
    t, f = np.concatenate(T_all), np.concatenate(F_all)
    ep, x, x2 = np.concatenate(EP_all), np.concatenate(X_all), np.concatenate(X2_all)
    intr, near = np.abs(x) < 0.4 * dur, (np.abs(x) > 0.75 * dur) & (np.abs(x) < 3 * dur)
    b = out["beta_med"]
    do, eo = vc.depth_and_error(f, intr & (ep % 2 == 1), near, b)
    de, ee = vc.depth_and_error(f, intr & (ep % 2 == 0), near, b)
    out["odd_even_sigma"] = float(abs(do - de) / np.hypot(eo, ee)) if np.isfinite(do + de) else np.nan
    out["odd_even_frac"] = float(abs(do - de) / D) if D > 0 and np.isfinite(do + de) else np.nan
    d2, e2 = vc.depth_and_error(f, np.abs(x2) < 0.4 * dur, (np.abs(x2) > 0.75 * dur) & (np.abs(x2) < 3 * dur), b)
    out["secondary_sigma"] = float(d2 / e2) if e2 and np.isfinite(d2) else np.nan
    out["secondary_frac"] = float(d2 / D) if D > 0 and np.isfinite(d2) else np.nan
    rstar, logg = num(star.get("rstar")), num(star.get("logg"))
    out["a_rstar_generous"] = vc.a_over_rstar_generous(P, rstar, logg)
    out["rp_earth"] = float(np.sqrt(max(D, 0)) * (rstar if np.isfinite(rstar) else 1.0) * vc.R_EARTH_PER_RSUN)
    return out, S, Tt


def centroids(secs, P, t0, dur, D):
    """Centroid shift in transit for each sector (pixel frames differ between sectors, so only magnitudes are
    combined): chi2 of the shifts and median implied source offset (pixels), as in vet_candidates.checks."""
    chi2, dof, offs = 0.0, 0, []
    for s, d in secs.items():
        try:
            t, f, cx, cy, crowd, _ = vc.load_full(d["path"])
        except Exception:
            continue
        x = (((t - t0) / P + 0.5) % 1 - 0.5) * P
        intr, near = np.abs(x) < 0.4 * dur, (np.abs(x) > 0.75 * dur) & (np.abs(x) < 3 * dur)
        if intr.sum() < 3 or near.sum() < 20:
            continue
        cxd, cyd = cx - vc.running_median(t, cx), cy - vc.running_median(t, cy)
        sx = 1.4826 * np.median(np.abs(cxd[near] - np.median(cxd[near]))) / np.sqrt(intr.sum())
        sy = 1.4826 * np.median(np.abs(cyd[near] - np.median(cyd[near]))) / np.sqrt(intr.sum())
        dx, dy = np.mean(cxd[intr]) - np.median(cxd[near]), np.mean(cyd[intr]) - np.median(cyd[near])
        if not (sx > 0 and sy > 0):
            continue
        chi2 += (dx / sx) ** 2 + (dy / sy) ** 2
        dof += 2
        dap = D * (crowd if crowd else 1.0)
        if dap > 0:
            offs.append(np.hypot(dx, dy) / dap)
    return dict(centroid_chi2=chi2, centroid_dof=dof,
                source_offset_pix=float(np.median(offs)) if offs else np.nan)


# ----------------------------------------------------------------------------------------------- one star
def process_star(tic, sectors, tmp_root, max_rstar=2.0, max_tmag=13.5):
    d = tempfile.mkdtemp(dir=tmp_root)
    t_start = time.time()
    try:
        keys = {}
        for s in sectors:
            k = tess_s3.list_keys(tess_s3.star_prefix(tic, s))
            if k:
                keys[s] = k[0]
        if len(keys) < 2:
            return dict(tic=tic, status="fewer than 2 sectors"), [], []
        first = min(keys)
        p = (tess_s3.download([keys[first]], d, threads=1) or [None])[0]
        s0 = load_sector(p) if p else None
        if s0 is None:
            return dict(tic=tic, status="first sector unreadable"), [], []
        star = s0["star"]
        rstar, tmag = num(star["rstar"]), num(star["tmag"])
        if (np.isfinite(rstar) and rstar > max_rstar) or (np.isfinite(tmag) and tmag > max_tmag):
            return dict(tic=tic, status="skipped (giant or faint)", rstar=rstar, tmag=tmag), [], []
        paths = tess_s3.download([keys[s] for s in keys if s != first], d, threads=4)
        secs = {first: s0}
        for s, pth in zip([s for s in keys if s != first], paths):
            if pth:
                x = load_sector(pth)
                if x is not None:
                    secs[s] = x
        PA = period_grid_A()
        signals, view_rows, kept = [], [], []
        raw = {sn: dict(sd, t=sd["t"].copy(), f=sd["f"].copy(), bk=sd["bk"].copy()) for sn, sd in secs.items()}

        def mask(data, P, t0, dur):
            for sd in data.values():
                x = (((sd["t"] - t0) / P + 0.5) % 1 - 0.5) * P
                keep = np.abs(x) > 1.0 * dur
                for col in ("t", "f", "bk"):
                    sd[col] = sd[col][keep]
            for sn in [sn for sn, sd in data.items() if len(sd["t"]) == 0]:
                del data[sn]                                 # the mask took the whole sector (58 stars stopped here)

        def keep_signal(pk, P, t0, dur, snr_link, data):
            """Strict tests, row and views of one linked signal on the sector data `data`, then mask it there.
            Returns False when the joint S/N is below SNR_KEEP (nothing is kept)."""
            k = 1
            st, S, Tt = strict_tests(data, P, t0, dur, star)
            if not np.isfinite(st.get("snr", np.nan)) or st["snr"] < SNR_KEEP:
                return False
            # period check only for a signal that is already significant at P: picking the best of many epoch
            # classes would otherwise lift noise above SNR_KEEP (16 Dec validation, TOI-6981)
            if pk["search"] in ("A", "B"):
                P, t0, k = period_fix(*binned_all(data), P, t0, dur)
                if k > 1:
                    st, S, Tt = strict_tests(data, P, t0, dur, star)
                    if not np.isfinite(st.get("snr", np.nan)) or st["snr"] < SNR_KEEP:
                        return False
            st.update(centroids(data, P, t0, dur, st["depth"]))
            isig = len(signals)
            row = dict(tic=tic, signal=isig, period=P, t0=t0, duration=dur, snr_link=snr_link, found_by=pk["search"],
                       period_factor=k,
                       sde=pk["sde"], season=pk.get("season", ""), n_aliases_allowed=pk.get("n_aliases_allowed", np.nan),
                       p_min_allowed=pk.get("p_min_allowed", np.nan), p_max_allowed=pk.get("p_max_allowed", np.nan),
                       event_sectors=pk.get("event_sectors", ""), rstar=rstar, tmag=tmag, teff=num(star["teff"]),
                       logg=num(star["logg"]), crowdsap=num(star["crowd"]),
                       sectors_used=";".join(map(str, sorted(data))), **st)
            row["per_sector"] = ";".join(f"s{int(r.sector)}:{1e6 * r.depth:.0f}+-{1e6 * r.err:.0f}" for r in S.itertuples()) if S is not None else ""
            signals.append(row)
            # views: stacked light curve, then one per sector with a transit
            t_all = np.concatenate([x["t"] for x in data.values()])
            f_all = np.concatenate([x["f"] for x in data.values()])
            X, _, _ = views.make_views(t_all, f_all, P, t0, dur, rstar, tmag)
            view_rows.append((tic, isig, 0, X))
            for sn, sd in sorted(data.items()):
                x = (((sd["t"] - t0) / P + 0.5) % 1 - 0.5) * P
                if (np.abs(x) < 0.4 * dur).sum() >= 3:
                    Xs, _, _ = views.make_views(sd["t"], sd["f"], P, t0, dur, rstar, tmag)
                    view_rows.append((tic, isig, sn, Xs))
            kept.append((P, t0, dur, st["snr"]))
            mask(data, P, t0, dur)                           # mask this signal and look for the next one
            return True

        for _ in range(MAX_SIGNALS):                           # searches A and B
            if not secs:
                break
            peaks = search_A(secs, PA) + search_B(secs)
            if not peaks:
                break
            tb, fb, dy = binned(np.concatenate([x["t"] for x in secs.values()]),
                                np.concatenate([x["f"] for x in secs.values()]))
            order = np.argsort([-pk["sde"] for pk in peaks])
            linked = []
            for j in order[:N_LINK]:                           # link the strongest peaks across all sectors
                L = link(tb, fb, dy, peaks[j])
                if L:
                    linked.append((L[3], j, peaks[j], L))
            linked.sort(key=lambda c: (-c[0], c[1]))
            # best joint S/N first; if its strict S/N (red noise included) is too low, try the next two
            # (16 Dec validation: on an active star the best BLS peak was stellar variability)
            if not any(keep_signal(pk, *L, secs) for _, _, pk, L in linked[:N_TRY]):
                break
        # search C (pairs of single events) on the original data with only the strong signals masked: a weak
        # spurious A/B signal would otherwise mask, by chance, one of the two transits of a long-period planet
        # (16 Dec validation: TOI-904 c lost behind a 7.6-d signal); events on the masked signals are ignored
        csecs = raw
        for P, t0, dur, snr in kept:
            if snr >= C_MASK_SNR:
                mask(csecs, P, t0, dur)
        for _ in range(C_MAX_SIGNALS):
            if not csecs:
                break
            tb, fb, sg = binned_all(csecs)
            pc = search_C(csecs, tb, fb, sg, avoid=[q[:3] for q in kept if q[3] >= C_MASK_SNR])
            if not pc:
                break
            pk = max(pc, key=lambda q: q["sde"])
            R = refine_C(tb, fb, sg, pk)
            if R is None or not keep_signal(pk, *R, csecs):
                break
        return dict(tic=tic, status="ok", n_sectors=len(secs), n_signals=len(signals), rstar=rstar, tmag=tmag,
                    seconds=round(time.time() - t_start, 1)), signals, view_rows
    except Exception as err:
        return dict(tic=tic, status="error: " + repr(err)[:150], trace=traceback.format_exc()[-400:]), [], []
    finally:
        shutil.rmtree(d, ignore_errors=True)


# ----------------------------------------------------------------------------------------------- driver
def run_search(a):
    T = pd.read_csv(a.targets)
    if a.limit:
        T = T.head(a.limit)
    os.makedirs(a.out, exist_ok=True)
    log_fn = os.path.join(a.out, "stars_done.csv")
    done = set(pd.read_csv(log_fn).tic) if os.path.exists(log_fn) else set()
    todo = [(int(r.tic), [int(s) for s in str(r.sectors).split(";")]) for r in T.itertuples() if int(r.tic) not in done]
    print(f"{len(T)} target stars, {len(done)} already done, {len(todo)} to do", flush=True)
    tmp_root = tempfile.mkdtemp(prefix="stack_")
    part = len(glob.glob(os.path.join(a.out, "views_part*.npz")))
    buf_sig, buf_views, buf_log, t0 = [], [], [], time.time()

    def flush():
        nonlocal part, buf_sig, buf_views, buf_log
        if buf_sig:
            fn = os.path.join(a.out, "signals.csv")
            pd.DataFrame(buf_sig).reindex(columns=SIGNAL_COLS).to_csv(fn, mode="a", header=not os.path.exists(fn), index=False)
        if buf_views:
            np.savez_compressed(os.path.join(a.out, f"views_part{part:04d}.npz"),
                                tic=np.array([v[0] for v in buf_views]), signal=np.array([v[1] for v in buf_views]),
                                sector=np.array([v[2] for v in buf_views]), x=np.stack([v[3] for v in buf_views]).astype(np.float32))
            part += 1
        if buf_log:
            pd.DataFrame(buf_log).reindex(columns=LOG_COLS).to_csv(log_fn, mode="a", header=not os.path.exists(log_fn), index=False)
        buf_sig, buf_views, buf_log = [], [], []

    stopped = False
    with ProcessPoolExecutor(a.threads) as ex:
        futs = [ex.submit(process_star, tic, secs, tmp_root, a.max_rstar, a.max_tmag) for tic, secs in todo]
        for i, fu in enumerate(as_completed(futs), 1):
            if a.hours and not stopped and time.time() - t0 > 3600 * a.hours:
                stopped = True                      # time budget used: let running stars finish, drop the rest
                n_cancel = sum(f.cancel() for f in futs)
                print(f"time budget of {a.hours} h reached: {n_cancel} stars left for a later run", flush=True)
            if fu.cancelled():
                continue
            log, sig, vw = fu.result()
            buf_log.append({k: v for k, v in log.items() if k != "trace"})
            buf_sig += sig
            buf_views += vw
            if i % 50 == 0 or i == len(futs):
                flush()
                el = time.time() - t0
                print(f"  {i}/{len(futs)} stars, {el / 60:.1f} min, {el / i:.1f} s/star", flush=True)
    flush()
    shutil.rmtree(tmp_root, ignore_errors=True)


def run_score(a):
    """Jury on the saved views: meta-judge on the stacked view, and multiverse = sum of per-sector log-odds."""
    import torch
    from evaluate_vetter import load_model, meta_prob
    from train_vetter import predict
    from hunt_score import period_match
    parts = sorted(glob.glob(os.path.join(a.out, "views_part*.npz")))
    V = [np.load(p) for p in parts]
    tic = np.concatenate([v["tic"] for v in V]); sig = np.concatenate([v["signal"] for v in V])
    sec = np.concatenate([v["sector"] for v in V]); x = np.concatenate([v["x"] for v in V])
    mj = np.load(os.path.join(a.level2, "meta_judge.npz"), allow_pickle=True)
    S = []
    for name in list(mj["jury"]):
        model, chans, _ = load_model(os.path.join(a.models, f"{name}.pt"))
        S.append(predict(model, torch.tensor(x[:, chans])))
    prob = meta_prob(np.c_[S].T, (mj["mu"], mj["sd"], mj["w"]))
    lo = np.log(np.clip(prob, 1e-6, 1 - 1e-6) / np.clip(1 - prob, 1e-6, 1))
    vv = pd.DataFrame(dict(tic=tic, signal=sig, sector=sec, meta=prob, logodds=lo))
    st = vv[vv.sector == 0].set_index(["tic", "signal"]).meta.rename("stack_meta")
    ps = vv[vv.sector > 0].groupby(["tic", "signal"]).agg(multiverse=("logodds", "sum"), n_views=("meta", "size"),
                                                         min_sector_meta=("meta", "min"), median_sector_meta=("meta", "median"))
    c = pd.read_csv(os.path.join(a.out, "signals.csv")).join(st, on=["tic", "signal"]).join(ps, on=["tic", "signal"])
    toi = pd.read_csv(a.toi)
    kp = pd.read_csv(a.known_planets) if os.path.exists(a.known_planets) else pd.DataFrame(columns=["tic_id", "pl_name", "pl_orbper"])
    kp["tic"] = pd.to_numeric(kp.tic_id.astype(str).str.replace("TIC", "").str.strip(), errors="coerce")
    ctoi = pd.read_csv(a.ctoi) if os.path.exists(a.ctoi) else pd.DataFrame(columns=["TIC ID", "Period (days)", "CTOI"])
    known, host, kpl, kph, cto = [], [], [], [], []

    def same_period(df, col, p):
        """Rows of df whose period column matches p (an empty frame keeps its columns)."""
        if not len(df):
            return df
        q = pd.to_numeric(df[col], errors="coerce").fillna(-1)
        return df[np.array([period_match(p, x) for x in q], bool)]
    for r in c.itertuples():
        t = toi[toi.tid == r.tic]
        m = same_period(t, "pl_orbper", r.period)
        known.append(";".join(f"TOI-{x} ({dsp})" for x, dsp in zip(m.toi, m.tfopwg_disp)) if len(m) else "")
        host.append(";".join(f"TOI-{x}" for x in t.toi) if len(t) and not len(m) else "")
        k = kp[kp.tic == r.tic]
        mk = same_period(k, "pl_orbper", r.period)
        kpl.append(";".join(mk.pl_name) if len(mk) else "")
        kph.append(";".join(k.pl_name) if len(k) and not len(mk) else "")
        cc = ctoi[ctoi["TIC ID"] == r.tic] if "TIC ID" in ctoi else ctoi.iloc[:0]
        cm = same_period(cc, "Period (days)", r.period) if "Period (days)" in cc else cc.iloc[:0]
        cto.append(";".join(f"CTOI-{x}" for x in cm["CTOI"]) if len(cm) and "CTOI" in cm else "")
    c["known_toi"], c["toi_host_other_period"], c["known_planet"], c["planet_host_other_period"], c["ctoi"] = known, host, kpl, kph, cto
    c["new"] = (c.known_toi == "") & (c.known_planet == "") & (c.ctoi == "")
    c["repeat_of"] = mark_repeats(c)
    write_verdicts(c, a.out)


def write_verdicts(c, out, rules=("multiverse", "stack")):
    """candidates.csv: rule of the first two runs, unchanged. candidates_stack_rule.csv: meta-judge on the stacked view."""
    text = c.select_dtypes(["object", "str"] if pd.__version__ >= "3" else ["object"]).columns
    c[text] = c[text].fillna("")
    files = dict(multiverse=("candidates.csv", "multiverse"), stack=("candidates_stack_rule.csv", "stack_meta"))
    for rule in rules:
        fn, key = files[rule]
        t = c.assign(verdict=[verdict(r, rule) for r in c.itertuples()]).sort_values(key, ascending=False)
        t.to_csv(os.path.join(out, fn), index=False)
        print(f"{fn}:", t.verdict.str.split(":").str[0].value_counts().to_dict())


def mark_repeats(c):
    """Index of an earlier signal of the same star at the same period (within 1 %), else -1: a sinusoidal
    variation survives the transit mask and is found again and again (16 Dec control stars). Ratios 2 and 1/2
    are not counted: a planet whose period was wrongly doubled first would then lose its correct detection
    (validation: TOI-1231 b)."""
    rep = np.full(len(c), -1)
    pos = {i: k for k, i in enumerate(c.index)}
    for tic, g in c.groupby("tic"):
        g = g.sort_values("signal")
        for i, r in g.iterrows():
            for j, q in g[g.signal < r.signal].iterrows():
                if abs(r.period / q.period - 1) < 0.01:
                    rep[pos[i]] = int(q.signal)
                    break
    return rep


def verdict(r, jury_rule="stack"):
    """Automatic verdict of one stacked signal (rejections first). Thresholds as in vet_candidates.verdict
    (16 Dec corrected rules), plus the multi-sector tests.
    jury_rule (22 Dec): "stack" = the meta-judge decides on the stacked view alone; "multiverse" = the rule of the first
    two overnight runs, which also asked for a positive multiverse score. That sum of per-sector opinions is negative for
    any planet too shallow to be seen in one sector: it rejected 38 of the 84 confirmed planets that reach this step,
    the stacked view alone rejects 2. The multiverse score is kept in the table as information."""
    if jury_rule == "stack" and not (r.n_transits > 0 and np.isfinite(r.snr) and r.depth > 0):
        return "rejected: no transit could be measured at the predicted times"
    if np.isfinite(r.a_rstar_generous) and r.a_rstar_generous < 1.5:
        return "rejected: orbit at or inside the star (a/R* < 1.5 even for a generous stellar mass)"
    if getattr(r, "repeat_of", -1) >= 0:
        return f"rejected: repeat of signal {int(r.repeat_of)} of this star (variability, or the other half of it)"
    if r.secondary_sigma < -5:
        return "rejected: variable star (brighter at phase 0.5, a sinusoid-like variation rather than a transit)"
    if r.rp_earth > 25 or (r.secondary_sigma > 3 and r.secondary_frac > 0.10) or (r.odd_even_sigma > 3 and r.odd_even_frac > 0.20):
        return "rejected: binary star (size, secondary eclipse or odd/even)"
    if r.n_sec_missing > 0 and r.n_sec_missing >= r.n_sec_seen:
        return "rejected: absent at the predicted times in sectors where it should be seen"
    top_max = 0.75 if r.n_transits_positive == 2 else 0.5      # two equal transits give ~0.5 each
    if r.top_transit_frac > top_max or r.edge_or_bkg_frac > 0.5:
        return "rejected: carried by one event or by events at segment edges / background jumps"
    if r.sector_chi2_dof > 10 and r.crowdsap < 0.8:
        return "rejected: depth changes from sector to sector on a crowded star (dimming source probably a neighbour)"
    if r.centroid_dof > 0 and r.centroid_chi2 > r.centroid_dof + 5 * np.sqrt(2 * r.centroid_dof) and r.source_offset_pix > 1.0:
        return "rejected: probably a blended neighbour (centroid moves, source > 1 px away)"
    if jury_rule == "multiverse" and (getattr(r, "multiverse", np.nan) <= 0 or getattr(r, "stack_meta", np.nan) < 0.5):
        return "rejected: the jury does not believe it (stacked view or multiverse)"
    if jury_rule == "stack" and not getattr(r, "stack_meta", np.nan) >= 0.5:
        return "rejected: the jury does not believe it (stacked view)"
    if jury_rule == "stack" and r.n_transits >= 4 and not np.isfinite(r.odd_even_sigma):
        return "rejected: every other transit falls on an earlier signal of this star (the other half of a binary)"
    if (r.toi_host_other_period or r.planet_host_other_period) and (jury_rule == "multiverse" or r.new):
        return "known star: new period in a known system (check by hand)"
    if not r.new:
        return "known: " + ";".join(x for x in (r.known_toi, r.known_planet, r.ctoi) if x)
    return "candidate (passes these checks; hand check needed)"


def make_targets(a):
    """List the SPOC 2-min stars observed in at least --min_sectors sectors (public S3 listing, a few minutes)."""
    rows = []
    for s in range(1, 110):
        rows += [(tess_s3.tic_of(k), s) for k in tess_s3.list_sector(s)]
        print(f"  sector {s}: {len(rows)} light curves so far", flush=True)
    inv = pd.DataFrame(rows, columns=["tic", "sector"]).drop_duplicates()
    g = inv.groupby("tic").sector.apply(lambda x: ";".join(map(str, sorted(x)))).rename("sectors").reset_index()
    g["n_sectors"] = g.sectors.str.count(";") + 1
    # random order (fixed seed): a run stopped by its time budget then covers a fair sample of the stars,
    # and the next run continues where it stopped (stars_done.csv)
    g = g[g.n_sectors >= a.min_sectors].sample(frac=1, random_state=0)
    g.to_csv(a.targets, index=False)
    print(f"{len(g)} stars with >= {a.min_sectors} sectors -> {a.targets}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", default="stack_targets.csv")
    ap.add_argument("--out", default="results_stack")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--hours", type=float, default=0, help="time budget of the search (0 = no limit); restartable")
    ap.add_argument("--max_rstar", type=float, default=2.0)
    ap.add_argument("--max_tmag", type=float, default=13.5)
    ap.add_argument("--make_targets", action="store_true")
    ap.add_argument("--min_sectors", type=int, default=8)
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--rescore", action="store_true", help="verdicts again from candidates.csv (no judges needed)")
    ap.add_argument("--models", default="models_vet")
    ap.add_argument("--level2", default="results_level2")
    ap.add_argument("--toi", default="data/toi.csv")
    ap.add_argument("--ctoi", default="data/ctoi.csv")
    ap.add_argument("--known_planets", default="data/known_planets.csv")
    a = ap.parse_args()
    if a.make_targets:
        make_targets(a)
    elif a.score:
        run_score(a)
    elif a.rescore:
        write_verdicts(pd.read_csv(os.path.join(a.out, "candidates.csv")).drop(columns="verdict"), a.out, ("stack",))
    else:
        run_search(a)


if __name__ == "__main__":
    main()
