"""Second stage of the multi-sector search: closer tests of the signals that pass the automatic verdict.

Why (22 Dec): the 9 "candidates" of the first two overnight runs were all rejected by hand, for a few recurring
reasons that the first stage does not test: dips next to a gap of the light curve, event times common to many
stars, dips no deeper than others of the same star, dips absent from the raw flux, and a dimming source that is
not the target (visible only when the pixel images of all sectors are combined, for shallow signals).
This script measures these five quantities on the light curves and the target pixel files of all sectors. It is
run on the known planets too, so that the thresholds and the share of real planets lost are measured, not guessed.

For one signal (period, t0, duration from signals.csv):
  - per transit: depth in the detrended flux, in the raw (SAP) and in the corrected (PDCSAP) flux with a local line,
    distance to the nearest gap longer than GAP days;
  - box_snr against the highest box S/N at random periods (0.8-1.25 P, away from P): a chance alignment of noise
    or of unrelated dips is not better than its random neighbours;
  - other_dips: number of other dips of the star at least 0.8 times as deep as the shallowest clear transit;
  - common_frac: share of the S/N^2 carried by transits at an event time shared by many stars;
  - image: position of the dimming source, one fit over the difference images of all sectors (optional, --images).

Usage:
  python stack_confirm.py --select new --images --procs 4      (add --select all for the known planets too)
"""
import argparse, os, shutil, sys, tempfile, traceback, warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np, pandas as pd
from astropy.io import fits
from astropy.wcs import WCS
from scipy.ndimage import shift as nshift
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stack_search as ss, tess_s3
warnings.filterwarnings("ignore")

GAP = 0.15               # days: a hole in the light curve longer than this counts as an edge
COMMON_MIN = 5           # an event time shared by at least this many stars is instrumental ...
COMMON_TOL = 0.15        # ... within this many days
N_RANDOM = 1500          # random periods of the false-alarm comparison
GRID, STEP = 42, 3.0     # arcsec: half-size and step of the grid of source positions (a TESS pixel is 21 arcsec)

# Limits of the second-stage verdict, set on 22 Dec on the first 42 confirmed planets tested, before the others were
# seen. Their worst values: raw_ratio 0.64, gap_frac 0.27, common_frac 0.05, random_frac 0, offset 10.8 arcsec.
RAW_MIN, GAP_MAX, COMMON_MAX, RANDOM_MAX, OFFSET_MAX = 0.5, 0.5, 0.3, 0.01, 15.0
CROWD_MIN, IMG_SNR_MIN = 0.8, 5.0      # the image test needs a star that dominates its aperture, and a visible dimming
# Added 26 Dec after TIC 279569731: an eclipsing star 2 arcmin away, outside the grid of positions, dims the images 29
# times more than a dip of the measured depth on the target would. Largest value of the 81 confirmed planets: 1.2.
IMG_EXCESS_MAX = 3.0


def verdict2(r):
    """Second-stage verdict of one row of confirm.csv (crowdsap added from the first table)."""
    if not np.isfinite(getattr(r, "box_snr", np.nan)):
        return "not tested"
    if r.gap_frac > GAP_MAX:
        return "rejected: dips next to gaps of the light curve"
    if r.common_frac > COMMON_MAX:
        return "rejected: event times shared by many stars"
    if np.isfinite(r.raw_ratio) and r.raw_ratio / r.crowdsap < RAW_MIN:      # raw flux keeps the neighbours' light
        return "rejected: dips absent from the raw flux"
    if r.random_frac > RANDOM_MAX:
        return "rejected: no better than random periods"
    if r.crowdsap >= CROWD_MIN and r.img_snr >= IMG_SNR_MIN and r.img_offset > OFFSET_MAX:
        return "rejected: the dimming source is not the target"
    if r.img_snr > IMG_EXCESS_MAX * r.fake_snr:
        return "rejected: more light lost in the images than the target can lose (eclipsing star nearby)"
    return "passes"


def common_events(sig, tol=COMMON_TOL, n_min=COMMON_MIN):
    """Times at which many different stars show a dip in search C (both dips of each pair are counted)."""
    c = sig[(sig.found_by == "C") & np.isfinite(sig.t0)]
    ev = pd.concat([pd.DataFrame(dict(tic=c.tic, t=c.t0)), pd.DataFrame(dict(tic=c.tic, t=c.t0 + c.period))])
    ev = ev.sort_values("t"); t, tic = ev.t.values, ev.tic.values
    n = np.array([len(set(tic[np.searchsorted(t, x - tol):np.searchsorted(t, x + tol)])) for x in t])
    out = []
    for i in np.argsort(-n):
        if n[i] < n_min:
            break
        if all(abs(t[i] - o[0]) > 2 * tol for o in out):
            out.append((float(t[i]), int(n[i])))
    return out


def box_snr(tb, fb, sg, P, dur):
    """Highest S/N of a box of width dur over all epochs at period P."""
    n = max(int(P / (dur / 3)), 8)
    ph = ((tb % P) / P * n).astype(int) % n
    w = 1 / sg ** 2
    W, F = np.bincount(ph, w, n), np.bincount(ph, w * (fb - 1), n)
    W, F = W + np.roll(W, -1) + np.roll(W, -2), F + np.roll(F, -1) + np.roll(F, -2)
    ok = W > 0
    return float((-F[ok] / np.sqrt(W[ok])).max())


def local_depth(t, f, tc, dur):
    x = t - tc
    i, o = np.abs(x) < .4 * dur, (np.abs(x) > .75 * dur) & (np.abs(x) < 2.5 * dur) & np.isfinite(f)
    if i.sum() < 6 or (o & (x < 0)).sum() < 6 or (o & (x > 0)).sum() < 6:
        return np.nan
    return float(-np.nanmedian(f[i] - np.polyval(np.polyfit(x[o], f[o], 1), x[i])))


def light_curve_tests(secs, raw, P, t0, dur, common):
    out = {}
    star = next(iter(secs.values()))["star"]
    o, S, T = ss.strict_tests(secs, P, t0, dur, star)
    out.update(snr2=o.get("snr"), depth2=o.get("depth"), n_transits2=o.get("n_transits", 0))
    if T is None or not len(T):
        return out
    q = np.clip(T.depth, 0, None) ** 2 / T.err ** 2
    tot = q.sum() if q.sum() > 0 else np.nan
    sap, pdc, gap = [], [], []
    for r in T.itertuples():
        t, fs, fp = raw[r.sector]
        sap.append(local_depth(t, fs, r.tc, dur)); pdc.append(local_depth(t, fp, r.tc, dur))
        j = np.nonzero(np.diff(t) > GAP)[0]
        edges = np.r_[t[0], t[j], t[j + 1], t[-1]]
        gap.append(np.min(np.abs(edges - r.tc)) - dur / 2)
    sap, pdc, w = np.array(sap), np.array(pdc), 1 / T.err.values ** 2
    m = np.isfinite(sap) & np.isfinite(pdc)
    if m.any() and (w[m] * pdc[m]).sum() > 0:
        out["raw_ratio"] = float((w[m] * sap[m]).sum() / (w[m] * pdc[m]).sum())
    out["gap_frac"] = float(q[np.array(gap) < 0.1].sum() / tot)
    out["common_frac"] = float(q[[any(abs(tc - e) < COMMON_TOL for e, _ in common) for tc in T.tc]].sum() / tot)
    tb, fb, sg = ss.binned_all(secs)
    rng = np.random.default_rng(1)
    lo = max(3 * dur / P, 0.003)
    Ps = P * rng.uniform(.8, 1.25, 3 * N_RANDOM)
    Ps = Ps[np.abs(Ps / P - 1) > lo][:N_RANDOM if P < 60 else 500]
    rnd = np.array([box_snr(tb, fb, sg, p, dur) for p in Ps])
    s0 = box_snr(tb, fb, sg, P, dur)
    out.update(box_snr=s0, random_max=float(rnd.max()), random_frac=float((rnd >= s0).mean()))
    clear = T.depth[(T.depth > 2 * T.err) & (T.err > 0)]
    out["n_clear"] = len(clear)
    if len(clear):
        times = []
        for s, d in secs.items():
            tq, fq, _ = ss.binned(d["t"], d["f"])
            c0 = np.r_[0, np.cumsum(fq)]
            g = np.arange(tq[0], tq[-1], dur / 4)
            at = lambda a, b: (np.searchsorted(tq, a), np.searchsorted(tq, b))
            (i0, i1), (l0, l1), (r0, r1) = at(g - .5 * dur, g + .5 * dur), at(g - 2.5 * dur, g - .75 * dur), at(g + .75 * dur, g + 2.5 * dur)
            ni, no = i1 - i0, l1 - l0 + r1 - r0
            ok = (ni >= .6 * dur * 144) & (no >= .8 * dur * 144)
            z = np.where(ok, (c0[l1] - c0[l0] + c0[r1] - c0[r0]) / np.maximum(no, 1) - (c0[i1] - c0[i0]) / np.maximum(ni, 1), -1)
            away = np.min(np.abs(g[:, None] - T.tc.values[None]), axis=1) > 1.5 * dur
            times += list(g[away & (z >= .8 * clear.min())])
        times = np.sort(times)
        out["other_dips"] = int(1 + (np.diff(times) > dur).sum()) if len(times) else 0
    return out


def difference_image(path, P, t0, dur, other, n_null=24, seed=0):
    """Images "before and after minus during" of one sector: averaged over the transits, and at n_null random times
    without transit. A local line in time and the pointing of the spacecraft (POS_CORR) are fitted out of every pixel.
    The random images give the noise that matters for a bright star: pointing and scattered light, not photons."""
    with fits.open(path, memmap=False) as h:
        d, hd = h[1].data, h[0].header
        t, F, q, ap = np.asarray(d["TIME"], float), np.asarray(d["FLUX"], float), d["QUALITY"], h[2].data
        pc = np.c_[np.asarray(d["POS_CORR1"], float), np.asarray(d["POS_CORR2"], float)]
        w = WCS(h[2].header)
    yr = (np.nanmedian(t) + 2457000 - 2451545) / 365.25
    ra = hd["RA_OBJ"] + (hd.get("PMRA") or 0) / 3.6e6 / np.cos(np.radians(hd["DEC_OBJ"])) * yr
    de = hd["DEC_OBJ"] + (hd.get("PMDEC") or 0) / 3.6e6 * yr
    yy, xx = np.indices(F.shape[1:])
    W = w.all_pix2world(np.c_[xx.ravel(), yy.ravel()], 0)
    east = ((W[:, 0] - ra) * np.cos(np.radians(de)) * 3600).reshape(xx.shape)
    north = ((W[:, 1] - de) * 3600).reshape(xx.shape)
    ok = (q == 0) & np.isfinite(t) & np.isfinite(pc).all(1)
    for P2, t2, d2 in other:
        ok &= np.abs((t - t2 + P2 / 2) % P2 - P2 / 2) > .75 * d2
    t, F, pc = t[ok], np.nan_to_num(F[ok]).reshape(ok.sum(), -1), pc[ok]
    if len(t) < 500:
        return None

    def one(tc):
        i0, i1 = np.searchsorted(t, [tc - 2 * dur, tc + 2 * dur])
        x, Y, p = t[i0:i1] - tc, F[i0:i1], pc[i0:i1]
        i, o = np.abs(x) < .4 * dur, np.abs(x) > .7 * dur
        if i.sum() < .4 * dur * 720 or min((o & (x < 0)).sum(), (o & (x > 0)).sum()) < .39 * dur * 720:
            return None
        A = np.c_[np.ones(len(x)), x, p - p[o].mean(0)]
        co = np.linalg.lstsq(A[o], Y[o], rcond=None)[0]
        return (A[i] @ co).mean(0) - Y[i].mean(0), Y[o].mean(0)
    k = np.arange(np.ceil((t[0] - t0) / P), np.floor((t[-1] - t0) / P) + 1)
    tr = [r for r in (one(t0 + e * P) for e in k) if r]
    if not tr:
        return None
    rng = np.random.default_rng(seed); null = []
    for tc in rng.uniform(t[0], t[-1], 12 * n_null):
        if abs((tc - t0 + P / 2) % P - P / 2) > min(2.5 * dur, .3 * P):
            r = one(tc)
            if r:
                null.append(r[0])
        if len(null) == n_null:
            break
    if len(null) < 8:
        return None
    null = np.array(null); sh = xx.shape
    return dict(n=len(tr), D=np.mean([r[0] for r in tr], 0).reshape(sh), O=np.mean([r[1] for r in tr], 0).reshape(sh),
                E=(1.4826 * np.median(np.abs(null), 0) / np.sqrt(len(tr)) + 1e-9).reshape(sh),
                null=null.reshape(-1, *sh), ap=ap, east=east, north=north)


def templates(q, g):
    """The target's own image shifted by every sky offset of the grid, normalised to its flux in the aperture."""
    O = np.nan_to_num(q["O"]); O = O - np.percentile(O, 20)
    yy, xx = np.indices(O.shape); ap = q["ap"] & 2 > 0
    M = np.linalg.lstsq(np.c_[q["east"].ravel(), q["north"].ravel(), np.ones(O.size)], np.c_[xx.ravel(), yy.ravel()], rcond=None)[0]
    return np.array([[nshift(O, (e * M[0, 1] + n * M[1, 1], e * M[0, 0] + n * M[1, 0]), order=1, mode="nearest") / O[ap].sum()
                      for e in g] for n in g]), O


def source_position(images, depth, n_draw=60, seed=0, half=GRID, step=STEP):
    """Position of the dimming source from all sectors together, and its error measured on the same images:
    random images (no transit) plus a fake transit of the same depth on the target are put through the same fit."""
    g = np.arange(-half, half + .1, step); c = len(g) // 2
    rng = np.random.default_rng(seed); S = []
    for q in images:
        T, O = templates(q, g); w = 1 / q["E"] ** 2; w[~np.isfinite(w) | ~np.isfinite(q["O"])] = 0
        w = np.minimum(w, 25 * np.median(w[w > 0]))
        T = T - (T * w).sum((2, 3), keepdims=True) / w.sum()                      # a flat background is fitted out
        S.append((np.einsum("abij,ij->ab", T ** 2, w), T * w, O, q))

    def chi2_map(D):
        num = sum(np.einsum("abij,ij->ab", Tw, d) for (_, Tw, _, _), d in zip(S, D)); den = sum(s[0] for s in S)
        return np.where(num > 0, num ** 2 / den, 0)

    def best(x2):
        b, a = np.unravel_index(x2.argmax(), x2.shape)
        return g[a], g[b], x2.max() ** .5, x2.max() - x2[c, c]
    e, n, snr, d2 = best(chi2_map([q["D"] for q in images]))
    fake = []
    for _ in range(n_draw):
        N = [q["null"][rng.integers(0, len(q["null"]), q["n"])].mean(0) for q in images]
        fake.append(best(chi2_map([x + depth * O for x, (_, _, O, _) in zip(N, S)])))
    fake = np.array(fake)
    r = np.hypot(fake[:, 0], fake[:, 1])
    return dict(img_sectors=len(images), img_east=float(e), img_north=float(n), img_offset=float(np.hypot(e, n)), img_snr=float(snr),
                img_dchi2=float(d2), fake_offset_med=float(np.median(r)), fake_offset_p95=float(np.quantile(r, .95)),
                img_p=float((1 + (r >= np.hypot(e, n) - 1e-6).sum()) / (1 + n_draw)), fake_dchi2_p95=float(np.quantile(fake[:, 3], .95)), fake_snr=float(np.median(fake[:, 2])))


def confirm(job):
    row, sectors, other, common, images = job
    P, t0, dur = row["period"], row["t0"], row["duration"]
    out = dict(tic=int(row["tic"]), signal=int(row["signal"]), period=P)
    tmp = tempfile.mkdtemp()
    try:
        secs, raw, im = {}, {}, []
        for s in sectors:
            try:
                keys = tess_s3.list_keys(tess_s3.star_prefix(out["tic"], s), suffix="")
            except Exception:
                continue
            k = [x for x in keys if x.endswith("-s_lc.fits")]
            p = tess_s3.download(k[:1], tmp, threads=1)[0] if k else None
            d = ss.load_sector(p) if p else None
            if d is None:
                continue
            free = lambda t: np.all([np.abs((t - t2 + P2 / 2) % P2 - P2 / 2) > .75 * d2 for P2, t2, d2 in other], axis=0) if other else np.ones(len(t), bool)
            m = free(d["t"])
            if m.sum() < 300:
                continue
            secs[s] = dict(d, t=d["t"][m], f=d["f"][m], bk=d["bk"][m])
            with fits.open(p, memmap=False) as h:
                D = h[1].data; ok = (D["QUALITY"] == 0) & np.isfinite(D["TIME"]) & np.isfinite(D["PDCSAP_FLUX"])
                f = [np.asarray(D[c][ok], float) for c in ("TIME", "SAP_FLUX", "PDCSAP_FLUX")]
                raw[s] = (f[0], f[1] / np.nanmedian(f[1]), f[2] / np.nanmedian(f[2]))
            if images and (np.abs((d["t"] - t0 + P / 2) % P - P / 2) < .3 * dur).sum() > 20:
                k = [x for x in keys if x.endswith("_tp.fits") and "fast" not in x]
                p = tess_s3.download(k[:1], tmp, threads=1)[0] if k else None
                if p:
                    q = difference_image(p, P, t0, dur, other); os.remove(p)
                    if q:
                        im.append(q)
        if not secs:
            return dict(out, error="no light curve")
        out.update(light_curve_tests(secs, raw, P, t0, dur, common))
        if im:
            out.update(source_position(im, max(out.get("depth2") or 0, 1e-5)))
    except Exception:
        out["error"] = traceback.format_exc()[-300:].replace("\n", " | ")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return out


def jobs_of(c, sel, targets, common, images):
    """One job per selected signal. Stronger signals (S/N >= 10) of the same star at another period are masked, as in the search."""
    secs = {t: [int(x) for x in str(s).split(";")] for t, s in zip(targets.tic, targets.sectors)}
    out = []
    for r in c[sel].to_dict("records"):
        o = c[(c.tic == r["tic"]) & (c.signal != r["signal"]) & (c.snr >= 10) & (c.snr > r["snr"]) & (c.n_transits > 0)]
        o = [(q.period, q.t0, q.duration) for q in o.itertuples() if min(abs(q.period / r["period"] * k - 1) for k in (.5, 1, 2)) > .01]
        out.append(({k: r[k] for k in ("tic", "signal", "period", "t0", "duration")}, secs[r["tic"]], o, common, images))
    return out


def save(rows, c, out):
    d = pd.DataFrame(rows).drop(columns=["crowdsap", "verdict2"], errors="ignore")
    for k in ("raw_ratio", "img_snr", "img_offset"):
        d[k] = d[k] if k in d else np.nan
    d = d.merge(c[["tic", "signal", "crowdsap"]], on=["tic", "signal"], how="left")
    d["verdict2"] = [verdict2(r) for r in d.itertuples()]
    d.to_csv(out, index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default="results_stack/candidates_stack_rule.csv")
    ap.add_argument("--targets", default="stack_targets.csv")
    ap.add_argument("--out", default="results_stack/confirm.csv")
    ap.add_argument("--select", choices=["new", "all"], default="new", help="new: survivors not in a catalogue; all: known planets too")
    ap.add_argument("--images", action="store_true", help="also the pixel images (about 40 MB per sector, streamed)")
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    c = pd.read_csv(a.table)
    text = c.select_dtypes(["object", "str"] if pd.__version__ >= "3" else ["object"]).columns
    c[text] = c[text].fillna("")
    sel = ~c.verdict.str.startswith("rejected")
    if a.select == "new":
        sel &= c.new
    done = pd.read_csv(a.out) if os.path.exists(a.out) else pd.DataFrame(columns=["tic", "signal"])
    have = set(zip(done.tic, done.signal))
    sel &= np.array([(t, s) not in have for t, s in zip(c.tic, c.signal)])
    jobs = jobs_of(c, sel, pd.read_csv(a.targets), common_events(c), a.images)
    jobs.sort(key=lambda j: len(j[1]))
    print(f"{len(jobs)} signals to test ({len(done)} done before)", flush=True)
    rows = done.to_dict("records")
    with ProcessPoolExecutor(a.procs) as ex:
        for i, f in enumerate(as_completed([ex.submit(confirm, j) for j in jobs]), 1):
            rows.append(f.result())
            save(rows, c, a.out)                                   # restartable
            if i % 10 == 0:
                print(f"  {i}/{len(jobs)}", flush=True)


if __name__ == "__main__":
    main()
