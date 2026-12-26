"""Planet or pair of stars? False-positive probability of a transit signal with TRICERATOPS (Giacalone et al. 2021).

Why (22 Dec): the tests of stack_search.py and stack_confirm.py remove instrumental signals, and neighbour_check.py the
visible neighbours, but a faint pair of eclipsing stars bound to the target or hidden behind it can still imitate a
small planet. TRICERATOPS compares the shape of the folded transit with 12 on-target scenarios (planet on the target, on
a companion or on a background star; eclipsing binaries in the same three places, at P and 2P) weighted by how common
each one is.
FPP = 1 - P(planet on the target) as the package defines it: planet around the target, alone (TP), with a bound
companion (PTP) or with a background star (DTP). Its authors use FPP < 0.015 and NFPP < 0.001 for "validated", and
FPP < 0.5 with NFPP < 0.001 for "likely planet". A number from this script alone never makes a validated planet here.

The package normally queries MAST and the Gaia archive. Here the same catalogues (TIC v8, Gaia DR3) are read from the
public archive bucket (stpubdata); the package's own code is unchanged.

Light curve: all 2-min sectors, detrended as in the search, other signals of the star masked, folded, averaged in bins
of BIN x duration within HALF x duration of the transit. The error of a bin is the larger of the photon scatter and the
real scatter of the bins outside the transit (red noise).

Usage (needs triceratops 1.1.0 or later, pyarrow, astropy-healpix):
  python false_positive.py --tic 233535738 --signal 1 --repeat 5 --neighbours
"""
import argparse, os, shutil, sys, tempfile, types, warnings
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import astropy.units as u, numpy as np, pandas as pd, pyarrow.parquet as pq
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS
from astropy_healpix import HEALPix
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import neighbour_check as nc, stack_confirm as sc, stack_search as ss, tess_s3
warnings.filterwarnings("ignore")

TIC = tess_s3.BASE + "tess/public/hats/tic/tic/"
BIN, HALF = 1 / 12, 2.5          # of the transit duration
FIELD, GMAX = 0.1, 21.0          # deg2 and G limit of the background population (the package's own choice)
N_DRAW = 1_000_000               # draws per scenario (the package's default)
STAR_COLS = ["ID", "Tmag", "Vmag", "GAIAmag", "gaiabp", "gaiarp", "Jmag", "Hmag", "Kmag", "ebv", "ra", "dec", "mass", "rad",
             "Teff", "logg", "plx", "disposition", "duplicate_id"]


def archive_cone(base, ra, dec, radius, columns):
    """Rows of a sky catalogue of the bucket (HATS layout: one parquet file per healpix tile) within `radius` arcsec."""
    part = pd.read_csv(base + "partition_info.csv"); parts = set(zip(part.Norder, part.Npix))
    cd, dr, out = np.cos(np.radians(dec)), radius / 3600, []
    for o in sorted(part.Norder.unique()):
        for px in HEALPix(2 ** int(o), order="nested").cone_search_lonlat(ra * u.deg, dec * u.deg, dr * u.deg):
            if (o, px) not in parts:
                continue
            f = pq.ParquetFile(nc.RemoteFile(base + f"dataset/Norder={o}/Dir={px // 10000 * 10000}/Npix={px}.parquet"))
            md = f.metadata; path = [md.row_group(0).column(k).path_in_schema for k in range(md.num_columns)]
            low = {q.lower(): q for q in path}; i, j = path.index(low["ra"]), path.index(low["dec"])
            for g in range(md.num_row_groups):
                a, b = md.row_group(g).column(i).statistics, md.row_group(g).column(j).statistics
                if a.min <= ra + dr / cd and a.max >= ra - dr / cd and b.min <= dec + dr and b.max >= dec - dr:
                    d = f.read_row_group(g, columns=[low[c.lower()] for c in columns]).to_pandas(); d.columns = columns
                    out.append(d[np.hypot((d.ra - ra) * cd, d.dec - dec) < dr])
    d = pd.concat(out)
    d["sep"] = np.hypot((d.ra - ra) * cd, d.dec - dec) * 3600
    return d.sort_values("sep").reset_index(drop=True)


def background_file(ra, dec, tic, folder):
    """The field-star file of the package (its own function), with its archive query answered from the bucket."""
    import triceratops.funcs as tf
    cols = ["ra", "dec", "phot_g_mean_mag", "phot_bp_mean_mag", "phot_rp_mean_mag", "parallax", "parallax_over_error"]
    d = archive_cone(nc.GAIA, ra, dec, np.sqrt(FIELD / np.pi) * 3600, cols)
    tab = Table.from_pandas(d[d.phot_g_mean_mag < GMAX][cols].astype(float))
    job = lambda *a, **k: types.SimpleNamespace(get_results=lambda: tab)
    sys.modules["astroquery.gaia"] = types.SimpleNamespace(Gaia=types.SimpleNamespace(launch_job=job, launch_job_async=job, ROW_LIMIT=-1))
    here = os.getcwd(); os.chdir(folder)
    try:
        return os.path.join(folder, tf.query_gaia_background(ra, dec, tic, field=FIELD, mag_limit=GMAX, verbose=0)), len(tab)
    finally:
        os.chdir(here)


def folded(tic, sectors, P, t0, dur, other, tmp):
    """Folded, binned light curve: time from mid-transit (days), flux, error of one bin, number of transits seen."""
    def one(s):
        k = tess_s3.list_keys(tess_s3.star_prefix(tic, s)); k = [x for x in k if x.endswith("-s_lc.fits")]
        p = tess_s3.download(k[:1], tmp, threads=1)[0] if k else None
        return (ss.load_sector(p), fits.getheader(p, 0)) if p else (None, None)
    with ThreadPoolExecutor(8) as ex:
        R = [r for r in ex.map(one, sectors) if r[0]]
    x, y, n = [], [], 0
    for d, _ in R:
        t, f = d["t"], d["f"]; ok = np.ones(len(t), bool)
        for P2, t2, d2 in other:
            ok &= np.abs((t - t2 + P2 / 2) % P2 - P2 / 2) > .75 * d2
        t, f = t[ok], f[ok]; k = np.round((t - t0) / P); h = t - t0 - k * P
        for e in np.unique(k[np.abs(h) < HALF * dur]):          # level of each transit from its own surroundings
            m = (k == e) & (np.abs(h) < HALF * dur); o = m & (np.abs(h) > .75 * dur)
            if (m & (np.abs(h) < .5 * dur)).sum() < .3 * dur * 720 or (o & (h < 0)).sum() < 30 or (o & (h > 0)).sum() < 30:
                continue
            x.append(h[m]); y.append(f[m] / np.median(f[o])); n += 1
    x, y = np.concatenate(x), np.concatenate(y); w = BIN * dur
    i = np.floor(x / w + .5).astype(int); T, F, E = [], [], []
    for b in np.unique(i):
        v = y[i == b]
        if len(v) >= 10:
            v = v[np.abs(v - np.median(v)) < 4 * 1.4826 * np.median(np.abs(v - np.median(v)))]
            T.append(b * w); F.append(v.mean()); E.append(v.std() / np.sqrt(len(v)))
    T, F, E = map(np.array, (T, F, E)); o = np.abs(T) > .75 * dur
    F = F / np.median(F[o])
    return T, F, float(max(np.median(E), F[o].std(ddof=1))), n, R[0][1]


def pixel_positions(tic, sectors, stars, tmp, n=4):
    """Positions of the stars in the pixel files of up to n sectors, and the pixels of each aperture."""
    XY, AP = [], []
    for s in sectors[:: max(1, len(sectors) // n)][:n]:
        k = [x for x in tess_s3.list_keys(tess_s3.star_prefix(tic, s), suffix="_tp.fits") if "fast" not in x]
        if k:
            with fits.open(tess_s3.download(k[:1], tmp, threads=1)[0], memmap=False) as h:
                ap = h[2].data & 2 > 0; yy, xx = np.nonzero(ap)
                XY.append(WCS(h[2].header).all_world2pix(np.c_[stars.ra, stars.dec], 0)); AP.append(np.c_[xx, yy])
    return XY, AP


def make_target(tic, stars, sectors, background, depth, XY=None, AP=None):
    """The package's target object, filled by hand instead of by its MAST queries. Without XY and AP: target alone."""
    sys.modules.setdefault("lightkurve", types.ModuleType("lightkurve"))   # used only by the archive queries replaced here
    import triceratops.triceratops as tr
    o = object.__new__(tr.target)
    o.ID, o.mission, o.sectors, o.search_radius, o.N_pix = tic, "TESS", np.array(sectors), 10, 22
    o.trilegal_fname, o.trilegal_url, o.background_population_source = background, None, "gaia"
    o.stars = stars.reset_index(drop=True).copy()
    if XY is None:
        o.stars = o.stars.iloc[:1].copy(); o.stars["fluxratio"], o.stars["tdepth"] = 1., depth
    else:
        o.estimate_stellar_params(verbose=0); o.pix_coords = XY; o.calc_depths(depth, AP)
    return o


def probabilities(job):
    target, T, F, E, P, seed, n_draw = job
    np.random.seed(seed)
    target.calc_probs(T, F, E, P, N=n_draw, parallel=True, exptime=float(np.median(np.diff(T))), nsamples=5, verbose=0)
    p = target.probs.copy(); p["seed"], p["FPP"], p["NFPP"], p["lnZ"] = seed, target.FPP, target.NFPP, target.lnZ
    return p


def prepare(row, sectors, other, tmp, neighbours=False, star=None, light=1.):
    """star = (mass, radius, Teff, parallax) replaces the catalogue values of the target. light = share of the measured
    light that comes from the star that is tested, when it is known to be a close pair."""
    tic, P, dur = int(row["tic"]), float(row["period"]), float(row["duration"])
    T, F, E, n, h = folded(tic, sectors, P, row["t0"], dur, other, tmp)
    F, E = 1 - (1 - F) / light, E / light
    stars = archive_cone(TIC, h["RA_OBJ"], h["DEC_OBJ"], 60. if neighbours else 8., STAR_COLS)
    stars["ID"] = stars.ID.astype("int64")
    stars = pd.concat([stars[stars.ID == tic], stars[(stars.ID != tic) & (stars.disposition.fillna("") == "")]])
    for c in STAR_COLS[1:17]:
        stars[c] = pd.to_numeric(stars[c], errors="coerce")
    if star:
        stars.loc[stars.ID == tic, ["mass", "rad", "Teff", "plx"]] = [float(q) for q in star]
    bg, n_bg = background_file(h["RA_OBJ"], h["DEC_OBJ"], tic, tmp)
    depth = float(1 - np.average(F[np.abs(T) < .3 * dur]))
    XY, AP = pixel_positions(tic, sectors, stars, tmp) if neighbours else (None, None)
    return make_target(tic, stars, sectors, bg, depth, XY, AP), T, F, E, P, dict(n_transits=n, depth_ppm=depth * 1e6, err_ppm=E * 1e6, n_background=n_bg)


def one_signal(job):
    """One row per signal of a list: mean probability of every scenario over the repeats."""
    (row, secs, other, _, _), star, light, repeat, n_draw, neighbours = job
    tmp = tempfile.mkdtemp()
    try:
        target, T, F, E, P, info = prepare(row, secs, other, tmp, neighbours, star, light)
        s = target.stars.iloc[0]
        if not np.isfinite([s.mass, s.rad, s.Teff, s.plx]).all():
            return dict(tic=row["tic"], signal=row["signal"], error="mass, radius, temperature or parallax missing in the TIC")
        R = pd.concat([probabilities((target, T, F, E, P, k, n_draw)) for k in range(repeat)])
        q = R.groupby("seed")[["FPP", "NFPP"]].first()
        out = dict(tic=row["tic"], signal=row["signal"], period=P, light=light, **info, mass=s.mass, rad=s.rad, teff=s.Teff,
                   FPP=q.FPP.mean(), FPP_min=q.FPP.min(), FPP_max=q.FPP.max(), NFPP=q.NFPP.mean())
        planets = ("TP", "PTP", "DTP", "STP", "BTP", "NTP")
        by = R.groupby(["seed", "scenario"]).prob.sum().groupby("scenario").mean()
        out.update({"P_" + k: v for k, v in by.items()}, P_binary=by[[k for k in by.index if k not in planets]].sum())
        return out
    except Exception as err:
        return dict(tic=row["tic"], signal=row["signal"], error=repr(err)[:200])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tic", type=int, default=0)
    ap.add_argument("--signal", type=int, default=0)
    ap.add_argument("--list", default="", help="csv with tic, signal (and mass, rad, teff, plx, light): several signals, one row of results each")
    ap.add_argument("--table", default="results_stack/candidates_stack_rule.csv")
    ap.add_argument("--targets", default="stack_targets.csv")
    ap.add_argument("--neighbours", action="store_true", help="also the stars around, without what the images say of them")
    ap.add_argument("--star", type=float, nargs=4, metavar=("MASS", "RADIUS", "TEFF", "PARALLAX"), help="instead of the TIC values")
    ap.add_argument("--light", type=float, default=1., help="share of the light that comes from the tested star of a close pair")
    ap.add_argument("--repeat", type=int, default=5)
    ap.add_argument("--draws", type=int, default=N_DRAW)
    ap.add_argument("--procs", type=int, default=2)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    c, targets = pd.read_csv(a.table), pd.read_csv(a.targets)
    pick = lambda tic, signal: sc.jobs_of(c, (c.tic == tic) & (c.signal == signal), targets, [], False)[0]
    if a.list:
        L = pd.read_csv(a.list); jobs = []
        for r in L.to_dict("records"):
            star = [r[k] for k in ("mass", "rad", "teff", "plx")] if np.isfinite(r.get("mass", np.nan)) else None
            jobs.append((pick(r["tic"], r["signal"]), star, r["light"] if np.isfinite(r.get("light", np.nan)) else 1., a.repeat, a.draws, a.neighbours))
        rows = []
        with ProcessPoolExecutor(a.procs) as ex:
            for q in ex.map(one_signal, jobs):
                rows.append(q); pd.DataFrame(rows).to_csv(a.out, index=False)
                print(q["tic"], q["signal"], q.get("error") or f"FPP {q['FPP']:.3g}  binary {q['P_binary']:.3g}", flush=True)
        return
    row, secs, other, _, _ = pick(a.tic, a.signal)
    tmp = tempfile.mkdtemp()
    try:
        target, T, F, E, P, info = prepare(row, secs, other, tmp, a.neighbours, a.star, a.light)
        print(info); print(target.stars[["ID", "Tmag", "mass", "rad", "Teff", "plx", "sep", "fluxratio", "tdepth"]].round(4).to_string(index=False))
        with ProcessPoolExecutor(a.procs) as ex:
            R = pd.concat(ex.map(probabilities, [(target, T, F, E, P, s, a.draws) for s in range(a.repeat)]))
        if a.out:
            R.to_csv(a.out, index=False)
        print(R.groupby(["ID", "scenario"], sort=False).prob.agg(["mean", "min", "max"]).to_string(float_format="%.2e"))
        q = R.groupby("seed")[["FPP", "NFPP"]].first(); print(q.to_string(float_format="%.2e"))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
