"""Which star dims? Compares a transit signal with every Gaia star around the target that could cause it.

Why (22 Dec): a TESS pixel covers 21 arcsec, so a shallow dip can come from an eclipsing binary next to the target.
The offset measured by stack_confirm.py is not enough for shallow signals: 11 of 71 confirmed planets show an offset
that its fake transits call unlikely (p < 0.02). Here each real neighbour is tested as the source: fake eclipses, with
the depth needed to imitate the signal, are placed on it in the real images, and compared with the observed images.

Data: Gaia DR3 and the TESS files, both in the public archive bucket (stpubdata). Needs pyarrow and astropy-healpix.

Usage:
  python neighbour_check.py --tic 233535738 --signal 1
"""
import argparse, io, os, shutil, sys, tempfile, urllib.request
from concurrent.futures import ProcessPoolExecutor
import astropy.units as u, numpy as np, pandas as pd, pyarrow.parquet as pq
from astropy.io import fits
from astropy_healpix import HEALPix
from scipy.ndimage import shift as nshift
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stack_confirm as sc, tess_s3

GAIA = tess_s3.BASE + "gaia/gaia_dr3/public/hats/gaia/"
RADIUS = 60.0            # arcsec around the target
MAX_DEPTH = 1.0          # a neighbour that would have to lose more than all its light is excluded at once
STEP, HALF = 3.0, 30.0   # arcsec: grid used for the best position


class RemoteFile(io.RawIOBase):
    """Read-only file over HTTP ranges, so that only the needed blocks of a 1 GB table are downloaded."""
    def __init__(self, url):
        self.url, self.pos = url, 0
        self.size = int(urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=30).headers["Content-Length"])

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos

    def seek(self, o, whence=0):
        self.pos = {0: o, 1: self.pos + o, 2: self.size + o}[whence]
        return self.pos

    def read(self, n=-1):
        n = self.size - self.pos if n < 0 else min(n, self.size - self.pos)
        if n <= 0:
            return b""
        rq = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{self.pos + n - 1}"})
        for attempt in range(5):                              # the archive sometimes cuts a transfer
            try:
                d = urllib.request.urlopen(rq, timeout=60).read()
                break
            except Exception:
                if attempt == 4:
                    raise
        self.pos += len(d)
        return d

    def readinto(self, b):
        d = self.read(len(b))
        b[:len(d)] = d
        return len(d)


def gaia_stars(ra, dec, radius=RADIUS):
    """Gaia DR3 stars within `radius` arcsec, with their offsets from (ra, dec) in arcsec."""
    part = pd.read_csv(GAIA + "partition_info.csv")
    parts = set(zip(part.Norder, part.Npix))
    for o in sorted(part.Norder.unique()):
        px = int(HEALPix(2 ** int(o), order="nested").lonlat_to_healpix(ra * u.deg, dec * u.deg))
        if (o, px) in parts:
            break
    f = pq.ParquetFile(RemoteFile(GAIA + f"dataset/Norder={o}/Dir={px // 10000 * 10000}/Npix={px}.parquet"))
    md = f.metadata
    names = [md.row_group(0).column(k).path_in_schema for k in range(md.num_columns)]
    i, j, cd, dr, out = names.index("ra"), names.index("dec"), np.cos(np.radians(dec)), radius / 3600, []
    for g in range(md.num_row_groups):
        a, b = md.row_group(g).column(i).statistics, md.row_group(g).column(j).statistics
        if a.min <= ra + dr / cd and a.max >= ra - dr / cd and b.min <= dec + dr and b.max >= dec - dr:
            d = f.read_row_group(g, columns=["source_id", "ra", "dec", "phot_g_mean_mag", "bp_rp", "parallax", "ruwe"]).to_pandas()
            out.append(d[np.hypot((d.ra - ra) * cd, d.dec - dec) < dr])
    d = pd.concat(out)
    d["east"], d["north"] = (d.ra - ra) * cd * 3600, (d.dec - dec) * 3600
    d["sep"] = np.hypot(d.east, d.north)
    return d.sort_values("sep").reset_index(drop=True)


def compare_sources(images, depth, stars, n_draw=300, seed=1):
    """stars: {name: (east, north)}, the target first. For the observed images, and for n_draw random no-transit images
    plus a fake eclipse on each star (same loss of light in the aperture as the signal): chi2 gained by a source at each
    star, then the best position of a free source (east, north, chi2 gained)."""
    names, g, rng, S = list(stars), np.arange(-HALF, HALF + .1, STEP), np.random.default_rng(seed), []
    P = [(e, n) for n in g for e in g]
    for q in images:
        O = np.nan_to_num(q["O"]); O = O - np.percentile(O, 20)
        yy, xx = np.indices(O.shape); ap = q["ap"] & 2 > 0
        M = np.linalg.lstsq(np.c_[q["east"].ravel(), q["north"].ravel(), np.ones(O.size)], np.c_[xx.ravel(), yy.ravel()], rcond=None)[0]
        at = lambda e, n: nshift(O, (e * M[0, 1] + n * M[1, 1], e * M[0, 0] + n * M[1, 0]), order=1, mode="nearest") / O[ap].sum()
        w = 1 / q["E"] ** 2; w[~np.isfinite(w) | ~np.isfinite(q["O"])] = 0
        w = np.minimum(w, 25 * np.median(w[w > 0]))
        raw = np.array([at(*stars[k]) for k in names])
        T = np.concatenate([raw, np.array([at(*p) for p in P])])
        T = T - (T * w).sum((1, 2), keepdims=True) / w.sum()                      # a flat background is fitted out
        S.append((np.einsum("aij,ij->a", T ** 2, w), T * w, [depth * O[ap].sum() * r / max(r[ap].sum(), .05) for r in raw]))
    den, k = sum(s[0] for s in S), len(names)

    def summary(D):
        num = sum(np.einsum("aij,ij->a", s[1], d) for s, d in zip(S, D))
        z = np.where(num > 0, num ** 2 / den, 0); b = z[k:].argmax()
        return np.r_[z[:k], P[b], z[k:].max()]
    fake = {}
    for a, name in enumerate(names):
        fake[name] = np.array([summary([q["null"][rng.integers(0, len(q["null"]), q["n"])].mean(0) + s[2][a]
                                        for q, s in zip(images, S)]) for _ in range(n_draw)])
    return names, summary([q["D"] for q in images]), fake


def sector_image(job):
    tic, s, P, t0, dur, other = job
    tmp = tempfile.mkdtemp()
    try:
        k = [x for x in tess_s3.list_keys(tess_s3.star_prefix(tic, s), suffix="_tp.fits") if "fast" not in x]
        p = tess_s3.download(k[:1], tmp, threads=1)[0] if k else None
        if not p:
            return None, None
        h = fits.getheader(p, 0)
        return sc.difference_image(p, P, t0, dur, other, n_null=40), (h["RA_OBJ"], h["DEC_OBJ"])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tic", type=int, required=True)
    ap.add_argument("--signal", type=int, required=True)
    ap.add_argument("--table", default="results_stack/candidates_stack_rule.csv")
    ap.add_argument("--targets", default="stack_targets.csv")
    ap.add_argument("--procs", type=int, default=5)
    a = ap.parse_args()
    c = pd.read_csv(a.table)
    sel = (c.tic == a.tic) & (c.signal == a.signal)
    (row, secs, other, _, _), = sc.jobs_of(c, sel, pd.read_csv(a.targets), [], True)
    with ProcessPoolExecutor(a.procs) as ex:
        R = list(ex.map(sector_image, [(a.tic, s, row["period"], row["t0"], row["duration"], other) for s in secs]))
    images, (ra, dec) = [q for q, _ in R if q], next(r for _, r in R if r)
    depth, G = float(c[sel].depth.iloc[0]), gaia_stars(ra, dec)
    flux = 10 ** (-.4 * (G.phot_g_mean_mag - G.phot_g_mean_mag[0]))
    G["needed_depth"] = depth * flux.sum() / flux
    able = G[(G.index == 0) | ((G.needed_depth < MAX_DEPTH) & (G.sep < HALF))]
    print(G[["source_id", "phot_g_mean_mag", "bp_rp", "ruwe", "east", "north", "sep", "needed_depth"]].round(3).to_string(index=False))
    stars = {"target" if i == 0 else f"star at {r.sep:.1f} arcsec": (0., 0.) if i == 0 else (r.east, r.north) for i, r in able.iterrows()}
    names, obs, fake = compare_sources(images, depth, stars)
    print(f"\n{len(images)} sectors with a transit; free source at east {obs[-3]:.0f}, north {obs[-2]:.0f} arcsec, chi2 gained {obs[-1]:.0f}")
    for i, name in enumerate(names):
        if i:
            d_obs, d = obs[0] - obs[i], fake[name][:, 0] - fake[name][:, i]
            print(f"  {name}: chi2(target) - chi2(star) = {d_obs:.0f} observed; if the eclipse were on it, median {np.median(d):.0f}, "
                  f"as high as observed in {np.mean(d >= d_obs):.3f} of the fakes; "
                  f"as weak as observed in {np.mean(fake[name][:, -1] <= obs[-1]):.3f}")


if __name__ == "__main__":
    main()
