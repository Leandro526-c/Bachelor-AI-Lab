"""Run the BLS search with a LOW threshold on a list of light curves and turn every candidate into the
multi-channel views read by the judges (one row per candidate). Used for the sector-1 test of level 2
(SDE >= 7 instead of 9: the judges are meant to rescue real planets just under the classical threshold)
and, later, for the hunt.
Usage: python make_candidates.py --files list.txt --out stocks/sector1_candidates.npz --sde_min 7 --cores 12
"""
import argparse, os, sys, time
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import transit_search as ts
import usp_search as us
from make_stock import star_info
from views import make_views


def candidates_of(args):
    path, sde_min, snr_min = args[:3]
    usp = len(args) > 3 and args[3]            # ultra-short-period search (usp_search.py)
    rows = []
    try:
        tic, rstar, tmag = star_info(path)
        t, f, _ = ts.load_lc(path)
        if len(t) < 2000:
            return rows
        t, f = ts.detrend(t, f, window=us.WINDOW if usp else ts.WINDOW)
        for c in (us.search if usp else ts.search)(t, f, sde_min=sde_min, snr_min=snr_min):
            if not (c["sde"] >= sde_min and c["snr"] >= snr_min):
                break
            X, _, info = make_views(t, f, c["period"], c["t0"], c["duration"], rstar, tmag)
            rows.append(dict(x=X, tic=tic, lc_file=os.path.basename(path), period=c["period"], t0=c["t0"],
                             duration=c["duration"], sde=c["sde"], snr_bls=c["snr"], depth=info["depth"],
                             snr=info["snr"], odd_even_sigma=c["odd_even_sigma"], rstar=rstar, tmag=tmag,
                             depth_half=c.get("depth_half", np.nan)))
    except Exception as err:
        print("skip", os.path.basename(path), repr(err), flush=True)
    return rows


def save(rows, out):
    keys = [k for k in rows[0] if k != "x"] if rows else []
    np.savez_compressed(out, x=np.stack([r["x"] for r in rows]).astype(np.float16) if rows else np.zeros((0, 15, 128)),
                        **{k: np.array([r[k] for r in rows]) for k in keys})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sde_min", type=float, default=7.0)
    ap.add_argument("--snr_min", type=float, default=7.0)
    ap.add_argument("--cores", type=int, default=os.cpu_count())
    ap.add_argument("--usp", action="store_true", help="ultra-short-period search (0.15-0.55 d)")
    a = ap.parse_args()
    files = [x.strip() for x in open(a.files) if x.strip()]
    t0, rows = time.time(), []
    with Pool(a.cores) as pool:
        for i, r in enumerate(pool.imap_unordered(candidates_of, [(p, a.sde_min, a.snr_min, a.usp) for p in files], chunksize=2)):
            rows += r
            if (i + 1) % 500 == 0:
                print(f"{i + 1}/{len(files)} stars, {len(rows)} candidates, {time.time() - t0:.0f} s", flush=True)
    save(rows, a.out)
    print(f"{len(rows)} candidates from {len(files)} stars in {time.time() - t0:.0f} s -> {a.out}")


if __name__ == "__main__":
    main()
