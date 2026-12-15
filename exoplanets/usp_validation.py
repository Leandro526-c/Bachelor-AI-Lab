"""USP track, step 1: does the short-period search find the known TOIs with P < 0.5 d, and at what
false-alarm cost? Runs both the USP search (usp_search.py) and the main search (transit_search.py,
P >= 0.5 d, which can only see a USP at 2P or 3P) on the same light curves.

Usage: python usp_validation.py --toi toi_usp.csv --lc_folder DIR --out results_usp/validation.csv
       python usp_validation.py --lc_folder DIR_CONTROL --usp_only --out results_usp/control.csv
"""
import argparse, glob, os, re
import numpy as np, pandas as pd
from multiprocessing import Pool

import transit_search as ts
import usp_search as us


def tic_of(path):
    return int(re.search(r"-(\d{16})-", os.path.basename(path)).group(1))


USP_ONLY = False


def one(path):
    rows = []
    for c in us.run_file(path):
        rows.append(dict(search="usp", **c))
    if not USP_ONLY:
        for c in ts.run_file(path):
            rows.append(dict(search="main", **c))
    for r in rows:
        r["tic"] = tic_of(path)
        r["sector"] = int(re.search(r"-s(\d{4})-", path).group(1))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lc_folder", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--usp_only", action="store_true", help="skip the main search (already known, e.g. level 1 control)")
    a = ap.parse_args()
    global USP_ONLY
    USP_ONLY = a.usp_only
    files = sorted(glob.glob(os.path.join(a.lc_folder, "*s_lc.fits")))
    if a.limit:
        files = files[:a.limit]
    with Pool(a.workers) as pool:
        rows = [r for rr in pool.imap_unordered(one, files, chunksize=2) for r in rr]
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)
    print("wrote", a.out, len(rows), "rows from", len(files), "light curves")


if __name__ == "__main__":
    main()
