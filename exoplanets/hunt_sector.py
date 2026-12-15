"""Level 3: search a whole TESS sector, streaming (download a chunk of light curves, search, delete).

For every 2-min star of the sector: detrending + BLS with the low threshold of level 2 (SDE >= 7, SNR >= 7),
views for every candidate (make_candidates.candidates_of). Light curves of stars WITH a candidate are kept
(for vetting); the others are deleted to save disk space. Also records which stars already have a SPOC
"threshold crossing event" in this sector (Data Validation files *_dvt.fits next to the light curve): those
signals were already found by the official NASA pipeline.
Resumable: chunks already done are skipped.
With --usp: ultra-short-period search (usp_search.py, 0.15-0.55 d); use another --folder (e.g. data/hunt_usp).
Usage: python hunt_sector.py --sector 109 --folder data/hunt --cores 18 [--usp]
"""
import argparse, glob, json, os, sys, time
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tess_s3
from make_candidates import candidates_of, save


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sector", type=int, required=True)
    ap.add_argument("--folder", default="data/hunt")
    ap.add_argument("--chunk", type=int, default=400)
    ap.add_argument("--cores", type=int, default=os.cpu_count())
    ap.add_argument("--sde_min", type=float, default=7.0)
    ap.add_argument("--max_stars", type=int, default=None, help="for tests")
    ap.add_argument("--usp", action="store_true", help="ultra-short-period search")
    a = ap.parse_args()
    sdir = os.path.join(a.folder, f"s{a.sector:04d}")
    lcdir, chdir = os.path.join(sdir, "lc"), os.path.join(sdir, "chunks")
    os.makedirs(lcdir, exist_ok=True); os.makedirs(chdir, exist_ok=True)

    listing = os.path.join(sdir, "listing.json")
    if not os.path.exists(listing):
        keys = tess_s3.list_keys(f"tess/public/tid/s{a.sector:04d}/", suffix="")
        lc = sorted(k for k in keys if k.endswith("-s_lc.fits"))
        dv = sorted({tess_s3.tic_of(k) for k in keys if k.endswith("_dvt.fits")} - {None})
        json.dump(dict(lc=lc, dv_tics=dv), open(listing, "w"))
    L = json.load(open(listing))
    lc = L["lc"][: a.max_stars] if a.max_stars else L["lc"]
    print(f"sector {a.sector}: {len(L['lc'])} light curves, {len(L['dv_tics'])} stars with a SPOC TCE", flush=True)

    t0 = time.time()
    chunks = [lc[i:i + a.chunk] for i in range(0, len(lc), a.chunk)]
    with Pool(a.cores) as pool:
        for ci, keys in enumerate(chunks):
            out = os.path.join(chdir, f"chunk{ci:03d}.npz")
            if os.path.exists(out):
                continue
            paths = [p for p in tess_s3.download(keys, lcdir) if p]
            rows = []
            for r in pool.imap_unordered(candidates_of, [(p, a.sde_min, 7.0, a.usp) for p in paths], chunksize=2):
                rows += r
            keep = {r["lc_file"] for r in rows}
            for p in paths:
                if os.path.basename(p) not in keep:
                    os.remove(p)
            save(rows, out)
            print(f"chunk {ci + 1}/{len(chunks)}: {len(rows)} candidates, {time.time() - t0:.0f} s", flush=True)

    parts = [np.load(f, allow_pickle=True) for f in sorted(glob.glob(os.path.join(chdir, "chunk*.npz")))]
    parts = [p for p in parts if len(p["x"])]
    merged = {k: np.concatenate([p[k] for p in parts]) for k in parts[0].files}
    merged["spoc_tce"] = np.isin(merged["tic"], L["dv_tics"])
    np.savez_compressed(os.path.join(sdir, "candidates.npz"), **merged)
    print(f"sector {a.sector}: {len(merged['x'])} candidates on {len(np.unique(merged['tic']))} stars "
          f"-> {os.path.join(sdir, 'candidates.npz')} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
