"""Level 2, exam on REAL labelled data: TOIs already decided by the astronomers (TFOPWG disposition).
Positives: CP (confirmed planet) and KP (known planet). Negatives: FP (false positive: in practice mostly
eclipsing binaries, blended or not, and other astrophysical impostors). For each TOI we take one 2-min
light curve from the first sectors where the star was observed, fold it at the CATALOGUE period and epoch,
and build the same views as for training. None of these stars is in the training pool (TOI hosts excluded).
Usage: python make_toi_test.py --toi data/toi.csv --folder data/toi_lc --out stocks/toi_test.npz --cores 12
"""
import argparse, os, sys
import numpy as np, pandas as pd
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tess_s3
import transit_search as ts
from make_stock import star_info
from views import make_views


def find_lc(tic, sectors):
    for s in sectors:
        k = tess_s3.list_keys(tess_s3.star_prefix(tic, s))
        if k:
            return k[0]
    return None


def one(args):
    row, path = args
    try:
        tic, rstar, tmag = star_info(path)
        t, f, _ = ts.load_lc(path)
        t, f = ts.detrend(t, f)
        P, t0, dur = row["pl_orbper"], row["pl_tranmid"] - 2457000.0, row["pl_trandurh"] / 24
        X, _, info = make_views(t, f, P, t0, dur, rstar, tmag)
        return dict(x=X, tic=int(row["tid"]), toi=float(row["toi"]), disp=row["tfopwg_disp"],
                    label=int(row["tfopwg_disp"] in ("CP", "KP")), period=P, depth=info["depth"], snr=info["snr"])
    except Exception as err:
        print("skip TOI", row["toi"], repr(err), flush=True)
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--toi", required=True)
    ap.add_argument("--folder", default="data/toi_lc")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sectors", type=int, nargs="+", default=list(range(1, 27)))
    ap.add_argument("--max_per_class", type=int, default=800)
    ap.add_argument("--cores", type=int, default=os.cpu_count())
    a = ap.parse_args()
    toi = pd.read_csv(a.toi)
    toi = toi[toi.tfopwg_disp.isin(["CP", "KP", "FP"]) & toi.pl_orbper.between(0.5, 13.5)
              & toi.pl_tranmid.notna() & (toi.pl_trandurh > 0)]
    rng = np.random.default_rng(3)
    parts = []
    for lab in (["CP", "KP"], ["FP"]):
        sub = toi[toi.tfopwg_disp.isin(lab)]
        parts.append(sub.iloc[rng.permutation(len(sub))[: 3 * a.max_per_class]])   # extra: not all have 2-min data
    toi = pd.concat(parts)
    print(f"looking for 2-min light curves of {len(toi)} decided TOIs...", flush=True)
    with ThreadPoolExecutor(16) as ex:
        keys = list(ex.map(lambda tic: find_lc(tic, a.sectors), toi.tid))
    toi = toi.assign(key=keys).dropna(subset=["key"])
    toi["label"] = toi.tfopwg_disp.isin(["CP", "KP"]).astype(int)
    toi = pd.concat([g.head(a.max_per_class) for _, g in toi.groupby("label")])
    print(f"{len(toi)} TOIs with 2-min data ({toi.label.sum()} planets, {(1 - toi.label).sum()} false positives)", flush=True)
    paths = tess_s3.download(list(toi.key), a.folder)
    jobs = [(r, p) for (_, r), p in zip(toi.iterrows(), paths) if p]
    with Pool(a.cores) as pool:
        rows = [r for r in pool.map(one, jobs) if r]
    keys = [k for k in rows[0] if k != "x"]
    np.savez_compressed(a.out, x=np.stack([r["x"] for r in rows]).astype(np.float16),
                        **{k: np.array([r[k] for r in rows]) for k in keys})
    print(f"{len(rows)} TOIs -> {a.out}")


if __name__ == "__main__":
    main()
