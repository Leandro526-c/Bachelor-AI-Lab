"""Level 2: choose and download the pool of real stars used to build the training examples.
Random 2-min targets of the given sectors (not the test sector 1), WITHOUT any TOI host, so that the
"noise" examples contain as few real planets as possible. Split by star into train and validation lists.
Usage: python make_pool.py --sectors 2 3 4 5 --n 8000 --toi data/toi.csv --folder data/pool --out data/pool
"""
import argparse, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tess_s3

ap = argparse.ArgumentParser()
ap.add_argument("--sectors", type=int, nargs="+", default=[2, 3, 4, 5])
ap.add_argument("--n", type=int, default=8000)
ap.add_argument("--toi", required=True)
ap.add_argument("--folder", default="data/pool")
ap.add_argument("--out", default="data/pool")
ap.add_argument("--val_fraction", type=float, default=0.15)
ap.add_argument("--seed", type=int, default=7)
a = ap.parse_args()

toi_tics = set(pd.read_csv(a.toi).tid.astype("int64"))
keys = []
for s in a.sectors:
    k = tess_s3.list_sector(s)
    print(f"sector {s}: {len(k)} light curves", flush=True)
    keys += k
seen, pool = set(), []
for k in keys:                                  # one light curve per star (first sector where it appears)
    tic = tess_s3.tic_of(k)
    if tic in toi_tics or tic in seen:
        continue
    seen.add(tic)
    pool.append(k)
rng = np.random.default_rng(a.seed)
pool = list(rng.choice(pool, size=min(a.n, len(pool)), replace=False))
print(f"{len(pool)} stars chosen (TOI hosts removed), downloading...", flush=True)
paths = [p for p in tess_s3.download(pool, a.folder) if p]
rng.shuffle(paths)
n_val = int(a.val_fraction * len(paths))
open(a.out + "_val.txt", "w").write("\n".join(paths[:n_val]) + "\n")
open(a.out + "_train.txt", "w").write("\n".join(paths[n_val:]) + "\n")
print(f"{len(paths) - n_val} train stars, {n_val} validation stars")
