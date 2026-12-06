"""
Step 5 (bonus): quick comparison with the 100 histos of the first challenge and the black box.

As the professor said: the new publication (Bump_Generation) corrects the errors of the first one, so
these 100 histos are NO LONGER the reference. We only look at them to compare with the old score (92%).
Warning: the networks learned on Bump_Generation backgrounds (up to 10⁶ events per bin),
whereas these histos have 15 to 4,500: it is an "out of distribution" test.

    python compare_real.py --training ../bump-hunt/donnees/training.csv --black_box ../bump-hunt/donnees/black_box.csv
"""
import argparse
import pickle

import numpy as np
import pandas as pd

from add_backgrounds import gp_one_histo
from judges import compute_judges, features, load_models


def read(csv):
    df = pd.read_csv(csv)
    ids = list(dict.fromkeys(df["hist_id"]))
    M = len(ids)
    pad = int(df.groupby("hist_id").size().max())     # padding to the longest histo, not to a fixed size
    counts = np.zeros((M, pad), np.float32)
    mask = np.zeros((M, pad), bool)
    label = np.zeros(M, np.int8)
    for i, h in enumerate(ids):
        d = df[df.hist_id == h]
        n = d["counts"].to_numpy()
        counts[i, :len(n)], mask[i, :len(n)] = n, True
        if "label" in d:
            label[i] = d["label"].iloc[0]
    nb = mask.sum(1).astype(np.int16)
    gp = np.zeros_like(counts)
    for i in range(M):
        gp[i, :nb[i]] = gp_one_histo((counts[i, :nb[i]], 0.05))
    return ids, dict(counts=counts, mask=mask, label=label, nbins=nb, gp_bkg=gp)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--training", required=True)
    p.add_argument("--black_box", required=True)
    p.add_argument("--models", default="models")
    p.add_argument("--results", default="results")
    args = p.parse_args()

    with open(f"{args.results}/meta_judge.pkl", "rb") as f:
        mj = pickle.load(f)
    models = {k: v for k, v in {**load_models(args.models), **load_models(args.models, "*_lineage*.pt")}.items()
              if k in mj["names"]}

    for csv_name, csv in (("100 histos of the first challenge", args.training), ("black box", args.black_box)):
        ids, s = read(csv)
        zs, _, _ = compute_judges(s, models)
        X = features(zs, s["mask"], mj["names"], mj.get("rich", False))
        proba = mj["meta"].predict_proba(X)[:, 1]
        print(f"\n=== {csv_name} ===")
        if csv_name.startswith("100"):
            for n in mj["names"]:
                zm = np.where(s["mask"], zs[n], -np.inf).max(1)
                print(f"  {n:8s}: {((zm > mj['thresholds'][n]) == s['label'].astype(bool)).mean():.0%}")
            print(f"  meta-judge: {((proba > mj['threshold_meta']) == s['label'].astype(bool)).mean():.0%}"
                  f"   (reminder: old likelihood scan 92%)")
        else:
            for h, pr in zip(ids, proba):
                print(f"  {h}: P(bump) = {pr:.2f}  ->  {'BUMP' if pr > mj['threshold_meta'] else 'background only'}")


if __name__ == "__main__":
    main()
