"""
Level 1 of the real-data exploration: can the jury "rediscover" known particles in a REAL spectrum,
and with how little data compared with the classical scans?

Data: CMS Open Data dimuon spectrum (real_data/cms2011_dimuon_fine.csv, 2000 bins of equal width in ln M).
Known resonances in it: J/psi, psi(2S), the Upsilon family (1S, 2S, 3S) and the Z boson.

Method
  1. Rebin to coarse bins of 4 fine bins (width 0.0082 in ln M), so that the mass resolution of the narrow
     resonances is about 1 bin, like the 1-bin Gaussian bumps the judges were trained on.
  2. Cut windows of 60 coarse bins (inside the 30-200 bins seen in training):
       - one "target" window per resonance, chosen so that the resonance is not at the edges and the
         other known resonances are outside the window (the Upsilon family is one target);
       - "control" windows where no resonance is known (they measure false alarms on real data).
  3. Less data: binomial thinning of the counts with a fraction f (keeping each event with probability f
     is exactly what a smaller data set would give), `--replicas` independent thinnings per fraction.
  4. Judges: the adapted jury (models_challenge, meta-judge of results_challenge2), S_poly, and optionally
     the old likelihood scan of the first challenge (`--old_scan`, slow).
  5. A resonance counts as found when the method says BUMP for its window AND the position it gives is
     within +-3 coarse bins (about 2.5 % in mass) of the known mass (any of the three for the Upsilons).

    python real_spectra.py --spectrum ../real_data/cms2011_dimuon_fine.csv --old_scan --cores 12
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

REBIN = 4
WINDOW = 60
TOLERANCE = 3          # coarse bins
EDGE = 3               # positions closer than this to the window edges are not trusted (old scan rule)
# PDG masses (GeV)
RESONANCES = {"J/psi": [3.0969], "psi(2S)": [3.6861], "Upsilon(1S,2S,3S)": [9.4603, 10.0233, 10.3552], "Z": [91.1876]}
# first coarse bin of each window (see the docstring for how they were chosen)
TARGETS = {"J/psi": 10, "psi(2S)": 60, "Upsilon(1S,2S,3S)": 160, "Z": 430}
CONTROLS = {"control 4.2-6.8 GeV": 90, "control 13-21 GeV": 230, "control 21-35 GeV": 290, "control 35-57 GeV": 350}
FRACTIONS = [1.0, 0.5, 0.3, 0.2, 0.15, 0.1, 0.07, 0.05, 0.03, 0.02, 0.01]


def read_spectrum(path):
    import pandas as pd
    d = pd.read_csv(path, comment="#")
    return d["m_low_GeV"].to_numpy(), d["m_high_GeV"].to_numpy(), d["events"].to_numpy(np.int64)


def rebin(lo, hi, n, k):
    L = len(n) // k * k
    return lo[:L:k], hi[k - 1:L:k], n[:L].reshape(-1, k).sum(1)


def make_stock(windows, pad=200):
    from add_backgrounds import gp_one_histo
    M = len(windows)
    counts = np.zeros((M, pad), np.float32)
    mask = np.zeros((M, pad), bool)
    gp = np.zeros((M, pad), np.float32)
    for i, w in enumerate(windows):
        counts[i, :len(w)], mask[i, :len(w)] = w, True
        gp[i, :len(w)] = gp_one_histo((w, 0.05))
    return dict(counts=counts, mask=mask, label=np.zeros(M, np.int8), nbins=mask.sum(1).astype(np.int16), gp_bkg=gp)


def run_jury(windows, models, mj):
    from judges import compute_judges, features
    s = make_stock(windows)
    zs, _, _ = compute_judges(s, models)
    X = features(zs, s["mask"], mj["names"], mj.get("rich", False))
    proba = mj["meta"].predict_proba(X)[:, 1]
    argmax = np.stack([np.where(s["mask"], zs[n], -np.inf).argmax(1) for n in mj["names"]], 1)
    consensus = np.median(argmax, 1)
    zp = np.where(s["mask"], zs["S_poly"], -np.inf)
    return dict(meta_p=proba, meta_pos=consensus, poly_z=zp.max(1), poly_pos=zp.argmax(1))


def old_scan_one(w):
    from old_scan import one_histo
    Z, m, _, _ = one_histo((np.asarray(w, float), 0.0, float(len(w))))
    return Z, m - 0.5                                  # position in bin-index units (centre of bin j = j)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--spectrum", default="../real_data/cms2011_dimuon_fine.csv")
    p.add_argument("--models", default="models_challenge")
    p.add_argument("--results", default="results_challenge2")
    p.add_argument("--replicas", type=int, default=30)
    p.add_argument("--fractions", type=float, nargs="*", default=FRACTIONS)
    p.add_argument("--old_scan", action="store_true", help="also run the old likelihood scan (~2 s per histo per core)")
    p.add_argument("--cores", type=int, default=os.cpu_count())
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results_real")
    args = p.parse_args()

    from judges import load_models
    with open(f"{args.results}/meta_judge.pkl", "rb") as f:
        mj = pickle.load(f)
    models = {k: v for k, v in load_models(args.models).items() if k in mj["names"]}

    lo, hi, fine = read_spectrum(args.spectrum)
    clo, chi, coarse = rebin(lo, hi, fine, REBIN)
    centre = np.sqrt(clo * chi)
    lnc = np.log(centre)
    width = np.log(chi[0] / clo[0])
    pos_of = lambda m: (np.log(m) - lnc[0]) / width   # coarse-bin index of a mass
    windows = {**TARGETS, **CONTROLS}
    names = list(windows)
    rng = np.random.default_rng(args.seed)
    out = Path(args.out)
    out.mkdir(exist_ok=True)

    # ---- 1. blind sliding scan of the full spectrum (all data) ----------------------------------
    starts = list(range(0, len(coarse) - WINDOW + 1, 15))
    blind = run_jury([coarse[a:a + WINDOW] for a in starts], models, mj)
    blind_rows = []
    for i, a in enumerate(starts):
        k = int(round(blind["meta_pos"][i]))
        blind_rows.append(dict(window_GeV=[float(clo[a]), float(chi[a + WINDOW - 1])], p_bump=float(blind["meta_p"][i]),
                               bump=bool(blind["meta_p"][i] > mj["threshold_meta"]), position_GeV=float(centre[a + k]),
                               at_edge=bool(k < EDGE or k > WINDOW - 1 - EDGE)))

    # ---- 2. thinned replicas -------------------------------------------------------------------
    rows = []
    t0 = time.time()
    for f in args.fractions:
        R = 1 if f == 1.0 else args.replicas
        batch, keys = [], []
        for r in range(R):
            thin = coarse if f == 1.0 else rng.binomial(coarse, f)
            for nm in names:
                a = windows[nm]
                batch.append(thin[a:a + WINDOW].astype(np.float32))
                keys.append((f, r, nm))
        res = run_jury(batch, models, mj)
        old = None
        if args.old_scan:
            with ProcessPoolExecutor(args.cores) as ex:
                old = list(ex.map(old_scan_one, batch, chunksize=4))
        for i, (f_, r, nm) in enumerate(keys):
            a = windows[nm]
            true = [pos_of(m) - a for m in RESONANCES.get(nm, [])]
            near = lambda x: bool(bool(true) and EDGE <= x <= WINDOW - 1 - EDGE and min(abs(x - t) for t in true) <= TOLERANCE)
            row = dict(fraction=f_, replica=r, window=nm, events=int(batch[i].sum()),
                       meta_p=float(res["meta_p"][i]), meta_pos=float(res["meta_pos"][i]),
                       meta_bump=bool(res["meta_p"][i] > mj["threshold_meta"]),
                       poly_z=float(res["poly_z"][i]), poly_pos=int(res["poly_pos"][i]),
                       poly_bump=bool(res["poly_z"][i] > mj["thresholds"]["S_poly"]))
            row["meta_found"] = row["meta_bump"] and near(row["meta_pos"])
            row["poly_found"] = row["poly_bump"] and near(row["poly_pos"])
            if old is not None:
                row["old_z"], row["old_pos"] = float(old[i][0]), float(old[i][1])
                row["old_bump"] = row["old_z"] > 3.5
                row["old_found"] = row["old_bump"] and near(row["old_pos"])
            rows.append(row)
        print(f"fraction {f:5.2f}: {R} replicas x {len(names)} windows done ({time.time() - t0:.0f} s)", flush=True)

    # ---- 3. summary ----------------------------------------------------------------------------
    methods = ["meta", "poly"] + (["old"] if args.old_scan else [])
    label = {"meta": "meta-judge", "poly": "S_poly", "old": "old scan (Z > 3.5)"}
    summary = {}
    for nm in names:
        summary[nm] = {}
        for f in args.fractions:
            sel = [r for r in rows if r["window"] == nm and r["fraction"] == f]
            key = "found" if nm in TARGETS else "bump"
            summary[nm][f] = {m: float(np.mean([r[f"{m}_{key}"] for r in sel])) for m in methods}
            summary[nm][f]["events"] = float(np.mean([r["events"] for r in sel]))
    json.dump(dict(blind_scan=blind_rows, summary={k: {str(f): v for f, v in d.items()} for k, d in summary.items()},
                   rows=rows, settings=vars(args)), open(out / "real_spectra.json", "w"), indent=1)

    lines = ["# Rediscovering known resonances in the CMS 2011 dimuon spectrum", "",
             "Fraction of replicas in which each method finds the resonance (targets) or raises a false alarm (controls).", ""]
    for nm in names:
        lines += [f"## {nm}", "", "| fraction of data | events in window | " + " | ".join(label[m] for m in methods) + " |",
                  "| --- | --- | " + " | ".join("---" for _ in methods) + " |"]
        for f in args.fractions:
            s = summary[nm][f]
            lines.append(f"| {f:g} | {s['events']:.0f} | " + " | ".join(f"{100 * s[m]:.0f}%" for m in methods) + " |")
        lines.append("")
    lines += ["## Blind scan of the full spectrum (all data, windows of 60 bins, step 15)", "",
              "| window (GeV) | P(bump) | verdict | position (GeV) |", "| --- | --- | --- | --- |"]
    for b in blind_rows:
        lines.append(f"| {b['window_GeV'][0]:.2f}-{b['window_GeV'][1]:.2f} | {b['p_bump']:.2f} | "
                     f"{('BUMP (at the window edge)' if b['at_edge'] else 'BUMP') if b['bump'] else '-'} | {b['position_GeV']:.2f} |")
    (out / "real_spectra.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
