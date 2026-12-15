"""Level 3, step 2: score the hunt candidates with the jury (six judges + meta-judge of level 2) and compare
them with what is already known:
  - TOI table (same star and same period, or 1/2, 2, 1/3, 3 times it) -> known TOI;
  - TOI on the same star but another period -> TOI host, possibly a new signal in a known system;
  - ExoFOP community TOIs (CTOIs), if the download works;
  - SPOC threshold-crossing event on the star in this sector (signal already found by the NASA pipeline).
Writes results_hunt/sXXXX_candidates.csv, sorted by the meta-judge probability.
Usage: python hunt_score.py --sector 109 --folder data/hunt --toi data/toi.csv --models models_vet --level2 results_level2
"""
import argparse, json, os, sys, urllib.request
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluate_vetter import load_model, meta_prob
from train_vetter import predict

CTOI_URL = "https://exofop.ipac.caltech.edu/tess/download_ctoi.php?sort=ctoi&output=csv"


def period_match(p, q, tol=0.01):
    if not (np.isfinite(q) and q > 0):          # missing or zero period in a catalogue (e.g. single transits)
        return False
    return any(abs(p / q - r) / r < tol for r in (1, 0.5, 2, 1 / 3, 3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sector", type=int, required=True)
    ap.add_argument("--folder", default="data/hunt")
    ap.add_argument("--toi", default="data/toi.csv")
    ap.add_argument("--ctoi", default="data/ctoi.csv")
    ap.add_argument("--known_planets", default="data/known_planets.csv", help="from download_known_planets.py")
    ap.add_argument("--models", default="models_vet")
    ap.add_argument("--level2", default="results_level2")
    ap.add_argument("--out", default="results_hunt")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--ref_period", type=float, nargs=2, default=[0.0, 13.5],
                    help="period range of the sector TOIs used for the recovery check (USP hunt: 0 0.55)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    d = np.load(os.path.join(a.folder, f"s{a.sector:04d}", "candidates.npz"), allow_pickle=True)

    mj = np.load(os.path.join(a.level2, "meta_judge.npz"), allow_pickle=True)
    jury = list(mj["jury"])
    S = []
    for name in jury:
        model, chans, _ = load_model(os.path.join(a.models, f"{name}.pt"))
        S.append(predict(model, torch.tensor(d["x"][:, chans].astype(np.float32))))
    prob = meta_prob(np.c_[S].T, (mj["mu"], mj["sd"], mj["w"]))
    # Threshold 0.5 (the natural threshold of a classifier trained on balanced classes): in sector 1 it kept the
    # same number of known planets as the classical search (29/39) with 2 alerts on 1,000 control stars instead
    # of 25 (level-2 results, notebook 2026-12-15). The equal-alert threshold of level 2 (0.0025) lets far
    # too many candidates through for a hunt; it is kept in the summary for reference only.
    summary = json.load(open(os.path.join(a.level2, "summary.json")))
    thr = a.threshold
    thr_equal = summary.get("sector1", {}).get("judges_equal_alerts", {}).get("threshold", np.nan)

    c = pd.DataFrame({k: d[k] for k in d.files if k != "x"})
    c["meta"] = prob
    for j, name in enumerate(jury):
        c[name] = S[j]
    c["passes_jury"] = c.meta >= thr
    c["rp_earth"] = np.sqrt(np.clip(c.depth, 0, None)) * c.rstar.fillna(1.0) * 109.1

    toi = pd.read_csv(a.toi)
    if not os.path.exists(a.ctoi):
        try:
            urllib.request.urlretrieve(CTOI_URL, a.ctoi)
        except Exception as err:
            print("CTOI download failed:", err)
    ctoi = pd.read_csv(a.ctoi) if os.path.exists(a.ctoi) else pd.DataFrame(columns=["TIC ID", "Period (days)", "CTOI"])
    known, host, ctoi_m = [], [], []
    for _, r in c.iterrows():
        t = toi[toi.tid == r.tic]
        m = t[[period_match(r.period, q) for q in t.pl_orbper.fillna(-1)]]
        known.append(";".join(f"TOI-{x} ({dsp})" for x, dsp in zip(m.toi, m.tfopwg_disp)) if len(m) else "")
        host.append(";".join(f"TOI-{x}" for x in t.toi) if len(t) and not len(m) else "")
        cc = ctoi[ctoi["TIC ID"] == r.tic] if "TIC ID" in ctoi else ctoi.iloc[:0]
        cm = cc[[period_match(r.period, q) for q in pd.to_numeric(cc.get("Period (days)", pd.Series(dtype=float)), errors="coerce").fillna(-1)]]
        ctoi_m.append(";".join(f"CTOI-{x}" for x in cm.get("CTOI", [])) if len(cm) else "")
    c["known_toi"], c["toi_host_other_period"], c["ctoi"] = known, host, ctoi_m
    # confirmed planets (many are not TOIs: ground surveys, radial velocities)
    kp = pd.read_csv(a.known_planets) if os.path.exists(a.known_planets) else pd.DataFrame(columns=["tic_id", "pl_name", "pl_orbper"])
    kp["tic"] = pd.to_numeric(kp.tic_id.astype(str).str.replace("TIC", "").str.strip(), errors="coerce")
    kp_same, kp_host = [], []
    for _, r in c.iterrows():
        k = kp[kp.tic == r.tic]
        m = k[[period_match(r.period, q) for q in pd.to_numeric(k.pl_orbper, errors="coerce").fillna(-1)]]
        kp_same.append(";".join(m.pl_name) if len(m) else "")
        kp_host.append(";".join(k.pl_name) if len(k) and not len(m) else "")
    c["known_planet"], c["planet_host_other_period"] = kp_same, kp_host
    c["new"] = (c.known_toi == "") & (c.ctoi == "") & (c.known_planet == "")
    c = c.sort_values("meta", ascending=False)
    out = os.path.join(a.out, f"s{a.sector:04d}_candidates.csv")
    c.to_csv(out, index=False)

    J = c[c.passes_jury]
    print(f"sector {a.sector}: {len(c)} BLS candidates (SDE >= 7) on {c.tic.nunique()} stars; "
          f"{len(J)} pass the jury (threshold {thr:.3f}); of these {int((J.known_toi != '').sum())} are known TOIs, "
          f"{int((J.ctoi != '').sum())} CTOIs, {int((J.known_planet != '').sum())} confirmed planets, {int(J.new.sum())} new ({int((J.new & J.spoc_tce).sum())} on stars with a SPOC TCE)")
    # recovery check on real data: TOIs of the searched stars (not false positives), P < 13.5 d
    listing = json.load(open(os.path.join(a.folder, f"s{a.sector:04d}", "listing.json")))
    tics = {int(k.split("-")[-3]) for k in listing["lc"]}
    ref = toi[toi.tid.isin(tics) & ~toi.tfopwg_disp.isin(["FP", "FA"]) & toi.pl_orbper.between(*a.ref_period)]
    def recovered(sub):
        return sum(any(period_match(p, q.pl_orbper) for p in sub[sub.tic == q.tid].period) for _, q in ref.iterrows())
    rec = dict(n_toi=len(ref), jury=recovered(J), bls_sde9=recovered(c[(c.sde >= 9) & (c.snr_bls >= 7)]),
               bls_sde7=recovered(c))
    print(f"TOIs of this sector's stars ({a.ref_period[0]}-{a.ref_period[1]} d, not FP/FA): {rec['n_toi']}; found by BLS SDE>=9: {rec['bls_sde9']}, "
          f"BLS SDE>=7: {rec['bls_sde7']}, BLS SDE>=7 + jury: {rec['jury']}")
    json.dump(rec | dict(n_candidates=len(c), n_pass=len(J), n_new_pass=int(J.new.sum()), threshold=thr,
                         n_pass_equal_alert_threshold=int((c.meta >= thr_equal).sum()) if np.isfinite(thr_equal) else None),
              open(os.path.join(a.out, f"s{a.sector:04d}_summary.json"), "w"), indent=1)
    print("written", out)


if __name__ == "__main__":
    main()
