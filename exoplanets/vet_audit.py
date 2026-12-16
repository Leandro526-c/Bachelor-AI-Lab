"""Audit of the vetting (vet_candidates.py) on signals whose nature we know, and re-vetting of the new signals.
Added 16 Dec after Leandro asked whether the absence of candidates came from the model or from the vetting.

--which known: every jury-approved signal that matches a confirmed planet at its period; a good vetting should
               reject almost none of them (each rejection is a false rejection).
--which new:   every jury-approved signal that matches no TOI, community TOI or confirmed planet (the signals the
               hunt is about), to compare the verdicts with those of the earlier vetting run.
The checks are exactly those of vet_candidates.py (checks_with_period_fix, other_sectors, verdict); the light curves
are streamed from the public TESS archive copy (S3) and deleted after use. No vetting sheet is drawn.
Usage: python vet_audit.py --results results_hunt --sectors 107 108 109 --which known --out results_vet_audit/known_normal.csv [--usp]
"""
import argparse, os, sys, shutil, tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vet_candidates as vc, tess_s3, usp_search as us


def vet_row(r, tmp):
    d = tempfile.mkdtemp(dir=tmp)
    base = dict(tic=int(r.tic), sector=int(r.sector), period_bls=float(r.period), known_planet=r.get("known_planet", ""),
                known_toi=r.get("known_toi", ""), host=";".join(str(r.get(c, "") or "") for c in ("toi_host_other_period", "planet_host_other_period")).strip(";").replace("nan", ""),
                tmag=float(r.tmag), snr=float(r.snr), meta=float(r.meta))
    try:
        p = tess_s3.download([tess_s3.star_prefix(r.tic, r.sector) + r.lc_file], d, threads=1)[0]
        if p is None:
            return {**base, "verdict": "error: download failed"}
        ck, _, r = vc.checks_with_period_fix(p, r)
        others, has_dv, dvp = vc.other_sectors(r.tic, int(r.sector), r.period, r.duration, ck["depth"], os.path.join(d, "other"))
        rp = np.sqrt(max(ck["depth"], 0)) * (r.rstar if np.isfinite(r.rstar) else 1.0) * vc.R_EARTH_PER_RSUN
        r = r.copy(); r["spoc_same"] = any(any(abs(r.period / q - k) / k < 0.01 for k in (1, 0.5, 2, 1 / 3, 3)) for q in dvp if q > 0)
        v, _ = vc.verdict(ck, rp, others, r)
        keep = ("depth", "depth_err", "red_noise_factor", "odd_even_sigma", "odd_even_frac", "secondary_sigma", "secondary_frac",
                "centroid_sigma", "source_offset_pix", "crowdsap", "n_transits", "every_k", "every_k_sigma")
        return {**base, "period": float(r.period), "period_factor": float(r.period_factor), "rp": float(rp),
                "spoc_same": bool(r.spoc_same), **{f"vet_{k}": ck.get(k) for k in keep}, "verdict": v,
                "other_sectors": "; ".join(f"s{o['sector']}:SNR{o['snr']:.1f}/exp{o['expected_snr']:.1f}" for o in others)}
    except Exception as err:
        return {**base, "verdict": f"error: {err!r}"[:200]}
    finally:
        shutil.rmtree(d, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results_hunt")
    ap.add_argument("--sectors", type=int, nargs="+", default=[107, 108, 109])
    ap.add_argument("--which", choices=["known", "new"], default="known")
    ap.add_argument("--usp", action="store_true")
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=12)
    a = ap.parse_args()
    if a.usp:      # same settings as vet_candidates.py --usp
        vc.MODE.update(window=us.WINDOW, bin_min=us.BIN_MIN, dur_max=0.9 * us.DURATIONS.max(), centroid_max=4.0)
    parts = []
    for s in a.sectors:
        c = pd.read_csv(os.path.join(a.results, f"s{s:04d}_candidates.csv")); c["sector"] = s
        sel = c.passes_jury & (c.known_planet.notna() if a.which == "known" else c.new)
        parts.append(c[sel])
    K = pd.concat(parts, ignore_index=True)
    print(f"{len(K)} jury-approved {a.which} signals in sectors {a.sectors}", flush=True)
    tmp = tempfile.mkdtemp(prefix="vet_audit_")
    rows = []
    with ThreadPoolExecutor(a.threads) as ex:
        for i, f in enumerate(as_completed([ex.submit(vet_row, r, tmp) for _, r in K.iterrows()]), 1):
            rows.append(f.result())
            if i % 25 == 0 or i == len(K):
                print(f"  {i}/{len(K)}", flush=True)
    shutil.rmtree(tmp, ignore_errors=True)
    R = pd.DataFrame(rows).sort_values(["sector", "tic"])
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    R.to_csv(a.out, index=False)
    cat = R.verdict.str.split(r"[:(]").str[0].str.strip()
    print(cat.value_counts().to_string())
    print(R[R.verdict.str.startswith("rejected")].verdict.str.slice(0, 60).value_counts().to_string())
    print("written", a.out)


if __name__ == "__main__":
    main()
