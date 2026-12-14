"""Level 1: does the classical search find the planets that are already known in this sector?

Inputs: search results (run_search.py), known planets matched to the sector (known_planets.py),
the selection file (which stars are planet hosts and which are the random control sample).
A known planet counts as recovered if a significant signal on its star has the same period
within 1 %. A signal at 1/2, 2, 1/3 or 3 times the period is counted separately as an alias.
"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, __import__("os").path.dirname(__file__))
from transit_search import SDE_MIN, SNR_MIN, PMAX

res, known, sel = (pd.read_csv(x) for x in sys.argv[1:4])
out = sys.argv[4]
res = res[res.get("error").isna()] if "error" in res else res
sig = res[(res.sde >= SDE_MIN) & (res.snr >= SNR_MIN)].copy()

RJ_RSUN = 0.10045
known["exp_depth"] = (known.radius_rj * RJ_RSUN / known.rstar) ** 2
known["searchable"] = known.period < PMAX
rows = []
for _, k in known.iterrows():
    s = sig[sig.tic == k.tic]
    status, best = "missed", None
    for _, c in s.iterrows():
        r = c.period / k.period
        if abs(r - 1) < 0.01:
            status, best = "recovered", c; break
        if any(abs(r - a) / a < 0.01 for a in (0.5, 2, 1/3, 3)):
            status, best = "alias", c
    allsig = res[res.tic == k.tic]
    rows.append(dict(name=k["name"], tic=k.tic, period=k.period, exp_depth=k.exp_depth,
                     tmag=k.tmag, searchable=k.searchable, status=status,
                     found_period=None if best is None else best.period,
                     found_sde=None if best is None else best.sde,
                     found_snr=None if best is None else best.snr,
                     top_period=allsig.period.iloc[0] if len(allsig) else None,
                     top_sde=allsig.sde.iloc[0] if len(allsig) else None))
r = pd.DataFrame(rows).sort_values(["searchable", "status", "exp_depth"], ascending=[False, True, False])
r.to_csv(out, index=False)

S = r[r.searchable]
print(f"Known planets in sample: {len(r)} ({len(S)} with P < {PMAX} d, i.e. >= 2 transits possible)")
for st in ["recovered", "alias", "missed"]:
    print(f"  {st:9s}: {np.sum(S.status == st):3d} / {len(S)}")
print("  long-period (P >= 13.5 d, out of scope of this search):", (~r.searchable).sum())
ctrl = sel[sel.group == "control"].tic
cs = sig[sig.tic.isin(ctrl)]
print(f"Control stars with >=1 significant signal: {cs.tic.nunique()} / {len(ctrl)} "
      f"({100 * cs.tic.nunique() / len(ctrl):.1f} %)")
hosts = sel[sel.group == "host"].tic
extra = sig[sig.tic.isin(hosts)]
matched = set(zip(r.tic, r.found_period.round(4)))
extra = extra[[ (t, round(p, 4)) not in matched for t, p in zip(extra.tic, extra.period)]]
print("Significant signals on host stars not matching a known planet:", len(extra))
