"""Compare search versions at EQUAL false-alarm rate: for each SDE threshold (>= the search threshold,
since weaker signals stop the iterative search), count recovered known planets and control stars
with at least one signal. Usage: level1_threshold_scan.py known.csv selection.csv name=results.csv ..."""
import sys, numpy as np, pandas as pd
known = pd.read_csv(sys.argv[1]); sel = pd.read_csv(sys.argv[2])
known = known[known.period < 13.5]
ctrl = sel[sel.group == "control"].tic
for arg in sys.argv[3:]:
    name, path = arg.split("=")
    b = pd.read_csv(path)
    print(f"== {name}")
    for thr in [9, 9.5, 10, 10.5, 11, 11.5, 12]:
        s = b[(b.sde >= thr) & (b.snr >= 7)]
        fa = s[s.tic.isin(ctrl)].tic.nunique() / len(ctrl)
        rec = sum(any(abs(c / k.period - 1) < 0.01 for c in s[s.tic == k.tic].period) for _, k in known.iterrows())
        print(f"  SDE >= {thr:4.1f}: recovered {rec:2d}/{len(known)}, control stars flagged {100*fa:4.1f} %")
