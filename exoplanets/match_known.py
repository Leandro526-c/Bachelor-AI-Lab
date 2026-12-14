# Cross-match sector targets with known transiting planets (Open Exoplanet Catalogue) by sky position
import sys, pandas as pd, numpy as np
from astropy.coordinates import SkyCoord; import astropy.units as u
t = pd.read_csv(sys.argv[1]).dropna(subset=["ra","dec"]); p = pd.read_csv(sys.argv[2]); out=sys.argv[3]
p = p[(p.method=="transit") & p.period.notna() & (p.status.str.contains("Confirmed"))]
ct = SkyCoord(t.ra.values*u.deg, t.dec.values*u.deg); cp = SkyCoord(p.ra.values*u.deg, p.dec.values*u.deg)
idx, sep, _ = cp.match_to_catalog_sky(ct)
ok = sep.arcsec < 15
m = p[ok].copy(); m["sep_arcsec"]=sep.arcsec[ok]; tt=t.iloc[idx[ok]].reset_index(drop=True)
for c in ["key","tic","tmag","teff","rstar"]: m[c]=tt[c].values
m.to_csv(out, index=False)
print(len(m), "known planets on", m.tic.nunique(), "stars; periods:", np.percentile(m.period,[0,50,90,100]).round(2))
print("P<13.5 d (>=2 transits in 27 d):", (m.period<13.5).sum())
