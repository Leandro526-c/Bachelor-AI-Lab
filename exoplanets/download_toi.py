"""Download the official TESS Objects of Interest (TOI) table from the NASA Exoplanet Archive (TAP service).
Columns kept: TIC, TOI number, TFOPWG disposition (CP/KP = confirmed/known planet, PC = planet candidate,
APC = ambiguous, FP/FA = false positive/false alarm), period, epoch, duration, depth, star radius, magnitude.
Usage: python download_toi.py data/toi.csv
"""
import sys, urllib.request, urllib.parse

cols = "tid,toi,tfopwg_disp,pl_orbper,pl_tranmid,pl_trandurh,pl_trandep,pl_rade,st_rad,st_tmag,ra,dec,sectors"
url = ("https://exoplanetarchive.ipac.caltech.edu/TAP/sync?"
       + urllib.parse.urlencode({"query": f"select {cols} from toi", "format": "csv"}))
data = urllib.request.urlopen(url, timeout=300).read()
open(sys.argv[1], "wb").write(data)
print(data.count(b"\n") - 1, "TOIs written to", sys.argv[1])
