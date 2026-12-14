# Fetch only the primary FITS header of each light curve (HTTP Range) -> TIC, RA, Dec, Tmag, Teff, R*
import sys, csv, urllib.request
from concurrent.futures import ThreadPoolExecutor
from astropy.io import fits
keys = open(sys.argv[1]).read().split(); out = sys.argv[2]
base = "https://stpubdata.s3.amazonaws.com/"
def get(k):
    for _ in range(3):
        try:
            r = urllib.request.Request(base+k, headers={"Range":"bytes=0-11519"})
            b = urllib.request.urlopen(r, timeout=30).read()
            h = fits.Header.fromstring(b.decode("ascii","ignore"))
            return dict(key=k, tic=h.get("TICID"), ra=h.get("RA_OBJ"), dec=h.get("DEC_OBJ"),
                        tmag=h.get("TESSMAG"), teff=h.get("TEFF"), rstar=h.get("RADIUS"))
        except Exception as e: err=e
    return dict(key=k, tic=None)
with ThreadPoolExecutor(32) as ex: rows=list(ex.map(get, keys))
with open(out,"w",newline="") as f:
    w=csv.DictWriter(f, fieldnames=["key","tic","ra","dec","tmag","teff","rstar"]); w.writeheader(); w.writerows(rows)
print(len(rows), "headers,", sum(r["tic"] is None for r in rows), "failed")
