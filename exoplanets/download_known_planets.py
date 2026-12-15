"""Download the confirmed planets (NASA Exoplanet Archive, table pscomppars) with their TIC number and period.
Many confirmed planets found by ground surveys (WASP, HAT, NGTS, KELT...) or by radial velocities are not
TOIs, so the hunt must be compared with this table too.
Usage: python download_known_planets.py data/known_planets.csv
"""
import sys, urllib.request, urllib.parse

q = "select pl_name,hostname,tic_id,pl_orbper,pl_trandep,disc_year,discoverymethod from pscomppars"
url = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync?" + urllib.parse.urlencode({"query": q, "format": "csv"})
data = urllib.request.urlopen(url, timeout=300).read()
open(sys.argv[1], "wb").write(data)
print(data.count(b"\n") - 1, "confirmed planets written to", sys.argv[1])
