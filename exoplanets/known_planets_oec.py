# Parse the Open Exoplanet Catalogue (GitHub mirror, systems.xml.gz) into a flat CSV of planets
import gzip, sys, csv
import xml.etree.ElementTree as ET
from astropy.coordinates import Angle
import astropy.units as u
src, out = sys.argv[1], sys.argv[2]
root = ET.parse(gzip.open(src)).getroot()
rows=[]; years=[]
def num(e, tag):
    x = e.find(tag)
    if x is None or x.text is None: return ''
    try: return float(x.text)
    except: return ''
for sysm in root.iter('system'):
    ra = sysm.findtext('rightascension'); de = sysm.findtext('declination')
    if not ra or not de: continue
    try:
        rad = Angle(ra, unit=u.hourangle).deg; ded = Angle(de, unit=u.deg).deg
    except Exception: continue
    for pl in sysm.iter('planet'):
        y = num(pl,'discoveryyear')
        if y!='': years.append(y)
        rows.append(dict(name=pl.findtext('name'), ra=rad, dec=ded,
            period=num(pl,'period'), transittime=num(pl,'transittime'),
            radius_rj=num(pl,'radius'), method=pl.findtext('discoverymethod') or '',
            status=pl.findtext('list') or '', year=y,
            names='|'.join(n.text for n in pl.findall('name') if n.text)))
with open(out,'w',newline='') as f:
    w=csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
import collections
print(len(rows), 'planets; transit:', sum(r['method']=='transit' for r in rows))
print('by year', sorted(collections.Counter(int(y) for y in years if y!='').items())[-6:])
print('TOI-named', sum('TOI' in r['names'] for r in rows))
