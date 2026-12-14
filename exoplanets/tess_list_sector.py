# List all 2-min SPOC light-curve keys (s_lc.fits) of one TESS sector on the public AWS bucket
import sys, re, urllib.request, urllib.parse
sector = int(sys.argv[1]); out = sys.argv[2]
base = "https://stpubdata.s3.amazonaws.com/"
prefix = f"tess/public/tid/s{sector:04d}/"
keys=[]; token=None
while True:
    q = {"list-type":"2","prefix":prefix,"max-keys":"1000"}
    if token: q["continuation-token"]=token
    xml = urllib.request.urlopen(base+"?"+urllib.parse.urlencode(q), timeout=60).read().decode()
    keys += [k for k in re.findall(r"<Key>([^<]*)</Key>", xml) if k.endswith("-s_lc.fits")]
    m = re.search(r"<NextContinuationToken>([^<]*)</NextContinuationToken>", xml)
    if not m: break
    token = m.group(1)
open(out,"w").write("\n".join(keys)+"\n")
print(sector, len(keys), "light curves")
