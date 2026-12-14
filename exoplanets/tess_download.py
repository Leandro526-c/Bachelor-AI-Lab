# Download SPOC 2-min light curves: all known-planet hosts + a random control sample (fixed seed)
import sys, os, pandas as pd, urllib.request
from concurrent.futures import ThreadPoolExecutor
targets, known, outdir, ncontrol = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
t = pd.read_csv(targets); k = pd.read_csv(known)
hosts = t[t.tic.isin(k.tic)]
ctrl = t[~t.tic.isin(k.tic)].sample(ncontrol, random_state=1)
sel = pd.concat([hosts.assign(group="host"), ctrl.assign(group="control")])
sel.to_csv(os.path.join(outdir, "selection.csv"), index=False)
def get(key):
    fn = os.path.join(outdir, os.path.basename(key))
    if os.path.exists(fn): return
    for attempt in range(5):
        try:
            urllib.request.urlretrieve("https://stpubdata.s3.amazonaws.com/"+key, fn+".part")
            os.replace(fn+".part", fn); return
        except Exception as e: err = e
    print("FAILED", key, err)
with ThreadPoolExecutor(8) as ex: list(ex.map(get, sel.key))
print(len(hosts), "hosts +", len(ctrl), "control downloaded")
