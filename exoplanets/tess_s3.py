"""Small helpers for the public AWS copy of the TESS archive (bucket stpubdata, no account needed)."""
import os, re, urllib.request, urllib.parse
from concurrent.futures import ThreadPoolExecutor

BASE = "https://stpubdata.s3.amazonaws.com/"


def list_keys(prefix, suffix="-s_lc.fits"):
    keys, token = [], None
    while True:
        q = {"list-type": "2", "prefix": prefix, "max-keys": "1000"}
        if token:
            q["continuation-token"] = token
        for attempt in range(5):
            try:
                xml = urllib.request.urlopen(BASE + "?" + urllib.parse.urlencode(q), timeout=60).read().decode()
                break
            except Exception:
                if attempt == 4:
                    raise
        keys += [k for k in re.findall(r"<Key>([^<]*)</Key>", xml) if k.endswith(suffix)]
        m = re.search(r"<NextContinuationToken>([^<]*)</NextContinuationToken>", xml)
        if not m:
            return keys
        token = m.group(1)


def list_sector(sector):
    """All 2-min SPOC light curves of a sector."""
    return list_keys(f"tess/public/tid/s{sector:04d}/")


def star_prefix(tic, sector):
    """Folder of one star in one sector: the 16-digit TIC split in 4 groups of 4."""
    s = f"{int(tic):016d}"
    return f"tess/public/tid/s{sector:04d}/{s[0:4]}/{s[4:8]}/{s[8:12]}/{s[12:16]}/"


def tic_of(key):
    m = re.search(r"-(\d{16})-", key)
    return int(m.group(1)) if m else None


def download(keys, folder, threads=16):
    """Download keys into folder (skips files already there). Returns the local paths (None if failed)."""
    os.makedirs(folder, exist_ok=True)

    def get(key):
        fn = os.path.join(folder, os.path.basename(key))
        if os.path.exists(fn):
            return fn
        for attempt in range(5):
            try:
                urllib.request.urlretrieve(BASE + key, fn + ".part")
                os.replace(fn + ".part", fn)
                return fn
            except Exception:
                pass
        print("FAILED", key, flush=True)
        return None

    with ThreadPoolExecutor(threads) as ex:
        return list(ex.map(get, keys))
