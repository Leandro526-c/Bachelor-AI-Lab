"""
Skim of CMS Open Data NanoAOD: keeps only events with at least 4 muons, reading the files over HTTP
(only the needed branches are transferred) and writing one small .npz per input file.

Data: CMS 2016 proton collisions at 13 TeV, runs G and H, MuOnia primary dataset (records 30527 and 30560,
38 files, 54 GB in total). Only luminosity sections certified good for muon physics are kept
(Cert_271036-284044_13TeV_Legacy2016_Collisions16_JSON_MuonPhys.txt, record 14221).

Run on the compute PC (the cloud session cannot reach opendata.cern.ch):
    pip install uproot awkward fsspec aiohttp requests
    python skim_4mu.py --max_files 1          # quick test on one file
    python skim_4mu.py --workers 4            # everything; restart-safe (files already done are skipped)

If reading over HTTP fails for a file, it is downloaded to a temporary file, read, then deleted (--keep_downloads
to keep it).
"""
import argparse
import json
import os
import re
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import requests

PORTAL = "https://opendata.cern.ch"
GOOD_LUMIS = PORTAL + "/record/14221/files/Cert_271036-284044_13TeV_Legacy2016_Collisions16_JSON_MuonPhys.txt"
MUON_FIELDS = ["pt", "eta", "phi", "mass", "charge", "softId", "looseId", "mediumId", "isGlobal", "isTracker",
               "dxy", "dz", "pfRelIso04_all"]
EVENT_FIELDS = ["run", "luminosityBlock", "event", "PV_npvs"]
TRIGGER = re.compile(r"^HLT_(Dimuon|Trimuon|Mu\d+_.*(Jpsi|Upsilon|TkMu)|.*Jpsi|.*Upsilon|.*Quarkonium)")


def file_list_bundled(path):
    """The 38 MuOnia 2016 files (records 30527, 30560), listed in muonia2016_files.txt (the portal API sometimes does not answer)."""
    paths = [l.strip() for l in open(path) if l.strip()]
    return "bundled list", [(PORTAL + p, 0) for p in paths]


def file_list(record):
    meta = requests.get(f"{PORTAL}/api/records/{record}", headers={"Accept": "application/json"}, timeout=60).json()["metadata"]
    out = []
    for idx in meta["_file_indices"]:
        for f in idx["files"]:
            path = f["uri"].replace("root://eospublic.cern.ch/", "")
            out.append((PORTAL + path, int(f["size"])))
    return meta["title"], out


def good_lumi_mask(cache=str(Path(__file__).with_name("good_lumis_2016_muonphys.json"))):
    """Certified luminosity sections. A copy of record 14221 (SHA-256 of the compact JSON 1ce5caa1...e71127) is kept next
    to this script; the portal is only asked if that file is missing."""
    if Path(cache).exists():
        cert = json.load(open(cache))
    else:
        for attempt in range(5):
            r = requests.get(GOOD_LUMIS, timeout=60)
            try:
                cert = r.json()
                break
            except ValueError:
                time.sleep(10 * (attempt + 1))
        else:
            raise SystemExit("The portal did not return the certified-lumi list (not JSON). Wait a few minutes and rerun.")
        json.dump(cert, open(cache, "w"))
    return {int(run): [tuple(r) for r in ranges] for run, ranges in cert.items()}


def is_good(run, lumi, mask):
    ok = np.zeros(len(run), bool)
    for r in np.unique(run):
        sel = run == r
        for a, b in mask.get(int(r), []):
            ok[sel] |= (lumi[sel] >= a) & (lumi[sel] <= b)
    return ok


def skim_tree(tree, mask, step="300 MB"):
    import awkward as ak
    keys = set(tree.keys())
    muon = [f"Muon_{f}" for f in MUON_FIELDS if f"Muon_{f}" in keys]
    trig = sorted(k for k in keys if TRIGGER.match(k))
    evt = [k for k in EVENT_FIELDS if k in keys]
    parts, n_read, n_good = [], 0, 0
    for arr in tree.iterate(["nMuon"] + muon + evt + trig, step_size=step, library="ak"):
        n_read += len(arr)
        good = is_good(ak.to_numpy(arr["run"]), ak.to_numpy(arr["luminosityBlock"]), mask)
        n_good += int(good.sum())
        keep = good & (ak.to_numpy(arr["nMuon"]) >= 4)
        if keep.any():
            parts.append(arr[keep])
    if not parts:
        return None, n_read, n_good, trig
    a = ak.concatenate(parts)
    out = {k: ak.to_numpy(a[k]) for k in evt + trig}
    out["nMuon"] = ak.to_numpy(a["nMuon"]).astype(np.int16)
    for k in muon:
        out[k] = ak.to_numpy(ak.flatten(a[k])).astype(np.float32)
    return out, n_read, n_good, trig


def process(url, size, out_dir, mask, keep_downloads):
    import uproot
    name = Path(url).stem
    target = out_dir / f"{name}.npz"
    if target.exists():
        return name, "already done", 0
    t = time.time()
    how = "http"
    try:
        with uproot.open(url, timeout=120) as f:
            res = skim_tree(f["Events"], mask)
    except Exception as e:                              # fall back on a full download
        how = f"download ({type(e).__name__})"
        tmp = Path(tempfile.gettempdir()) / f"{name}.root"
        with requests.get(url, stream=True, timeout=120) as r:
            r.raise_for_status()
            with open(tmp, "wb") as fh:
                for chunk in r.iter_content(1 << 22):
                    fh.write(chunk)
        with uproot.open(tmp) as f:
            res = skim_tree(f["Events"], mask)
        if not keep_downloads:
            tmp.unlink()
    out, n_read, n_good, trig = res
    info = dict(source=url, events_read=n_read, events_good_lumi=n_good, events_kept=0 if out is None else len(out["nMuon"]),
                triggers=trig, seconds=round(time.time() - t, 1), how=how)
    np.savez_compressed(target, **(out or {}), info=json.dumps(info))
    return name, f"{info['events_kept']} events kept of {n_read} ({how}, {info['seconds']} s)", n_read


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--records", nargs="+", default=["30527", "30560"], help="CMS Open Data record ids (default: MuOnia 2016 G and H)")
    p.add_argument("--out", default="skims")
    p.add_argument("--max_files", type=int, default=None)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--keep_downloads", action="store_true")
    args = p.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(exist_ok=True)
    mask = good_lumi_mask()
    files = []
    bundled = Path(__file__).with_name("muonia2016_files.txt")
    if bundled.exists() and args.records == ["30527", "30560"]:
        title, files = file_list_bundled(bundled)
        print(f"{title}: {len(files)} files (MuOnia 2016 G and H, 54 GB)")
    else:
        for rec in args.records:
            title, fl = file_list(rec)
            print(f"record {rec}: {title}, {len(fl)} files, {sum(s for _, s in fl) / 1e9:.1f} GB")
            files += fl
    files = files[:args.max_files] if args.max_files else files
    t0 = time.time()
    with ThreadPoolExecutor(args.workers) as ex:
        jobs = {ex.submit(process, u, s, out_dir, mask, args.keep_downloads): u for u, s in files}
        for i, j in enumerate(as_completed(jobs), 1):
            try:
                name, msg, _ = j.result()
                print(f"[{i}/{len(files)}] {name}: {msg}   ({(time.time() - t0) / 60:.0f} min)", flush=True)
            except Exception as e:
                print(f"[{i}/{len(files)}] FAILED {jobs[j]}: {type(e).__name__}: {e}", flush=True)
    print("done; rerun the same command to retry failed files (finished ones are skipped)")


if __name__ == "__main__":
    main()
