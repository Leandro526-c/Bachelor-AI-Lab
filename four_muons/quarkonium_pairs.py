"""
Builds pairs of quarkonia from the 4-muon skims (skim_4mu.py) and the mass spectrum of the pair.

Step 1 of the 4-muon programme (LAB_NOTEBOOK.md, 14 December): the J/psi J/psi spectrum, where CMS already
observed structures near 6.6, 6.9 and 7.1 GeV. Seeing them again here checks the whole chain on real data.
The J/psi Upsilon spectrum (the real target: bc b̄c̄ tetraquarks predicted near 12.8 GeV) stays BLIND: the script
only counts J/psi Upsilon candidates and writes no J/psi Upsilon mass, unless --unblind is given, which must only
be done after the analysis choices are written down in the lab notebook.

Selection (close to the CMS di-J/psi analysis, simplified because NanoAOD has no 4-muon vertex fit):
  muons     : soft ID, pT > 2 GeV, |eta| < 2.4, |dxy| < 0.3 cm and |dz| < 20 cm (prompt-like);
  J/psi     : opposite-charge pair with 2.95 < m < 3.25 GeV;  Upsilon(1S,2S,3S): 8.9 < m < 10.6 GeV;
  event     : two candidates built from 4 DIFFERENT muons, |dz_i - dz_j| < 0.3 cm between the 4 muons (same vertex,
              as a substitute for the vertex fit); if several combinations exist, the one closest to the
              nominal masses is kept (one pair per event);
  trigger   : optional (--trigger NAME), e.g. HLT_Dimuon0_Jpsi_Muon;
  pair mass : m(4 mu) - m(mumu)_1 - m(mumu)_2 + m_1(PDG) + m_2(PDG), which removes most of the dimuon resolution.

    python quarkonium_pairs.py --skims skims --out results
"""
import argparse
import json
from pathlib import Path

import numpy as np

M_JPSI, M_UPS = 3.0969, 9.4603
JPSI_WIN, UPS_WIN = (2.95, 3.25), (8.9, 10.6)


def four_vectors(pt, eta, phi, m):
    px, py, pz = pt * np.cos(phi), pt * np.sin(phi), pt * np.sinh(eta)
    return np.stack([np.sqrt(px ** 2 + py ** 2 + pz ** 2 + m ** 2), px, py, pz], -1)


def mass(p):
    return np.sqrt(np.maximum(p[..., 0] ** 2 - p[..., 1] ** 2 - p[..., 2] ** 2 - p[..., 3] ** 2, 0))


def iter_events(skims, trigger, only=None):
    """Yields (event dict, file info). One file at a time, arrays decompressed once, and a vectorized pre-selection
    (>= 4 good muons) so that the Python loop only runs on a small fraction of the events."""
    for f in sorted(Path(skims).glob(only or "*.npz")):
        d = np.load(f)
        meta = json.loads(str(d["info"]))
        if meta["events_kept"] == 0:
            yield None, meta
            continue
        n = d["nMuon"].astype(int)
        off = np.concatenate([[0], np.cumsum(n)])
        mu = {k[5:]: d[k] for k in d.files if k.startswith("Muon_")}
        good = (mu["softId"] > 0) & (mu["pt"] > 2) & (np.abs(mu["eta"]) < 2.4) & (np.abs(mu["dxy"]) < 0.3) & (np.abs(mu["dz"]) < 20)
        ngood = np.add.reduceat(good.astype(int), off[:-1])
        ok = ngood >= 4
        if trigger and trigger in d.files:
            ok &= d[trigger].astype(bool)
        run, lumi, event = d["run"], d["luminosityBlock"], d["event"]
        counted = False
        for i in np.where(ok)[0]:
            s = slice(off[i], off[i + 1])
            yield dict(run=int(run[i]), lumi=int(lumi[i]), event=int(event[i]), mu={k: v[s] for k, v in mu.items()}), (None if counted else meta)
            counted = True
        if not counted:
            yield None, meta


def best_pair(ev, win1, win2, m1, m2):
    mu = ev["mu"]
    ok = (mu["softId"] > 0) & (mu["pt"] > 2) & (np.abs(mu["eta"]) < 2.4) & (np.abs(mu["dxy"]) < 0.3) & (np.abs(mu["dz"]) < 20)
    idx = np.where(ok)[0]
    if len(idx) < 4:
        return None
    p = four_vectors(mu["pt"][idx], mu["eta"][idx], mu["phi"][idx], np.full(len(idx), 0.10566))
    q, dz = mu["charge"][idx], mu["dz"][idx]
    pairs = [(i, j, mass(p[i] + p[j])) for i in range(len(idx)) for j in range(i + 1, len(idx)) if q[i] != q[j]]
    best = None
    for a in range(len(pairs)):
        for b in range(len(pairs)):
            i, j, ma = pairs[a]
            k, l, mb = pairs[b]
            if len({i, j, k, l}) < 4 or a == b:
                continue
            if not (win1[0] < ma < win1[1] and win2[0] < mb < win2[1]):
                continue
            if win1 == win2 and a > b:                     # same kind: count each unordered pair once
                continue
            z = dz[[i, j, k, l]]
            if z.max() - z.min() > 0.3:
                continue
            score = abs(ma - m1) / m1 + abs(mb - m2) / m2
            if best is None or score < best[0]:
                m4 = mass(p[i] + p[j] + p[k] + p[l])
                best = (score, m4 - ma - mb + m1 + m2, ma, mb)
    return best


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--skims", default="skims")
    p.add_argument("--out", default="results")
    p.add_argument("--trigger", default=None, help="require this HLT bit (default: none)")
    p.add_argument("--unblind", action="store_true", help="also write the J/psi Upsilon masses (ONLY after the notebook entry)")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(exist_ok=True)

    jj, ju, info, n_events = [], [], [], 0
    for ev, meta in iter_events(args.skims, args.trigger):
        if meta is not None:
            info.append(meta)
        if ev is None:
            continue
        n_events += 1
        b = best_pair(ev, JPSI_WIN, JPSI_WIN, M_JPSI, M_JPSI)
        if b:
            jj.append((ev["run"], ev["lumi"], ev["event"], b[1], b[2], b[3]))
        b = best_pair(ev, JPSI_WIN, UPS_WIN, M_JPSI, M_UPS)
        if b:
            ju.append((ev["run"], ev["lumi"], ev["event"], b[1], b[2], b[3]))
    jj = np.array(jj, float).reshape(-1, 6)
    header = "run,lumi,event,m_pair_GeV,m_mumu_1_GeV,m_mumu_2_GeV"
    np.savetxt(out / "jpsi_jpsi.csv", jj, delimiter=",", header=header, comments="", fmt=["%d", "%d", "%d", "%.5f", "%.5f", "%.5f"])
    summary = dict(files=len(info), events_read=sum(i["events_read"] for i in info),
                   events_good_lumi=sum(i["events_good_lumi"] for i in info),
                   events_4mu=sum(i["events_kept"] for i in info), events_with_4_good_muons_and_trigger=n_events,
                   trigger=args.trigger, jpsi_jpsi_candidates=len(jj), jpsi_upsilon_candidates=len(ju),
                   jpsi_upsilon_unblinded=bool(args.unblind))
    if args.unblind:
        ju = np.array(ju, float).reshape(-1, 6)
        np.savetxt(out / "jpsi_upsilon.csv", ju, delimiter=",", header=header, comments="", fmt=["%d", "%d", "%d", "%.5f", "%.5f", "%.5f"])
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 4.5))
    bins = np.arange(6.0, 9.0001, 0.04)
    ax.hist(jj[:, 3], bins=bins, histtype="step", color="black")
    for m, lab in ((6.55, "X(6600)"), (6.9, "X(6900)"), (7.17, "X(7100)")):
        ax.axvline(m, color="#1f6feb", ls=":", lw=1)
        ax.text(m, ax.get_ylim()[1] * 0.95, lab, color="#1f6feb", fontsize=8, ha="center")
    ax.set(xlabel="m(J/psi J/psi) (GeV)", ylabel="pairs per 40 MeV",
           title=f"CMS Open Data 2016 (runs G+H, MuOnia): {len(jj)} J/psi pairs")
    fig.tight_layout()
    fig.savefig(out / "jpsi_jpsi.png", dpi=130)


if __name__ == "__main__":
    main()
