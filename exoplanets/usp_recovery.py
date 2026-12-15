"""USP track, step 1 (analysis): recovery of the known TOIs with P < 0.5 d and false alarms on control stars.

A TOI counts as found by a search if one of its signals passes the thresholds and has the TOI period
(within 0.5 %), or an alias of it (x2, x3, x4 for the main search, which cannot go below 0.5 d; x2 or x1/2
for the USP search). Results per TOI disposition: confirmed/known planets (CP, KP), planet candidates
(PC, APC) and false positives / false alarms (FP, FA).

Usage: python usp_recovery.py --toi toi_usp.csv --val validation.csv --control control.csv --out results_usp
"""
import argparse, json, os
import numpy as np, pandas as pd


def ratio_match(p, q, ratios, tol=0.005):
    if not (np.isfinite(p) and np.isfinite(q) and q > 0):
        return None
    for r in ratios:
        if abs(p / (q * r) - 1) < tol:
            return r
    return None


def found(sig, P, ratios, sde_min, snr_min):
    """Best matching signal: returns (ratio, sde) or (None, nan)."""
    best = (None, np.nan)
    for _, s in sig.iterrows():
        if s.sde >= sde_min and s.snr >= snr_min:
            r = ratio_match(s.period, P, ratios)
            if r is not None and (best[0] is None or r == 1):
                best = (r, s.sde)
    return best


def plot(summary, fn):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    groups = [("planet", "confirmed planets"), ("candidate", "TESS candidates"), ("false positive", "false positives")]
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
    w = 0.36
    for i, (g, lab) in enumerate(groups):
        if g not in summary:
            continue
        n = summary[g]["n"]
        for j, (key, name, col) in enumerate([("main_sde9", "previous search (P >= 0.5 d)", "#9aa5b1"),
                                               ("usp_sde9", "new short-period search", "#2f6db5")]):
            ex, al = summary[g][key]["exact"] / n, summary[g][key]["alias"] / n
            x = i + (j - 0.5) * w
            ax.bar(x, ex, w * 0.95, color=col, label=name if i == 0 else None)
            ax.bar(x, al, w * 0.95, bottom=ex, color=col, alpha=0.45, hatch="//", edgecolor="white",
                   label="(found at 2-4 x the true period)" if (i == 0 and j == 0) else None)
            ax.text(x, ex + al + 0.02, f"{summary[g][key]['exact'] + summary[g][key]['alias']}/{n}", ha="center", fontsize=9)
    ax.set_xticks(range(len(groups))); ax.set_xticklabels([l for _, l in groups])
    ax.set_ylim(0, 1.1); ax.set_ylabel("fraction found (SDE >= 9, SNR >= 7)")
    ttl = "Known TESS objects with periods under half a day"
    if "control" in summary:
        c = summary["control"]
        ttl += f"\ncontrol stars with an alert: {c['sde9']['stars_with_alert']} / {c['n_stars']}"
    ax.set_title(ttl, fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(fn); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--toi", required=True); ap.add_argument("--val", required=True)
    ap.add_argument("--control", default=None); ap.add_argument("--out", default="results_usp")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    toi = pd.read_csv(a.toi)
    toi["group"] = toi.tfopwg_disp.map({"CP": "planet", "KP": "planet", "PC": "candidate", "APC": "candidate",
                                        "FP": "false positive", "FA": "false positive"}).fillna("candidate")
    v = pd.read_csv(a.val)
    v = v[v.get("error").isna()] if "error" in v else v
    rows = []
    for (tic, sector), g in v.groupby(["tic", "sector"]):
        for _, t in toi[toi.tid == tic].iterrows():
            P = t.pl_orbper
            row = dict(toi=t.toi, tic=tic, sector=sector, period=P, depth_ppm=t.pl_trandep, tmag=t.st_tmag,
                       group=t.group, disp=t.tfopwg_disp)
            for name, sub, ratios in [("usp", g[g.search == "usp"], (1, 2, 0.5)),
                                      ("main", g[g.search == "main"], (1, 2, 3, 4, 0.5))]:
                for lab, sde_min in [("sde9", 9.0), ("sde7", 7.0)]:
                    r, sde = found(sub, P, ratios, sde_min, 7.0)
                    row[f"{name}_{lab}"] = "" if r is None else ("exact" if r == 1 else f"x{r:g}")
            rows.append(row)
    rec = pd.DataFrame(rows)
    rec.to_csv(os.path.join(a.out, "recovery.csv"), index=False)
    # one line per TOI: found in at least one of its (up to 2) sectors
    per = rec.groupby(["toi", "group"]).agg({c: lambda s: next((x for x in s if x == "exact"), next((x for x in s if x), ""))
                                              for c in ["usp_sde9", "usp_sde7", "main_sde9", "main_sde7"]}).reset_index()
    summary = {}
    for grp, g in per.groupby("group"):
        summary[grp] = {"n": int(len(g))}
        for c in ["usp_sde9", "usp_sde7", "main_sde9", "main_sde7"]:
            summary[grp][c] = {"exact": int((g[c] == "exact").sum()), "alias": int(((g[c] != "exact") & (g[c] != "")).sum())}
    if a.control:
        c = pd.read_csv(a.control)
        c = c[c.search == "usp"]
        n = c.tic.nunique()
        for lab, sde_min in [("sde9", 9.0), ("sde7", 7.0), ("sde10", 10.0), ("sde12", 12.0)]:
            al = c[(c.sde >= sde_min) & (c.snr >= 7)]
            summary.setdefault("control", {"n_stars": int(n)})[lab] = {"stars_with_alert": int(al.tic.nunique())}
        c[(c.sde >= 9) & (c.snr >= 7)].to_csv(os.path.join(a.out, "control_alerts.csv"), index=False)
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    plot(summary, os.path.join(a.out, "1_usp_recovery.png"))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
