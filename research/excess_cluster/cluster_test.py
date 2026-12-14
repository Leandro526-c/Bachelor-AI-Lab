"""Do the catalogued LHC low-mass excesses cluster around 28 GeV more than chance?

Input: the LHC BSM Excesses Explorer (L. Soffi, arXiv:2611.40953, snapshot 2026-11-19),
https://lhc-bsm-excesses-explorer.app.cern.ch/ . We keep every catalogued analysis that
searches for ONE light (pseudo)scalar or vector boson with a scanned mass range inside
~1-100 GeV, and for each analysis its highest local excess for a single-mass hypothesis.
The scanned ranges come from each paper's abstract or main text (see ANALYSES below).

Null hypothesis: each analysis's best excess lands at a random place in its own scanned
range, uniformly in log(mass) (mass resolution roughly scales with mass), independently.
Test statistic: the largest number of analyses whose excesses fall inside one window
spanning a mass ratio (1+w)^2 (relative half-width w), maximised over all window positions
(this includes the look-elsewhere effect over the window position).

Usage: python cluster_test.py [--toys 200000] [--seed 1]
"""
import argparse
import json

import numpy as np

# (catalogue row, experiment, reference, channel, best-excess mass [GeV], local sigma,
#  scanned range low, high [GeV], source of the range)
ANALYSES = [
    (100, "CMS", "HIG-16-017 (8 TeV)", "mumu + b jet", 28.0, 4.2, 12.0, 70.0, "arXiv:1808.01890"),
    (99, "CMS", "HIG-16-015 (8 TeV)", "h->aa (4tau, mumubb, mumutautau)", 18.4, 3.5, 5.0, 62.5, "CMS public page"),
    (120, "CMS", "HIG-24-014", "diphoton", 13.6, 3.5, 10.0, 70.0, "catalogue title"),
    (244, "ATLAS", "HIGG-2019-23", "boosted diphoton", 19.4, 3.1, 10.0, 70.0, "arXiv:2211.04172 title"),
    (167, "ATLAS", "EXOT-2016-22 (36/fb)", "h->ZX/XX->4l", 20.0, 3.2, 1.0, 60.0, "arXiv:1802.03388"),
    (206, "ATLAS", "HDBS-2018-55 (139/fb)", "h->ZX/XX->4l", 28.0, 2.5, 1.0, 60.0, "arXiv:2110.13673"),
    (215, "ATLAS", "HDBS-2020-12", "ttbar + a->mumu", 27.0, 2.4, 15.0, 72.0, "arXiv:2304.14247"),
    (220, "ATLAS", "HDBS-2021-03", "h->aa->bbmumu", 52.0, 3.3, 16.0, 62.0, "arXiv:2110.00313"),
    (249, "ATLAS", "HMBS-2024-26", "h->aa->4b", 25.0, 2.83, 12.0, 60.0, "arXiv:2507.01165"),
    (121, "CMS", "NPS-25-005", "boosted h->aa->4b", 45.0, 3.0, 11.0, 62.5, "CMS public page"),
    (252, "ATLAS", "HMBS-2024-46", "ttbar + a->bb", 30.0, 2.0, 12.0, 100.0, "arXiv:2503.17254"),
    (251, "ATLAS", "HMBS-2024-28", "dimuon", 57.5, 2.3, 35.0, 75.0, "arXiv:2601.21361"),
    (273, "LHCb", "2007.03923", "dimuon (prompt)", 0.349, 3.7, 0.214, 60.0, "arXiv:2007.03923"),
]
# Deliberately left out (see notebook): ATLAS-CONF-2019-036 (targeted at 28 GeV only, so its
# location carries no information), LHCb 2011.05263 (mass of a heavy neutral lepton, not of
# a boson), SUSY mass splittings, analyses whose excess mass is not quoted.


def max_cluster(logm, half):
    """Largest number of points inside any window [x, x + 2*half] in log mass."""
    s = np.sort(logm, axis=-1)
    n = s.shape[-1]
    best = np.ones(s.shape[:-1], dtype=int)
    for i in range(n):
        # count points j >= i with s_j - s_i <= 2*half
        cnt = (s[..., i:] - s[..., i:i + 1] <= 2 * half).sum(axis=-1)
        best = np.maximum(best, cnt)
    return best


def window_members(masses, half):
    logm = np.log(masses)
    best, members = 0, []
    for x in logm:
        inside = [k for k, y in enumerate(logm) if 0 <= y - x <= 2 * half]
        if len(inside) > best:
            best, members = len(inside), inside
    return best, members


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--toys", type=int, default=200000)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    m = np.array([a[4] for a in ANALYSES])
    lo = np.log([a[6] for a in ANALYSES])
    hi = np.log([a[7] for a in ANALYSES])
    out = {"n_analyses": len(ANALYSES), "toys": args.toys, "seed": args.seed, "results": []}

    for prior in ("log", "linear"):
        if prior == "log":
            toys = lo + (hi - lo) * rng.random((args.toys, len(ANALYSES)))
        else:
            a, b = np.exp(lo), np.exp(hi)
            toys = np.log(a + (b - a) * rng.random((args.toys, len(ANALYSES))))
        for w in (0.05, 0.10, 0.15):
            half = np.log(1 + w)
            obs, members = window_members(m, half)
            t = max_cluster(toys, half)
            p = float((t >= obs).mean())
            from scipy.stats import norm
            z = float(norm.isf(p)) if 0 < p < 1 else float("inf")
            out["results"].append({
                "prior": prior, "half_width": w, "observed_max": int(obs),
                "members": [f"{ANALYSES[k][2]} @ {ANALYSES[k][4]}" for k in members],
                "toy_mean_max": float(t.mean()), "p_value": p, "z_one_sided": z,
            })
            print(f"{prior:6s} w=±{w:.0%}: observed {obs} "
                  f"({', '.join(str(ANALYSES[k][4]) for k in members)}), "
                  f"toys mean {t.mean():.2f}, p = {p:.4f} (Z = {z:.2f})")

    # Same test without the CMS analysis that started the story (removes the a-posteriori seed)
    keep = [k for k, a in enumerate(ANALYSES) if a[0] != 100]
    m2, lo2, hi2 = m[keep], lo[keep], hi[keep]
    toys = lo2 + (hi2 - lo2) * rng.random((args.toys, len(keep)))
    half = np.log(1.10)
    obs, members = window_members(m2, half)
    t = max_cluster(toys, half)
    p = float((t >= obs).mean())
    print(f"without CMS HIG-16-017, log, w=±10%: observed {obs}, p = {p:.4f}")
    out["without_cms_28"] = {"observed_max": int(obs), "p_value": p,
                             "members": [f"{ANALYSES[keep[k]][2]} @ {m2[k]}" for k in members]}

    obs_w, p_w = weighted_check(args.toys)
    out["weighted_sum_z_log_10pct"] = {"observed": obs_w, "p_value": p_w}

    with open("cluster_test.json", "w") as f:
        json.dump(out, f, indent=1)



def weighted_check(toys_n=200000, seed=2, w=0.10):
    """Variant: maximise the SUM of local significances inside the window (strong excesses count more)."""
    rng = np.random.default_rng(seed)
    m = np.log([a[4] for a in ANALYSES])
    z = np.array([a[5] for a in ANALYSES])
    lo = np.log([a[6] for a in ANALYSES])
    hi = np.log([a[7] for a in ANALYSES])
    half = np.log(1 + w)

    def stat(x):
        best = np.zeros(x.shape[:-1])
        for i in range(x.shape[-1]):
            inside = (x - x[..., i:i + 1] >= 0) & (x - x[..., i:i + 1] <= 2 * half)
            best = np.maximum(best, (inside * z).sum(axis=-1))
        return best

    obs = float(stat(m[None, :])[0])
    t = stat(lo + (hi - lo) * rng.random((toys_n, len(z))))
    p = float((t >= obs).mean())
    print(f"weighted (sum of local Z), log, w=±{w:.0%}: observed {obs:.2f}, toys mean {t.mean():.2f}, p = {p:.4f}")
    return obs, p


if __name__ == "__main__":
    main()
