"""Level 2: build the training "stock" for the vetting judges from REAL TESS light curves.

For every star of the pool (random stars of sectors that are NOT the test sector, without any TOI or
known planet), we make several labelled examples, each one a multi-channel folded "histogram" (views.py):
  - planets   (label 1): a limb-darkened transit injected into the raw light curve, which is then detrended
                         exactly like a real one (the detrending can eat part of a long transit, as in reality);
  - binaries  (label 0): an eclipsing binary injected the same way, on the target (deep, V-shaped, secondary
                         eclipse, ellipsoidal variation) or blended with it (diluted, can look like a small planet);
                         equal-depth binaries are sometimes folded at HALF their period, as BLS would find them;
  - noise     (label 0): the best peaks of the real BLS search on the star itself (stellar variability,
                         instrumental residuals, or noise), whatever their SDE.
Injected signals are kept only if their expected signal-to-noise is >= 7 (a search would not see weaker ones),
and the planet depths are drawn between that limit and 3 %, so many examples sit close to the threshold.

With --usp (ultra-short-period track, from 15 Dec): periods 0.15-0.55 d, detrending and search of usp_search.py,
and two more impostor types that dominate at these periods: contact binaries (W UMa, kind 4) and pulsating
stars (delta Scuti / gamma Dor, kind 5; the candidate is what the USP search finds on the pulsating curve).

Usage: python make_stock.py --files lc_list.txt --out stocks/vet_train.npz --seed 1 --cores 12 [--usp]
"""
import argparse, os, sys, time
import numpy as np
from multiprocessing import Pool
from astropy.io import fits

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import transit_model as tm
import transit_search as ts
import usp_search as us
from views import make_views, NB, N_CHANNELS_ALL

KIND = {"noise": 0, "planet": 1, "binary": 2, "blended_binary": 3, "contact": 4, "pulsator": 5}


def star_info(path):
    with fits.open(path, memmap=False) as h:
        r, m = h[0].header.get("RADIUS"), h[0].header.get("TESSMAG")
        tic = h[0].header.get("TICID")
    r = float(r) if r not in (None, "") and np.isfinite(float(r)) else np.nan
    m = float(m) if m not in (None, "") else np.nan
    return tic, r, m


def n_transits_covered(t, P, t0, dur):
    ep = np.round((t - t0) / P)
    near = np.abs(t - (t0 + ep * P)) < 0.5 * dur
    return len(np.unique(ep[near]))


def one_star(args):
    path, seed, n_planet, n_binary, n_noise, usp, n_contact, n_pulsator = args
    rng = np.random.default_rng(seed)
    window = us.WINDOW if usp else ts.WINDOW
    plo, phi = (us.PMIN, us.PMAX) if usp else (ts.PMIN, ts.PMAX)
    n_min = 3 if usp else 2
    search = us.search if usp else ts.search
    out = []
    try:
        tic, rstar, tmag = star_info(path)
        r_use = rstar if np.isfinite(rstar) else 1.0
        t, f, _ = ts.load_lc(path)
        if len(t) < 2000:
            return out
        td, fd = ts.detrend(t, f, window=window)
        sigma = 1.4826 * np.median(np.abs(fd - np.median(fd)))
        # noise examples: the real BLS peaks of this star
        for c in search(td, fd, max_signals=n_noise, stop_below=False):
            X, inb, info = make_views(td, fd, c["period"], c["t0"], c["duration"], rstar, tmag)
            out.append((X, np.zeros(NB, bool), 0, KIND["noise"], c["period"], info["depth"], info["snr"], c["sde"], tic))
        # injected signals
        todo = ["planet"] * n_planet + ["binary"] * ((n_binary + 1) // 2) + ["blended_binary"] * (n_binary // 2)
        todo += ["contact"] * n_contact
        for kind in todo:
            for attempt in range(20):
                if kind == "planet":
                    P = np.exp(rng.uniform(np.log(plo), np.log(phi)))
                    # depth giving SNR = 7 for a typical duration, then log-uniform up to 3 %
                    a = tm.a_over_rstar(P, r_use)
                    d_guess = tm.duration(P, a, 0.05, 0.5)
                    n_in = max(d_guess * 720 * (t[-1] - t[0]) / P, 1)
                    dmin = min(7 * sigma / np.sqrt(n_in), 0.02)
                    depth = np.exp(rng.uniform(np.log(dmin), np.log(0.03)))
                    model, p = tm.planet(t, rng, r_use, period=P, depth=depth)
                elif kind == "contact":
                    model, p = tm.contact_binary(t, rng, blended=rng.random() < 0.5)
                else:
                    model, p = tm.binary(t, rng, r_use, blended=(kind == "blended_binary"),
                                         prange=(plo, phi) if usp else None)
                if n_transits_covered(t, p["period"], p["t0"], p["duration"]) < n_min or p["duration"] <= 0:
                    continue
                a_min = (2.0 if usp else 3.0) if kind == "planet" else 1.3 * (1 + p["k"])
                if p["a_rs"] < a_min:
                    continue                                       # orbit inside / grazing the star: unphysical
                tt, ff = ts.detrend(t, f * model, window=window)
                P, t0, dur = p["period"], p["t0"], p["duration"]
                if kind != "planet" and p.get("secondary", 0) > 0.6 * p["depth"] and rng.random() < 0.5:
                    P = P / 2                                      # equal eclipses: BLS finds half the period
                # imperfect ephemeris, as a search would give it
                P_obs = P * (1 + rng.normal(0, 2e-4))
                t0_obs = t0 + rng.normal(0, 0.05 * dur)
                dur_obs = dur * np.exp(rng.normal(0, 0.15))
                X, inb, info = make_views(tt, ff, P_obs, t0_obs, dur_obs, rstar, tmag)
                if info["snr"] < 7:
                    continue
                label = 1 if kind == "planet" else 0
                out.append((X, inb, label, KIND[kind], P, info["depth"], info["snr"], np.nan, tic))
                break
        # pulsating stars: inject the pulsations, then take what the search finds (it folds them as a "dip")
        for _ in range(n_pulsator):
            model, p = tm.pulsator(t, rng, blended=rng.random() < 0.5)
            tt, ff = ts.detrend(t, f * model, window=window)
            c = search(tt, ff, max_signals=1, stop_below=False)[0]
            X, inb, info = make_views(tt, ff, c["period"], c["t0"], c["duration"], rstar, tmag)
            if info["snr"] >= 7:
                out.append((X, np.zeros(NB, bool), 0, KIND["pulsator"], c["period"], info["depth"], info["snr"], c["sde"], tic))
    except Exception as err:
        print("skip", os.path.basename(path), repr(err), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--files", required=True, help="text file with one light-curve path per line")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--cores", type=int, default=os.cpu_count())
    ap.add_argument("--n_planet", type=int, default=3)
    ap.add_argument("--n_binary", type=int, default=3)
    ap.add_argument("--n_noise", type=int, default=2)
    ap.add_argument("--usp", action="store_true", help="ultra-short-period stock (0.15-0.55 d)")
    ap.add_argument("--n_contact", type=int, default=None, help="contact binaries per star (default 2 with --usp, else 0)")
    ap.add_argument("--n_pulsator", type=int, default=None, help="pulsating stars per star (default 1 with --usp, else 0)")
    a = ap.parse_args()
    n_contact = a.n_contact if a.n_contact is not None else (2 if a.usp else 0)
    n_puls = a.n_pulsator if a.n_pulsator is not None else (1 if a.usp else 0)
    files = [x.strip() for x in open(a.files) if x.strip()]
    jobs = [(p, a.seed * 1_000_003 + i, a.n_planet, a.n_binary, a.n_noise, a.usp, n_contact, n_puls)
            for i, p in enumerate(files)]
    t0 = time.time()
    rows = []
    with Pool(a.cores) as pool:
        for i, r in enumerate(pool.imap_unordered(one_star, jobs, chunksize=2)):
            rows += r
            if (i + 1) % 200 == 0:
                print(f"{i + 1}/{len(files)} stars, {len(rows)} examples, {time.time() - t0:.0f} s", flush=True)
    X = np.stack([r[0] for r in rows]).astype(np.float16)
    np.savez_compressed(a.out, x=X, in_transit=np.stack([r[1] for r in rows]),
                        label=np.array([r[2] for r in rows], np.int8), kind=np.array([r[3] for r in rows], np.int8),
                        period=np.array([r[4] for r in rows]), depth=np.array([r[5] for r in rows]),
                        snr=np.array([r[6] for r in rows]), sde=np.array([r[7] for r in rows]),
                        tic=np.array([r[8] if r[8] is not None else -1 for r in rows], np.int64))
    k = np.array([r[3] for r in rows])
    print(f"{len(rows)} examples from {len(files)} stars in {time.time() - t0:.0f} s: "
          + ", ".join(f"{n} {np.sum(k == v)}" for n, v in KIND.items()) + f" -> {a.out}")


if __name__ == "__main__":
    main()
