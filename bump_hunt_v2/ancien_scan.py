"""
Le scan de vraisemblance du PREMIER challenge (3–4 novembre 2026, 92 % sur les 100 vrais histos), appliqué tel quel
aux données de Bump_Generation, pour comparer l'ancienne méthode aux nouveaux juges.

Méthode (inchangée, recopiée de scan_vraisemblance.py) :
  1. ajuster le fond avec 4 familles (dijet, chute brutale, plancher, exp(polynôme 4)) par vraisemblance de Poisson,
     et garder la meilleure ;
  2. chercher une gaussienne (largeur 0,5 à 4 bins) partout sauf dans les 3 premiers et 3 derniers bins ;
  3. refaire l'ajustement complet fond + gaussienne ;
  4. Z = √(Δ déviance) ; décision d'origine : BOSSE si Z > 3,5.

C'est lent (≈ 2 s par histo et par cœur), donc on le fait sur un sous-ensemble tiré au hasard du stock de test.
Le résultat est lu automatiquement par evaluer.py, qui compare tous les juges sur ce même sous-ensemble.

    python ancien_scan.py stocks/test.npz --n 5000 --coeurs 20      # ≈ 10 min
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

warnings.filterwarnings("ignore")
SEUIL = 3.5


def deviance(mu, n):
    """−2 log(vraisemblance de Poisson), à une constante près (vaut ≈ χ² quand tout va bien)."""
    mu = np.maximum(mu, 1e-9)
    terme = np.where(n > 0, n * np.log(n / mu), 0)
    return 2 * np.sum(mu - n + terme)


def minimiser(f, p0):
    r = minimize(f, p0, method="Nelder-Mead", options=dict(maxiter=40000, maxfev=40000, xatol=1e-9, fatol=1e-9))
    return minimize(f, r.x, method="Nelder-Mead", options=dict(maxiter=40000, maxfev=40000))


# ---- les 4 familles de fond (x = masse / masse max) ---------------------------------------
def dijet(p, c, cm):
    x = c / (1.05 * cm)
    return np.exp(p[0]) * np.clip(1 - x, 1e-9, None) ** p[1] / x ** (p[2] + p[3] * np.log(x))

def chute(p, c, cm):
    x = c / cm
    return np.exp(p[0] + p[1] * x) * np.clip(1 + np.exp(p[3]) - x, 1e-9, None) ** p[2]

def exp_poly4(p, c, cm):
    return np.exp(np.polyval(p, c / cm))

def plancher(p, c, cm):
    return np.exp(p[0]) * (c / cm) ** p[1] + np.exp(p[2])


def ajuster_fond(c, n):
    """Essaie les 4 familles et renvoie (déviance, fonction, paramètres) de la meilleure."""
    cm = c.max()
    departs = {
        dijet:     [[np.log(n[0]) + 2 * np.log(c[0] / (1.05 * cm)), q, 2, 0] for q in (1, 5)],
        chute:     [[np.log(n[0]) + 2, -3, a, b] for a in (0.5, 2) for b in (-3, -1)],
        exp_poly4: [list(np.polyfit(c / cm, np.log(np.maximum(n, 1)), 4))],
        plancher:  [[np.log(n[0]) + 4 * np.log(c[0] / cm), -4, np.log(max(n[-10:].mean(), 1))]],
    }
    meilleur = (np.inf, None, None)
    for f, p0s in departs.items():
        for p0 in p0s:
            r = minimiser(lambda p: deviance(f(p, c, cm), n), p0)
            if r.fun < meilleur[0]:
                meilleur = (r.fun, f, r.x)
    return meilleur


def scan(c, n):
    """Renvoie (Z, position de la bosse en GeV, largeur en bins, nom du fond)."""
    w, cm = c[1] - c[0], c.max()
    D0, f, p = ajuster_fond(c, n)
    fond = f(p, c, cm)
    k = len(p)

    # a) recherche grossière : gaussienne posée sur le fond fixe, à chaque position et 5 largeurs
    best = (0, None)
    for j in range(3, len(c) - 3):
        for s in (0.6 * w, 1.0 * w, 1.5 * w, 2.5 * w, 4 * w):
            g = np.exp(-(c - c[j]) ** 2 / (2 * s * s))
            A = max(0, (n - fond) @ g / (g @ g))
            q = D0 - deviance(fond + A * g, n)
            if q > best[0]:
                best = (q, (j, s, A))
    if best[1] is None:
        return 0.0, np.nan, np.nan, f.__name__
    j, s, A = best[1]

    # b) ajustement complet fond + gaussienne ; position gardée loin des bords, largeur entre 0,5 et 4 bins
    sig = lambda z: 1 / (1 + np.exp(-z))
    m_lo, m_hi = c[3], c[-4]
    def complet(z):
        m = m_lo + (m_hi - m_lo) * sig(z[k + 1])
        ss = w * (0.5 + 3.5 * sig(z[k + 2]))
        return deviance(f(z[:k], c, cm) + abs(z[k]) * np.exp(-(c - m) ** 2 / (2 * ss ** 2)), n)
    fr = (c[j] - m_lo) / (m_hi - m_lo)
    z0 = list(p) + [A, np.log((fr + 1e-3) / (1 - fr + 1e-3)), np.log((s / w - 0.5) / (4 - s / w) + 1e-9)]
    r = minimiser(complet, z0)
    Z = np.sqrt(max(D0 - r.fun, 0))
    m = m_lo + (m_hi - m_lo) * sig(r.x[k + 1])
    return Z, m, 0.5 + 3.5 * sig(r.x[k + 2]), f.__name__


def un_histo(args):
    n, m_min, m_max = args
    warnings.filterwarnings("ignore")
    L = len(n)
    largeur = (m_max - m_min) / L
    c = m_min + (np.arange(L) + 0.5) * largeur          # Bump_Generation : bins de même largeur
    t = time.time()
    try:
        Z, m, s, fam = scan(c, n.astype(float))
    except Exception:
        Z, m, s, fam = 0.0, np.nan, np.nan, "echec"
    return float(Z), float(m), fam, time.time() - t


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stock")
    p.add_argument("--n", type=int, default=5000, help="nombre d'histos tirés au hasard dans le stock")
    p.add_argument("--coeurs", type=int, default=os.cpu_count())
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    d = np.load(args.stock)
    M = len(d["label"])
    idx = np.sort(np.random.default_rng(args.seed).choice(M, min(args.n, M), replace=False))
    taches = [(d["counts"][i, :d["nbins"][i]], float(d["m_min"][i]), float(d["m_max"][i])) for i in idx]
    print(f"Ancien scan : {len(idx)} histos de {args.stock} sur {args.coeurs} cœurs")
    t0 = time.time()
    res = []
    with ProcessPoolExecutor(args.coeurs) as ex:
        for k, r in enumerate(ex.map(un_histo, taches, chunksize=4)):
            res.append(r)
            if (k + 1) % 500 == 0:
                el = time.time() - t0
                print(f"  {k + 1}/{len(idx)}  ({el / 60:.1f} min, reste ~{el / (k + 1) * (len(idx) - k - 1) / 60:.0f} min)", flush=True)
    Z = np.array([r[0] for r in res], np.float32)
    lab = d["label"][idx]
    sortie = Path(args.stock).with_name(Path(args.stock).stem + "_ancien_scan.npz")
    np.savez_compressed(sortie, idx=idx, z=Z, masse=np.array([r[1] for r in res], np.float32),
                        fond=np.array([r[2] for r in res]), secondes=np.array([r[3] for r in res], np.float32))
    ok = (Z > SEUIL) == (lab == 1)
    echecs = sum(r[2] == "echec" for r in res)
    print(f"Fini en {(time.time() - t0) / 60:.1f} min ({np.mean([r[3] for r in res]):.2f} s par histo et par cœur, {echecs} échecs).")
    print(f"Précision avec la règle d'origine (Z > {SEUIL}) : {ok.mean():.1%} -> {sortie}")
    print("Pour la comparaison complète avec les autres juges : python evaluer.py")


if __name__ == "__main__":
    main()
