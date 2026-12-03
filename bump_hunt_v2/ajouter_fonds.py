"""
Étape 2 : ajouter à un stock les deux fonds « classiques », estimés à partir des comptages seuls
(sans tricher avec le vrai fond) :

  - poly_bkg : régression de Poisson log-polynomiale + termes de bord (commun.fond_polynome), vectorisée ;
  - gp_bkg   : processus gaussien (scikit-learn) sur log(comptages), noyau RBF avec une longueur de
               corrélation d'au moins `--lmin` × la plage de masse, autour d'une tendance de degré 3.
               La longueur minimale empêche le GP d'avaler une bosse de 1 bin.

Ces fonds servent (1) d'entrée aux réseaux J2/J3 sous forme de pulls, (2) aux scans classiques J5.

Lancer dans un terminal :  python ajouter_fonds.py stocks/selection.npz --coeurs 20
Compter ~20 ms par histo et par cœur pour le GP (mesuré sur un petit lot, CPU de serveur).
"""
import os

# Un seul thread de calcul par processus : sinon les 20 processus se marchent dessus (mesuré : ×30 plus lent).
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from commun import fond_polynome

warnings.filterwarnings("ignore")


def gp_un_histo(args):
    n, lmin = args
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, ConstantKernel
    warnings.filterwarnings("ignore")
    n = np.asarray(n, float)
    L = len(n)
    x = np.linspace(0, 1, L)[:, None]
    y = np.log(n + 0.5)
    var = 1 / (n + 0.5)                       # variance de log(n) pour un comptage de Poisson
    tendance = np.polyval(np.polyfit(x[:, 0], y, 3, w=1 / np.sqrt(var)), x[:, 0])
    noyau = ConstantKernel(1.0, (1e-4, 1e3)) * RBF(0.3, (lmin, 5.0))
    gp = GaussianProcessRegressor(noyau, alpha=var, n_restarts_optimizer=1, random_state=0)
    try:
        gp.fit(x, y - tendance)
        return np.exp(gp.predict(x) + tendance).astype(np.float32)
    except Exception:
        return np.exp(tendance).astype(np.float32)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stock")
    p.add_argument("--coeurs", type=int, default=os.cpu_count())
    p.add_argument("--lmin", type=float, default=0.05)
    p.add_argument("--sans_gp", action="store_true")
    p.add_argument("--lot", type=int, default=1024)
    args = p.parse_args()

    d = dict(np.load(args.stock, allow_pickle=False))
    M, N = d["counts"].shape
    appareil = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    t = time.time()
    poly = np.zeros((M, N), np.float32)
    for a in range(0, M, args.lot):
        c = torch.from_numpy(d["counts"][a:a + args.lot]).to(appareil)
        m = torch.from_numpy(d["mask"][a:a + args.lot]).to(appareil)
        poly[a:a + args.lot] = fond_polynome(c, m).cpu().numpy()
    d["poly_bkg"] = poly
    print(f"Fond polynomial : {M} histos en {time.time() - t:.1f} s")

    if not args.sans_gp:
        t = time.time()
        gp = np.zeros((M, N), np.float32)
        taches = [(d["counts"][i, :d["nbins"][i]], args.lmin) for i in range(M)]
        with ProcessPoolExecutor(args.coeurs) as ex:
            for i, f in enumerate(ex.map(gp_un_histo, taches, chunksize=64)):
                gp[i, :len(f)] = f
                if (i + 1) % 10000 == 0:
                    print(f"  GP {i + 1}/{M}", flush=True)
        d["gp_bkg"] = gp
        print(f"Fond GP : {M} histos en {time.time() - t:.1f} s")

    np.savez_compressed(args.stock, **d)
    print(f"Stock mis à jour : {args.stock}")


if __name__ == "__main__":
    main()
