"""
Le jury : calcule la courbe Z(m) de chaque juge sur un stock, puis les indices pour le méta-juge.

Juges :
  J1, J2, J3      : les réseaux (fichiers modeles/J?_meilleur.pt, ou les « lignées » pour un jury plus large)
  S_poly          : scan de vraisemblance classique, fond = régression log-polynomiale + bords
  S_gp            : scan de vraisemblance, fond = processus gaussien
  (oracle)        : true_z, le scan avec le VRAI fond : la limite théorique, jamais utilisée par le méta-juge
"""
import time
from pathlib import Path

import numpy as np
import torch

from commun import APPAREIL, fond_polynome, scan_z, vers_tenseurs
from entrainer import sortie_et_z
from modeles import construire


def charger_modeles(dossier, motif="*_meilleur.pt"):
    modeles = {}
    for f in sorted(Path(dossier).glob(motif)):
        ck = torch.load(f, map_location=APPAREIL, weights_only=False)
        m = construire(ck["reglages"]).to(APPAREIL)
        m.load_state_dict(ck["etat"])
        m.eval()
        nom = f.stem.replace("_meilleur", "")
        modeles[nom] = (m, ck["reglages"]["famille"])
    return modeles


@torch.no_grad()
def calculer_juges(stock, modeles, lot=256, scans=True):
    """Renvoie (dict nom -> Z (M, N), dict nom -> ms par histo, fonds J3 (M, N) ou None)."""
    M = len(stock["label"])
    zs, temps, fond_j3 = {}, {}, None
    if "poly_bkg" not in stock:
        stock["poly_bkg"] = np.concatenate([
            fond_polynome(torch.from_numpy(stock["counts"][a:a + lot]).to(APPAREIL),
                          torch.from_numpy(stock["mask"][a:a + lot]).to(APPAREIL)).cpu().numpy()
            for a in range(0, M, lot)])
    for nom, (m, fam) in modeles.items():
        if fam == "J2" and "gp_bkg" not in stock:
            print(f"  {nom} ignoré : pas de fond GP dans ce stock (python ajouter_fonds.py …)")
            continue
        sorties, fonds = [], []
        t = time.time()
        for a in range(0, M, lot):
            b = vers_tenseurs(stock, np.arange(a, min(M, a + lot)))
            par_bin, _, z = sortie_et_z(m, b, fam)
            sorties.append(z.cpu().numpy())
            if fam == "J3":
                fonds.append(par_bin.cpu().numpy())
        if APPAREIL.type == "cuda":
            torch.cuda.synchronize()
        temps[nom] = 1000 * (time.time() - t) / M
        zs[nom] = np.concatenate(sorties)
        if fam == "J3" and fond_j3 is None:
            fond_j3 = np.concatenate(fonds)
    if scans:
        for nom, cle in (("S_poly", "poly_bkg"), ("S_gp", "gp_bkg")):
            if cle not in stock:
                continue
            t = time.time()
            out = []
            for a in range(0, M, lot):
                b = vers_tenseurs(stock, np.arange(a, min(M, a + lot)))
                out.append(scan_z(b["counts"], b[cle].float(), b["mask"]).cpu().numpy())
            temps[nom] = 1000 * (time.time() - t) / M
            zs[nom] = np.concatenate(out)
    return zs, temps, fond_j3


def indices(zs, mask, noms):
    """Pour chaque juge : Z max, position du max (fraction de l'histo), largeur du pic ; + accord entre juges."""
    nb = mask.sum(1)
    cols, argmaxes = [], []
    for n in noms:
        z = np.where(mask, zs[n], -np.inf)
        zm = z.max(1)
        am = z.argmax(1)
        proche = np.abs(np.arange(mask.shape[1])[None] - am[:, None]) <= 5
        larg = ((z > 0.5 * zm[:, None]) & proche & mask).sum(1)
        cols += [zm, am / np.maximum(nb - 1, 1), larg]
        argmaxes.append(am)
    A = np.stack(argmaxes, 1)
    med = np.median(A, 1, keepdims=True)
    accord = (np.abs(A - med) <= 2).sum(1)
    cols.append(accord)
    return np.stack(cols, 1).astype(float)
