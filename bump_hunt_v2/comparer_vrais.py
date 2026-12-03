"""
Étape 5 (bonus) : comparaison rapide avec les 100 histos du premier challenge et la boîte noire.

Le prof l'a dit : la nouvelle publication (Bump_Generation) corrige les erreurs de la première, donc
ces 100 histos ne sont PLUS la référence. On les regarde seulement pour comparer avec l'ancien score (92 %).
Attention : les réseaux ont appris sur les fonds de Bump_Generation (jusqu'à 10⁶ événements par bin),
alors que ces histos en ont 15 à 4 500 : c'est un test « hors distribution ».

    python comparer_vrais.py --training ../bump-hunt/donnees/training.csv --black_box ../bump-hunt/donnees/black_box.csv
"""
import argparse
import pickle

import numpy as np
import pandas as pd

from ajouter_fonds import gp_un_histo
from juges import calculer_juges, charger_modeles, indices


def lire(csv, pad=256):
    df = pd.read_csv(csv)
    ids = list(dict.fromkeys(df["hist_id"]))
    M = len(ids)
    counts = np.zeros((M, pad), np.float32)
    mask = np.zeros((M, pad), bool)
    label = np.zeros(M, np.int8)
    for i, h in enumerate(ids):
        d = df[df.hist_id == h]
        n = d["counts"].to_numpy()
        counts[i, :len(n)], mask[i, :len(n)] = n, True
        if "label" in d:
            label[i] = d["label"].iloc[0]
    nb = mask.sum(1).astype(np.int16)
    gp = np.zeros_like(counts)
    for i in range(M):
        gp[i, :nb[i]] = gp_un_histo((counts[i, :nb[i]], 0.05))
    return ids, dict(counts=counts, mask=mask, label=label, nbins=nb, gp_bkg=gp)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--training", required=True)
    p.add_argument("--black_box", required=True)
    p.add_argument("--modeles", default="modeles")
    p.add_argument("--resultats", default="resultats")
    args = p.parse_args()

    with open(f"{args.resultats}/meta_juge.pkl", "rb") as f:
        mj = pickle.load(f)
    modeles = {k: v for k, v in {**charger_modeles(args.modeles), **charger_modeles(args.modeles, "*_lignee*.pt")}.items()
               if k in mj["noms"]}

    for nom_csv, csv in (("100 histos du premier challenge", args.training), ("boîte noire", args.black_box)):
        ids, s = lire(csv)
        zs, _, _ = calculer_juges(s, modeles)
        X = indices(zs, s["mask"], mj["noms"])
        proba = mj["meta"].predict_proba(X)[:, 1]
        print(f"\n=== {nom_csv} ===")
        if nom_csv.startswith("100"):
            for n in mj["noms"]:
                zm = np.where(s["mask"], zs[n], -np.inf).max(1)
                print(f"  {n:8s} : {((zm > mj['seuils'][n]) == s['label'].astype(bool)).mean():.0%}")
            print(f"  méta-juge : {((proba > mj['seuil_meta']) == s['label'].astype(bool)).mean():.0%}"
                  f"   (rappel : ancien scan de vraisemblance 92 %)")
        else:
            for h, pr in zip(ids, proba):
                print(f"  {h} : P(bosse) = {pr:.2f}  ->  {'BOSSE' if pr > mj['seuil_meta'] else 'fond seul'}")


if __name__ == "__main__":
    main()
