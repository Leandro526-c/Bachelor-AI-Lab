"""
Étape 1 : fabriquer les stocks de simulations avec le générateur OFFICIEL Bump_Generation.

On ne modifie jamais Bump_Generation : ce script écrit des fichiers de réglages (YAML) dans le
dossier de sortie, lance les deux scripts du dépôt (sample_functions.py puis generate.py) et
rassemble le résultat dans un seul fichier .npz « rembourré » à longueur fixe, pratique pour PyTorch.

Chaque stock a ses propres seeds AUX DEUX ÉTAPES : les fonds du lot de sélection et du lot de test
ne sont jamais ceux de l'entraînement.

Exemples (dans un terminal, PAS dans Jupyter) :
    python generer_stocks.py --bumpgen ../../Bump_Generation --nom test_rapide --histos 2000 --fonds 500 --seed 101
    python generer_stocks.py --bumpgen ../../Bump_Generation --nom entrainement --histos 1000000 --fonds 100000 --seed 1
    python generer_stocks.py --bumpgen ../../Bump_Generation --nom selection    --histos 20000   --fonds 20000  --seed 2
    python generer_stocks.py --bumpgen ../../Bump_Generation --nom test         --histos 20000   --fonds 20000  --seed 3

Option --sans exponential linear ... : retire des formes de fond (test « famille cachée »).
Option --seulement cosh_half       : ne garde que ces formes (pour tester sur une famille cachée).
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml

FONCTIONS = ["exponential", "linear", "one_over_x", "one_over_x_squared", "one_over_x_cubed",
             "one_over_x_to_4th", "one_over_x_to_nth", "parabola_half", "ln_negative",
             "cos_quarter", "cosh_half"]


def ecrire_config(bumpgen, dossier, args, fonctions):
    """Part de la config du dépôt et ne change que ce qu'il faut (seeds, tailles, dossiers, % de signal)."""
    with open(Path(bumpgen) / "config.yaml") as f:
        cfg = yaml.safe_load(f)
    cfg["functions"].update(output_dir=str((dossier / "functions").resolve()),
                            seed=int(args.seed) * 1000 + 17,
                            number_of_samples=int(args.fonds),
                            background_functions=fonctions)
    cfg["generate"].update(input_paths=[str((dossier / "functions").resolve())],
                           output_dir=str((dossier / "generated").resolve()),
                           seed=int(args.seed) * 1000 + 29,
                           pool=int(args.coeurs),
                           number_of_samples=int(args.histos),
                           percent_with_signal=float(args.pct_signal))
    if args.z_range:
        cfg["generate"]["z_range"] = list(args.z_range)
    chemin = dossier / "config_bumpgen.yaml"
    with open(chemin, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    return chemin, cfg


def lancer(bumpgen, script, config):
    t = time.time()
    subprocess.run([sys.executable, script, "--config", str(config.resolve())], cwd=bumpgen, check=True)
    return time.time() - t


def rassembler(dossier, n_pad):
    """Lit les .npy (une entrée par histo, longueurs variables) et fabrique des tableaux (M, n_pad)."""
    d = dossier / "generated"
    L = lambda nom: np.load(d / f"{nom}.npy", allow_pickle=True)
    counts, bkg, tz, sig, edges = L("bin_content"), L("background"), L("true_z"), L("signal_shape"), L("bin_edges")
    wm, names = L("wanted_z_and_mu"), L("names")
    M = len(counts)
    nb = np.array([len(c) for c in counts])
    if nb.max() > n_pad:
        raise SystemExit(f"Un histo a {nb.max()} bins > --pad {n_pad} : augmente --pad.")
    out = {k: np.zeros((M, n_pad), np.float32) for k in ("counts", "bkg", "true_z", "sig")}
    mask = np.zeros((M, n_pad), bool)
    lo, hi = np.zeros(M, np.float32), np.zeros(M, np.float32)
    for i in range(M):
        k = nb[i]
        out["counts"][i, :k] = counts[i]
        out["bkg"][i, :k] = bkg[i]
        out["true_z"][i, :k] = tz[i]
        out["sig"][i, :k] = sig[i]
        mask[i, :k] = True
        lo[i], hi[i] = edges[i][0], edges[i][-1]
    mu = wm[:, 1].astype(np.float32)
    label = (mu > 0).astype(np.int8)
    sig_bin = np.where(label == 1, out["sig"].argmax(1), -1).astype(np.int16)
    fam_txt = [str(np.ravel(n)[0]) for n in names]
    familles = sorted({next(f for f in sorted(FONCTIONS, key=len, reverse=True) if t.startswith(f)) for t in fam_txt})
    fam = np.array([familles.index(next(f for f in sorted(FONCTIONS, key=len, reverse=True) if t.startswith(f)))
                    for t in fam_txt], np.int8)
    return dict(**out, mask=mask, nbins=nb.astype(np.int16), label=label, sig_bin=sig_bin,
                wanted_z=wm[:, 0].astype(np.float32), mu=mu, famille=fam,
                familles=np.array(familles), m_min=lo, m_max=hi)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bumpgen", required=True, help="chemin de TA copie locale (clone) de Bump_Generation")
    p.add_argument("--nom", required=True, help="nom du stock, ex. entrainement / selection / test")
    p.add_argument("--histos", type=int, default=2000)
    p.add_argument("--fonds", type=int, default=500, help="nombre de fonds lisses différents (répétés avec d'autres fluctuations)")
    p.add_argument("--seed", type=int, required=True, help="UN SEED DIFFÉRENT PAR STOCK")
    p.add_argument("--coeurs", type=int, default=4)
    p.add_argument("--pct_signal", type=float, default=0.5)
    p.add_argument("--z_range", type=float, nargs=2, default=None, help="par défaut celui de Bump_Generation (1 à 10)")
    p.add_argument("--sans", nargs="*", default=[], help="formes de fond à retirer")
    p.add_argument("--seulement", nargs="*", default=[], help="ne garder que ces formes")
    p.add_argument("--pad", type=int, default=128)
    p.add_argument("--sortie", default="stocks")
    args = p.parse_args()

    fonctions = args.seulement or [f for f in FONCTIONS if f not in args.sans]
    dossier = Path(args.sortie) / args.nom
    dossier.mkdir(parents=True, exist_ok=True)
    config, cfg = ecrire_config(args.bumpgen, dossier, args, fonctions)
    print(f"Stock « {args.nom} » : {args.histos} histos à partir de {args.fonds} fonds ({len(fonctions)} formes)")

    t1 = lancer(args.bumpgen, "sample_functions.py", config)
    t2 = lancer(args.bumpgen, "generate.py", config)
    stock = rassembler(dossier, args.pad)
    np.savez_compressed(Path(args.sortie) / f"{args.nom}.npz", **stock)
    with open(Path(args.sortie) / f"{args.nom}_infos.yaml", "w") as f:
        yaml.safe_dump(dict(nom=args.nom, histos=int(len(stock["label"])), avec_bosse=int(stock["label"].sum()),
                            fonctions=fonctions, secondes_fonds=round(t1, 1), secondes_generation=round(t2, 1),
                            histos_par_seconde=round(len(stock["label"]) / t2, 1), config_bumpgen=cfg), f,
                       sort_keys=False, allow_unicode=True)
    print(f"Fini : {Path(args.sortie) / (args.nom + '.npz')}  ({len(stock['label'])} histos, "
          f"{len(stock['label']) / t2:.1f} histos/s pour l'étape 2)")


if __name__ == "__main__":
    main()
