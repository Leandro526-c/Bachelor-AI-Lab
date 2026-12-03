"""
Étape 3 : entraîner une famille de juges, seule (--population 1) ou en population évolutive (PBT).

Population Based Training (DeepMind, 2017) :
  1. on crée P réseaux avec des architectures (largeur, profondeur) et des réglages (lr, weight decay) variés ;
  2. un « tour » = chaque réseau s'entraîne `--pas` pas ;
  3. on note chacun sur le lot de SÉLECTION (AUC de « max du Z prédit » : bosse ou pas) ;
  4. le quart le moins bon copie un réseau du quart le meilleur (architecture + poids + optimiseur),
     puis on perturbe son lr et son weight decay (× 0,8 ou × 1,25) ;
  5. on recommence. Le meilleur réseau (poids moyennés EMA) est sauvegardé à chaque tour.

Exemples :
    python entrainer.py --famille J1 --population 1  --tours 20 --pas 500     # un seul modèle, pour vérifier
    python entrainer.py --famille J1 --population 16 --tours 40 --pas 400     # la population (une nuit pour J1+J2+J3)

Les stocks par défaut : stocks/entrainement.npz et stocks/selection.npz (voir generer_stocks.py).
"""
import argparse
import copy
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from commun import APPAREIL, auc, charger_stock, entrees, fond_polynome, scan_z, stock_sur_gpu, vers_tenseurs, z_max
from modeles import FAMILLES, construire, nb_parametres

AMP = APPAREIL.type == "cuda"


# ----------------------------------------------------------------------------------------------
class EMA:
    """Moyenne glissante des poids (souvent un peu meilleure et plus stable que les poids bruts).
    Le taux monte progressivement jusqu'à `decay`, pour que l'EMA suive dès les premiers pas."""

    def __init__(self, modele, decay=0.999):
        self.module = copy.deepcopy(modele).eval()
        for q in self.module.parameters():
            q.requires_grad_(False)
        self.decay, self.n = decay, 0

    @torch.no_grad()
    def update_parameters(self, modele):
        self.n += 1
        d = min(self.decay, (1 + self.n) / (10 + self.n))
        for e, q in zip(self.module.state_dict().values(), modele.state_dict().values()):
            if e.dtype.is_floating_point:
                e.mul_(d).add_(q.detach(), alpha=1 - d)
            else:
                e.copy_(q)

    def state_dict(self):
        return dict(module=self.module.state_dict(), n=self.n)

    def load_state_dict(self, sd):
        self.module.load_state_dict(sd["module"])
        self.n = sd["n"]


def preparer_lot(stock, idx, famille, refluctuer, gen):
    lot = vers_tenseurs(stock, idx)
    if refluctuer:
        # Nouvelle fluctuation de Poisson à chaque lot : données infinies (seulement pour J3, qui apprend le FOND,
        # car true_z dépend de la fluctuation et ne peut pas être recalculé à la volée).
        lam = lot["bkg"] + lot["mu"].unsqueeze(1) * lot["sig"]
        lot["counts"] = torch.poisson(lam.clamp(min=0), generator=gen) * lot["mask"]
        lot.pop("poly_bkg", None)
    return lot


def sortie_et_z(modele, lot, famille, avec_z=True):
    """Renvoie (par_bin, glob, z) ; pour J3, par_bin est le FOND prédit et z vient du scan."""
    x, extras = entrees(lot, FAMILLES[famille]["entree"])
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=AMP):
        par_bin, glob = modele(x, lot["mask"])
    par_bin, glob = par_bin.float(), glob.float()
    if FAMILLES[famille]["sortie"] == "fond":
        fond = torch.exp(torch.log(extras["fond_ref"].clamp(min=1e-3)) + par_bin.clamp(-5, 5)) * lot["mask"]
        z = scan_z(lot["counts"], fond.detach(), lot["mask"]) if avec_z else None
        return fond, glob, z
    return par_bin, glob, par_bin


def perte(modele, lot, famille):
    sortie, glob, _ = sortie_et_z(modele, lot, famille, avec_z=False)
    m = lot["mask"].float()
    if FAMILLES[famille]["sortie"] == "fond":
        b = lot["bkg"].clamp(min=1e-3)
        par_bin = ((sortie - b) ** 2 / b).clamp(max=1e4)        # écart au vrai fond, en unités de σ²
    else:
        tz = lot["true_z"]
        poids = 1 + tz.abs().clamp(max=10)                      # le pic compte plus que le reste
        par_bin = poids * (sortie - tz) ** 2
    l_bin = (par_bin * m).sum() / m.sum()
    l_glob = F.binary_cross_entropy_with_logits(glob, lot["label"].float())
    return l_bin + 0.1 * l_glob


@torch.no_grad()
def evaluer(modele, stock, famille, n_max=4000, lot_taille=256):
    modele.eval()
    M = min(len(stock["label"]), n_max)
    zs = []
    for a in range(0, M, lot_taille):
        lot = vers_tenseurs(stock, np.arange(a, min(M, a + lot_taille)))
        zs.append(sortie_et_z(modele, lot, famille)[2].cpu().numpy())
    modele.train()
    z = np.concatenate(zs)
    m, lab = stock["mask"][:M], stock["label"][:M]
    sb = stock["sig_bin"][:M]
    ok = lab == 1
    err = np.abs(z[ok, sb[ok]] - stock["true_z"][:M][ok, sb[ok]]).mean()
    return auc(z_max(z, m), lab), float(err)


# ----------------------------------------------------------------------------------------------
class Membre:
    def __init__(self, reglages, lr, wd, gen):
        self.reglages, self.lr, self.wd = reglages, lr, wd
        self.modele = construire(reglages).to(APPAREIL)
        self.ema = EMA(self.modele)
        self.opt = torch.optim.AdamW(self.modele.parameters(), lr=lr, weight_decay=wd)
        self.score, self.err, self.pas = float("nan"), float("nan"), 0
        self.lignee = f"{reglages['largeur']}x{reglages['profondeur']}-{gen}"

    def regler_opt(self):
        for g in self.opt.param_groups:
            g["lr"], g["weight_decay"] = self.lr, self.wd

    def copier_de(self, autre, rng):
        self.reglages = dict(autre.reglages)
        self.modele = copy.deepcopy(autre.modele)
        self.ema = EMA(self.modele)
        self.ema.load_state_dict(autre.ema.state_dict())
        self.opt = torch.optim.AdamW(self.modele.parameters(), lr=autre.lr, weight_decay=autre.wd)
        self.opt.load_state_dict(autre.opt.state_dict())
        self.lr = autre.lr * rng.choice([0.8, 1.25])
        self.wd = autre.wd * rng.choice([0.5, 2.0])
        self.lignee = autre.lignee
        self.regler_opt()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--famille", choices=list(FAMILLES), required=True)
    p.add_argument("--entrainement", default="stocks/entrainement.npz")
    p.add_argument("--selection", default="stocks/selection.npz")
    p.add_argument("--population", type=int, default=1)
    p.add_argument("--tours", type=int, default=20)
    p.add_argument("--pas", type=int, default=400, help="pas d'entraînement par réseau et par tour")
    p.add_argument("--lot", type=int, default=512)
    p.add_argument("--largeurs", type=int, nargs="+", default=[128, 160, 176],
                   help="largeurs tirées au hasard : avec les profondeurs 8/12/16, de 0,55 à 2,03 M de paramètres (plage décidée avec Leandro : 0,5 à 2 M)")
    p.add_argument("--profondeurs", type=int, nargs="+", default=[8, 12, 16])
    p.add_argument("--n_selection", type=int, default=4000, help="histos de sélection utilisés pour noter")
    p.add_argument("--refluctuer", action="store_true", help="J3 : nouvelle fluctuation de Poisson à chaque lot")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--stock_cpu", action="store_true",
                   help="garder le stock d'entraînement en RAM au lieu de le copier sur le GPU (plus lent)")
    p.add_argument("--sortie", default="modeles")
    args = p.parse_args()

    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    gen = torch.Generator(device=APPAREIL).manual_seed(args.seed)
    if args.refluctuer and args.famille != "J3":
        raise SystemExit("--refluctuer n'a de sens que pour J3 (true_z dépend de la fluctuation).")
    if args.famille == "J2":
        for s in (args.entrainement, args.selection):
            if "gp_bkg" not in np.load(s).files:
                raise SystemExit(f"{s} n'a pas de fond GP : lance d'abord  python ajouter_fonds.py {s}")

    tr = charger_stock(args.entrainement)
    sel = charger_stock(args.selection, n_max=args.n_selection)
    M = len(tr["label"])
    print(f"Appareil : {APPAREIL} | entraînement : {M} histos | sélection : {len(sel['label'])} histos")
    if not args.stock_cpu:
        utiles = ["counts", "mask", "label"] + {"J1": ["true_z"], "J2": ["true_z", "gp_bkg"],
                                                "J3": ["bkg", "poly_bkg"] + (["mu", "sig"] if args.refluctuer else [])}[args.famille]
        tr = {k: tr[k] for k in utiles}                 # on oublie les colonnes inutiles (RAM)
        tr = stock_sur_gpu(tr, utiles)
    sur_gpu = isinstance(tr["counts"], torch.Tensor)

    P = args.population
    membres = []
    for k in range(P):
        reg = dict(famille=args.famille, largeur=int(rng.choice(args.largeurs)),
                   profondeur=int(rng.choice(args.profondeurs)), dropout=float(rng.choice([0.0, 0.05, 0.1])))
        if P == 1:
            reg.update(largeur=max(args.largeurs), profondeur=max(args.profondeurs))
        lr = float(10 ** rng.uniform(-3.7, -2.7)) if P > 1 else 5e-4
        wd = float(10 ** rng.uniform(-5, -2)) if P > 1 else 1e-4
        membres.append(Membre(reg, lr, wd, k))
    for k, mb in enumerate(membres):
        print(f"  réseau {k:2d} : {mb.reglages['largeur']}x{mb.reglages['profondeur']}, "
              f"{nb_parametres(mb.modele) / 1e6:.2f} M paramètres, lr {mb.lr:.1e}")

    dossier = Path(args.sortie)
    dossier.mkdir(exist_ok=True)
    nom = f"{args.famille}_pop{P}"
    journal = open(dossier / f"{nom}_journal.csv", "w", newline="")
    ecr = csv.writer(journal)
    ecr.writerow(["tour", "reseau", "lignee", "largeur", "profondeur", "lr", "wd", "perte", "auc_selection", "err_z_au_pic", "secondes"])
    meilleur_global = -1.0
    t0 = time.time()

    for tour in range(1, args.tours + 1):
        for k, mb in enumerate(membres):
            ts = time.time()
            somme_pertes = torch.zeros((), device=APPAREIL)
            for _ in range(args.pas):
                if sur_gpu:
                    idx = torch.randint(0, M, (args.lot,), device=APPAREIL, generator=gen)
                else:
                    idx = np.sort(rng.integers(0, M, args.lot))
                lot = preparer_lot(tr, idx, args.famille, args.refluctuer, gen)
                l = perte(mb.modele, lot, args.famille)
                mb.opt.zero_grad(set_to_none=True)
                l.backward()
                torch.nn.utils.clip_grad_norm_(mb.modele.parameters(), 1.0)
                mb.opt.step()
                mb.ema.update_parameters(mb.modele)
                somme_pertes += l.detach()                 # pas de .item() à chaque pas : le GPU n'attend pas le CPU
                mb.pas += 1
            mb.score, mb.err = evaluer(mb.ema.module, sel, args.famille, n_max=args.n_selection)
            ecr.writerow([tour, k, mb.lignee, mb.reglages["largeur"], mb.reglages["profondeur"], f"{mb.lr:.2e}",
                          f"{mb.wd:.2e}", f"{somme_pertes.item() / args.pas:.4f}", f"{mb.score:.4f}", f"{mb.err:.3f}",
                          f"{time.time() - ts:.1f}"])
            journal.flush()
        classes = sorted(membres, key=lambda m: -m.score)
        tete = classes[0]
        dt = time.time() - t0
        print(f"tour {tour:3d}/{args.tours} | meilleur AUC {tete.score:.4f} (err Z au pic {tete.err:.2f}, "
              f"{tete.reglages['largeur']}x{tete.reglages['profondeur']}) | médiane "
              f"{np.median([m.score for m in membres]):.4f} | {dt / 60:.1f} min, reste ~{dt / tour * (args.tours - tour) / 60:.0f} min",
              flush=True)
        if tete.score > meilleur_global:
            meilleur_global = tete.score
            torch.save(dict(reglages=tete.reglages, etat=tete.ema.module.state_dict(), auc_selection=tete.score,
                            err_z=tete.err, tour=tour, lr=tete.lr, wd=tete.wd, lignee=tete.lignee),
                       dossier / f"{args.famille}_meilleur.pt")
        if P >= 4 and tour < args.tours:
            q = max(1, P // 4)
            for perdant in classes[-q:]:
                perdant.copier_de(classes[int(rng.integers(0, q))], rng)
    # À la fin, on garde aussi le meilleur de chaque lignée (pour un jury varié)
    lignees = {}
    for mb in sorted(membres, key=lambda m: -m.score):
        lignees.setdefault(mb.lignee, mb)
    for i, mb in enumerate(list(lignees.values())[:3]):
        torch.save(dict(reglages=mb.reglages, etat=mb.ema.module.state_dict(), auc_selection=mb.score,
                        err_z=mb.err, lignee=mb.lignee), dossier / f"{args.famille}_lignee{i + 1}.pt")
    journal.close()
    with open(dossier / f"{nom}_resume.json", "w") as f:
        json.dump(dict(famille=args.famille, population=P, tours=args.tours, pas=args.pas, lot=args.lot,
                       meilleur_auc_selection=meilleur_global, minutes=round((time.time() - t0) / 60, 1),
                       histos_entrainement=M, refluctuer=args.refluctuer), f, indent=2)
    print(f"Fini en {(time.time() - t0) / 60:.1f} min. Meilleur AUC sur la sélection : {meilleur_global:.4f} "
          f"-> {dossier / (args.famille + '_meilleur.pt')}")


if __name__ == "__main__":
    main()
