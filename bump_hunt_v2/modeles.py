"""
Les réseaux. Tous sont « entièrement convolutifs » : ils sortent une valeur PAR BIN et acceptent
n'importe quel nombre de bins (on rembourre et on donne un masque).

Familles de juges :
  J1 « BumpNet »      : comptages bruts                       -> Z par bin
  J2 « réseau + GP »  : comptages + pulls du fond GP          -> Z par bin
  J3 « fond appris »  : comptages + pulls du fond polynomial  -> FOND par bin, puis scan de vraisemblance -> Z
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from commun import N_CANAUX

FAMILLES = {
    "J1": dict(entree="brut", sortie="z"),
    "J2": dict(entree="gp", sortie="z"),
    "J3": dict(entree="poly", sortie="fond"),
}


class Bloc(nn.Module):
    """Bloc résiduel : conv dilatée (voit loin) -> normalisation -> GELU -> conv 1x1."""

    def __init__(self, c, dilatation, dropout):
        super().__init__()
        self.conv = nn.Conv1d(c, c, 3, padding=dilatation, dilation=dilatation)
        self.norm = nn.GroupNorm(8, c)
        self.proj = nn.Conv1d(c, c, 1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, m):
        h = self.proj(self.drop(F.gelu(self.norm(self.conv(x)))))
        return (x + h) * m


class Reseau(nn.Module):
    """
    Entrée multi-échelles (noyaux 3, 5, 9, 15 en parallèle, comme BumpNet), puis `profondeur` blocs
    résiduels aux dilatations 1, 2, 4, 8, 16, 1, 2… : un bin « voit » tout l'histo après quelques blocs.
    Deux sorties : une valeur par bin (Z ou correction du log du fond) et un score global « bosse ou pas »
    (tâche auxiliaire, aide à l'apprentissage).
    """

    def __init__(self, famille="J1", largeur=96, profondeur=12, dropout=0.05):
        super().__init__()
        self.reglages = dict(famille=famille, largeur=largeur, profondeur=profondeur, dropout=dropout)
        self.famille = famille
        cin = N_CANAUX[FAMILLES[famille]["entree"]]
        q = largeur // 4
        self.entree = nn.ModuleList([nn.Conv1d(cin, q, k, padding=k // 2) for k in (3, 5, 9, 15)])
        self.blocs = nn.ModuleList([Bloc(largeur, 2 ** (i % 5), dropout) for i in range(profondeur)])
        self.tete = nn.Sequential(nn.Conv1d(largeur, largeur, 1), nn.GELU(), nn.Conv1d(largeur, 2, 1))

    def forward(self, x, mask):
        m = mask.unsqueeze(1).to(x.dtype)
        h = torch.cat([F.gelu(c(x)) for c in self.entree], 1) * m
        for b in self.blocs:
            h = b(h, m)
        o = self.tete(h)
        par_bin = o[:, 0] * mask
        glob = torch.where(mask, o[:, 1], torch.full_like(o[:, 1], -1e4)).amax(1)
        return par_bin, glob


def nb_parametres(modele):
    return sum(p.numel() for p in modele.parameters())


def construire(reglages):
    return Reseau(**reglages)
