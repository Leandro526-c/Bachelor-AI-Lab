"""
Outils partagés : chargement des stocks, fond polynomial, scan de vraisemblance vectorisé (GPU),
entrées des réseaux, mesures (AUC…).

Le scan reproduit EXACTEMENT la définition de `true_z` de Bump_Generation (workspace.py) :
hypothèse = gaussienne de largeur 1 bin centrée sur chaque bin, normalisée à 1 sur l'histo,
μ̂ ajusté par vraisemblance de Poisson avec le fond FIXÉ, q0 = 2 [NLL(0) − NLL(μ̂)], Z = signe(μ̂)·√q0.
La seule différence : on fait tous les bins de tous les histos d'un coup (Newton vectorisé) au lieu
d'une boucle Python, d'où un facteur ~1000 en vitesse.
"""
import numpy as np
import torch

APPAREIL = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ----------------------------------------------------------------------------------------------
# Chargement
# ----------------------------------------------------------------------------------------------
def charger_stock(chemin, n_max=None):
    d = np.load(chemin, allow_pickle=False)
    s = {k: d[k] for k in d.files}
    if n_max is not None:
        M = len(s["label"])
        for k, v in s.items():
            if k != "familles" and v.ndim >= 1 and len(v) == M:
                s[k] = v[:n_max]
    return s


def vers_tenseurs(stock, idx, cles=("counts", "bkg", "true_z", "sig", "mask", "label", "mu", "gp_bkg", "poly_bkg"), appareil=APPAREIL):
    out = {}
    for k in cles:
        if k in stock:
            v = stock[k]
            if isinstance(v, torch.Tensor):            # stock déjà sur le GPU : simple indexation, rien à copier
                out[k] = v[idx]
            else:
                out[k] = torch.from_numpy(np.ascontiguousarray(v[idx])).to(appareil, non_blocking=True)
    out["mask"] = out["mask"].bool()
    return out


def stock_sur_gpu(stock, cles):
    """Copie une fois pour toutes les colonnes utiles du stock dans la mémoire du GPU (et libère la RAM).
    Les lots sont ensuite tirés directement sur le GPU : plus d'attente du CPU entre deux pas.
    Renvoie le stock modifié, ou le stock intact si la carte n'a pas assez de mémoire."""
    if APPAREIL.type != "cuda":
        return stock
    gpu = {}
    try:
        for k in cles:
            if k in stock:
                v = torch.from_numpy(stock[k])
                gpu[k] = (v.bool() if k == "mask" else v).to(APPAREIL)
    except torch.OutOfMemoryError:
        del gpu
        torch.cuda.empty_cache()
        print("  pas assez de mémoire GPU : le stock reste en RAM (plus lent, mais ça marche)")
        return stock
    stock = dict(stock)
    stock.update(gpu)
    go = sum(v.numel() * v.element_size() for v in gpu.values()) / 1e9
    print(f"  stock d'entraînement copié sur le GPU : {', '.join(gpu)} ({go:.1f} Go)")
    return stock


# ----------------------------------------------------------------------------------------------
# Fond « classique » : régression de Poisson log-polynomiale (IRLS), vectorisée
# ----------------------------------------------------------------------------------------------
def base_polynome(mask, degre):
    """x ∈ [-1, 1] sur les bins valides de chaque histo ; renvoie (B, N, degre+1) en polynômes de Legendre."""
    B, N = mask.shape
    L = mask.sum(1, keepdim=True).clamp(min=2).double()
    i = torch.arange(N, device=mask.device).double().expand(B, N)
    x = (2 * i / (L - 1) - 1).clamp(-1, 1)
    P = [torch.ones_like(x), x]
    for n in range(1, degre):
        P.append(((2 * n + 1) * x * P[n] - n * P[n - 1]) / (n + 1))
    return torch.stack(P[: degre + 1], -1)


def _irls(n, m, X, iterations):
    D = X.shape[-1]
    eye = 1e-8 * torch.eye(D, dtype=torch.float64, device=n.device)
    z = torch.log(n + 0.5)              # départ : moindres carrés pondérés sur log(n + 0,5)
    W = (n + 0.5) * m
    for _ in range(iterations + 1):
        XtW = X.transpose(1, 2) * W.unsqueeze(1)
        beta = torch.linalg.solve(XtW @ X + eye, (XtW @ z.unsqueeze(-1))).squeeze(-1)
        eta = (X @ beta.unsqueeze(-1)).squeeze(-1).clamp(-30, 30)
        lam = torch.exp(eta)
        z = eta + (n - lam) / lam
        W = lam * m
    dev = (2 * (lam - n + torch.where(n > 0, n * torch.log(n / lam), torch.zeros_like(n))) * m).sum(1)
    return lam * m, dev


@torch.no_grad()
def fond_polynome(counts, mask, degre=6, iterations=25, bords=(0.25, 1, 4, 16, 1e6)):
    """Fond « classique » : régression de Poisson avec log(fond) = polynôme de Legendre de degré `degre`
    + log(1 + ε − u) (chute au bout du spectre, comme la fonction dijet) + log(u + 1/L) (pente au début).
    On essaie plusieurs ε (en unités de bins) et on garde, pour chaque histo, le meilleur ajustement.
    Sur les fonds de Bump_Generation, c'est nettement mieux qu'un polynôme seul (cahier de labo, 3 déc.)."""
    n, m = counts.double(), mask.double()
    B, N = mask.shape
    L = mask.sum(1, keepdim=True).double().clamp(min=2)
    u = (torch.arange(N, device=mask.device).double()[None] / (L - 1)).clamp(0, 1)
    P = base_polynome(mask, degre)
    meilleur, dev_min = None, None
    for e in bords:
        X = torch.cat([P, torch.log(1 + e / L - u).unsqueeze(-1), torch.log(u + 1 / L).unsqueeze(-1)], -1)
        X = X * m.unsqueeze(-1)
        lam, dev = _irls(n, m, X, iterations)
        if meilleur is None:
            meilleur, dev_min = lam, dev
        else:
            k = dev < dev_min
            meilleur, dev_min = torch.where(k[:, None], lam, meilleur), torch.minimum(dev, dev_min)
    return meilleur.float()


# ----------------------------------------------------------------------------------------------
# Scan de vraisemblance vectorisé (fond donné)
# ----------------------------------------------------------------------------------------------
def gabarits(mask, largeur=1.0):
    """S[b, j, i] : gaussienne (σ = `largeur` bins) centrée sur le bin j, évaluée aux bins i, somme = 1."""
    B, N = mask.shape
    i = torch.arange(N, device=mask.device, dtype=torch.float64)
    S = torch.exp(-0.5 * ((i[None, :] - i[:, None]) / largeur) ** 2)  # (j, i)
    S = S.unsqueeze(0) * mask.double().unsqueeze(1)                    # bins invalides à 0
    return S / S.sum(-1, keepdim=True).clamp(min=1e-300)


@torch.no_grad()
def scan_z(counts, fond, mask, largeur=1.0, iterations=30, lot=128):
    """Z(bin) pour une hypothèse gaussienne à chaque bin, fond fixé. Renvoie (B, N), 0 hors histo."""
    sorties = []
    for a in range(0, counts.shape[0], lot):
        n = counts[a:a + lot].double().unsqueeze(1)               # (b, 1, N)
        b = fond[a:a + lot].double().clamp(min=1e-12).unsqueeze(1)
        mk = mask[a:a + lot]
        S = gabarits(mk, largeur)                                  # (b, N, N)
        m = mk.double().unsqueeze(1)
        # borne basse de μ : b + μ s > 0 partout
        ratio = torch.where(S > 1e-12, b / S.clamp(min=1e-300), torch.full_like(S, float("inf")))
        mu_min = -ratio.min(-1).values * (1 - 1e-6)               # (b, N)
        # départ : un pas de Newton depuis μ = 0
        g0 = (S * (1 - n / b) * m).sum(-1)
        h0 = (S * S * n / b ** 2 * m).sum(-1).clamp(min=1e-12)
        mu = torch.maximum(-g0 / h0, mu_min)
        for _ in range(iterations):
            lam = (b + mu.unsqueeze(-1) * S).clamp(min=1e-12)
            g = (S * (1 - n / lam) * m).sum(-1)
            h = (S * S * n / lam ** 2 * m).sum(-1)
            pas = torch.where(h > 1e-12, g / h.clamp(min=1e-12), torch.sign(g) * 1e30)
            nouveau = mu - pas
            mu = torch.where(nouveau <= mu_min, 0.5 * (mu + mu_min), nouveau)
        lam = (b + mu.unsqueeze(-1) * S).clamp(min=1e-12)
        nll_alt = ((lam - n * torch.log(lam)) * m).sum(-1)
        nll_0 = ((b - n * torch.log(b)) * m).sum(-1)              # (b, 1) -> broadcast
        q0 = (2 * (nll_0 - nll_alt)).clamp(min=0)
        z = torch.sign(mu) * torch.sqrt(q0)
        sorties.append((z * mk.double()).float())
    return torch.cat(sorties)


# ----------------------------------------------------------------------------------------------
# Entrées des réseaux
# ----------------------------------------------------------------------------------------------
def log_normalise(counts, mask):
    y = torch.log(counts.float() + 0.5)
    m = mask.float()
    k = m.sum(1, keepdim=True).clamp(min=1)
    moy = (y * m).sum(1, keepdim=True) / k
    et = torch.sqrt((((y - moy) * m) ** 2).sum(1, keepdim=True) / k).clamp(min=1e-3)
    return ((y - moy) / et) * m, moy, et


def pulls(counts, fond, mask, coupe=20.0):
    p = (counts.float() - fond) / torch.sqrt(fond.clamp(min=0.5))
    return p.clamp(-coupe, coupe) * mask.float()


def entrees(lot, sorte):
    """Empile les canaux d'entrée. sorte ∈ {'brut', 'poly', 'gp'}. Renvoie (x, extras)."""
    n, mk = lot["counts"], lot["mask"]
    ln, moy, et = log_normalise(n, mk)
    canaux = [ln, mk.float()]
    extras = {"moy": moy, "et": et}
    if sorte in ("poly", "gp"):
        if sorte == "poly":
            fond = lot.get("poly_bkg")
            if fond is None:
                fond = fond_polynome(n, mk)
                lot["poly_bkg"] = fond
        else:
            fond = lot["gp_bkg"].float()
        canaux.append(pulls(n, fond, mk) / 5)
        canaux.append(((torch.log(fond.clamp(min=1e-3)) - moy) / et) * mk.float())
        extras["fond_ref"] = fond
    return torch.stack(canaux, 1), extras


N_CANAUX = {"brut": 2, "poly": 4, "gp": 4}


# ----------------------------------------------------------------------------------------------
# Mesures
# ----------------------------------------------------------------------------------------------
def auc(score, label):
    """Aire sous la courbe ROC (probabilité qu'un histo avec bosse ait un score plus haut qu'un sans)."""
    score, label = np.asarray(score, float), np.asarray(label).astype(bool)
    ordre = np.argsort(score)
    rangs = np.empty(len(score))
    rangs[ordre] = np.arange(1, len(score) + 1)
    n1, n0 = label.sum(), (~label).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((rangs[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def z_max(z, mask):
    return np.where(mask, z, -np.inf).max(1)


def meilleur_seuil(score, label):
    """Seuil qui maximise la précision (choisi sur le lot de SÉLECTION, jamais sur le test)."""
    s = np.unique(np.round(score, 3))
    acc = [((score > t) == label.astype(bool)).mean() for t in s]
    i = int(np.argmax(acc))
    return float(s[i]), float(acc[i])
