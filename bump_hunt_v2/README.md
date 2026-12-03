# Bump Hunt v2 : un jury d'IA sur les données de Bump_Generation

Objectif : détecter une bosse dans un spectre de masse **et** prédire sa significance Z bin par bin, sur les
données du générateur officiel [Bump_Generation](https://github.com/theresa-reisch/Bump_Generation)
(la « nouvelle publication » qui corrige le premier challenge). La référence est `true_z`, le scan de
vraisemblance calculé avec le **vrai** fond : c'est la limite théorique (Neyman–Pearson).

Le dépôt de Theresa n'est **jamais modifié** : on le clone à côté et nos scripts l'appellent.

## Le système

| Juge | Ce qu'il voit | Ce qu'il apprend |
| --- | --- | --- |
| **J1 « BumpNet »** | les comptages | `true_z` dans chaque bin |
| **J2 « réseau + GP »** | comptages + pulls d'un fond par processus gaussien | `true_z` dans chaque bin |
| **J3 « fond appris »** | comptages + pulls d'un fond polynomial | le **fond** lisse, puis scan de vraisemblance → Z |
| **S_poly**, **S_gp** | les comptages | rien : scans classiques (fond polynomial + bords, ou GP) |
| **méta-juge** | Z max, position, largeur du pic de chaque juge + accord entre juges | régression logistique (~20 poids) |

Chaque famille de réseaux peut être entraînée en **population évolutive** (Population Based Training) :
16 réseaux d'architectures variées, les moins bons copient les meilleurs à chaque tour.

## Installation (Windows, une fois, dans PowerShell)

```powershell
# 1. Installer Git, puis FERMER et rouvrir PowerShell
winget install --id Git.Git -e

# 2. Un dossier de travail, avec les deux dépôts côte à côte
cd ~
mkdir CERN
cd CERN
git clone https://github.com/Leandro526-c/Bachelor-AI-Lab.git        # ton dépôt (une fenêtre de connexion GitHub peut s'ouvrir)
git clone https://github.com/theresa-reisch/Bump_Generation.git      # celui de Theresa, en lecture seule

# 3. Les bibliothèques, dans le Python où PyTorch + CUDA marche déjà
cd Bachelor-AI-Lab\bump_hunt_v2
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"   # doit afficher True
pip install -r requirements.txt
```

Si la ligne de vérification n'affiche pas `True`, installe PyTorch avec CUDA avec la commande exacte de
https://pytorch.org/get-started/locally/ (Windows, Pip, CUDA). Les jours suivants : `cd ~\CERN\Bachelor-AI-Lab`,
puis `git pull` pour récupérer les mises à jour.

Tout se lance **dans un terminal**, pas dans Jupyter (le multiprocessing de Windows n'aime pas les notebooks).

## Lancer, dans l'ordre

```bash
# 0. Essai complet en petit (≈ 10 min) : vérifie que tout marche avant de lancer les nuits
python generer_stocks.py --bumpgen ../../Bump_Generation --nom entrainement --histos 20000 --fonds 2000 --seed 1 --coeurs 20
python generer_stocks.py --bumpgen ../../Bump_Generation --nom selection    --histos 2000  --fonds 2000 --seed 2 --coeurs 20
python generer_stocks.py --bumpgen ../../Bump_Generation --nom test         --histos 2000  --fonds 2000 --seed 3 --coeurs 20
python ajouter_fonds.py stocks/entrainement.npz --coeurs 20
python ajouter_fonds.py stocks/selection.npz --coeurs 20
python ajouter_fonds.py stocks/test.npz --coeurs 20
python entrainer.py --famille J1 --tours 5 --pas 200
python evaluer.py

# 1. Les vrais stocks (≈ 1 h 30 ; taille limitée par la RAM, voir le cahier de labo) — UN SEED DIFFÉRENT PAR STOCK
python generer_stocks.py --bumpgen ../../Bump_Generation --nom entrainement --histos 2000000 --fonds 200000 --seed 1 --coeurs 20
python generer_stocks.py --bumpgen ../../Bump_Generation --nom selection    --histos 20000   --fonds 20000  --seed 2 --coeurs 20
python generer_stocks.py --bumpgen ../../Bump_Generation --nom test         --histos 50000   --fonds 50000  --seed 3 --coeurs 20
python ajouter_fonds.py stocks/entrainement.npz --coeurs 20
python ajouter_fonds.py stocks/selection.npz --coeurs 20
python ajouter_fonds.py stocks/test.npz --coeurs 20

# 2. Un modèle seul par famille (vérification, ≈ 20 min chacun) : regarder dans le journal CSV quand l'AUC plafonne
python entrainer.py --famille J1 --population 1 --tours 20 --pas 1000
python entrainer.py --famille J2 --population 1 --tours 20 --pas 1000
python entrainer.py --famille J3 --population 1 --tours 20 --pas 1000 --refluctuer

# 3. Les populations (≈ 7 h chacune : J1 jeudi soir, J2 vendredi journée, J3 vendredi soir)
python entrainer.py --famille J1 --population 16 --tours 40 --pas 1000
python entrainer.py --famille J2 --population 16 --tours 40 --pas 1000
python entrainer.py --famille J3 --population 16 --tours 40 --pas 1000 --refluctuer

# 4. Méta-juge + examen sur le test simulé (une seule fois à la fin)
python ancien_scan.py stocks/test.npz --n 5000 --coeurs 20   # l'ancien scan du premier challenge, pour comparer (≈ 10 min)
python evaluer.py --jury lignees

# 5. Bonus : comparaison rapide avec les 100 histos du premier challenge et la boîte noire
python comparer_vrais.py --training chemin/training.csv --black_box chemin/black_box.csv
```

Les sorties : `modeles/` (réseaux + journaux CSV de chaque tour), `resultats/tableau.md` et
`resultats/resultats.json` (tous les chiffres), `figures/` (les images pour la présentation).

## Ordres de grandeur

Mesurés sur le PC de calcul du projet pendant l'essai en petit du 3 décembre 2026 (caractéristiques : section « Matériel » de `CAHIER_DE_LABO.md`).

| Étape | Mesure | Conséquence |
| --- | --- | --- |
| `generer_stocks.py` | ≈ 830 histos/s | 2 M d'histos en ≈ 40 min |
| `entrainer.py` (réseau 192×16, lot 512) | ≈ 50 ms par pas | 40 000 pas × 16 réseaux ≈ 7 h par famille |
| RAM | ≈ 8 Go par million d'histos au pic (estimation) | 32 Go → 2 M d'histos au maximum |
| Scan de vraisemblance vectorisé | reproduit `true_z` (écart moyen 0,005) | ≈ 1 000× plus rapide que la boucle de Bump_Generation |

## Ce qu'on a appris en construisant (détails dans `../CAHIER_DE_LABO.md`)

- Les fonds de Bump_Generation vont jusqu'à 10⁶ événements par bin : la moindre erreur relative de
  modélisation du fond devient une fausse bosse. Les scans classiques (polynôme + bords, GP) plafonnent
  autour d'AUC 0,67, alors que l'oracle (vrai fond) est à ≈ 0,93. C'est là que les réseaux ont de la marge.
- Pour les déficits (Z < 0) dans les bins presque vides, `true_z` de Bump_Generation peut dépasser la
  borne physique (son ajustement laisse le fond + signal devenir négatif, coupé à 10⁻¹²). Sans effet sur
  les bosses (Z > 0).
