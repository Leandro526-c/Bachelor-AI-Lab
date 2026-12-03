# Cahier de labo : stage CERN, Bump Hunt

Ce cahier garde la trace de **tout ce qui a été testé** dans ce projet, y compris les essais qui n'ont pas été retenus, avec les raisons, les méthodes et les résultats. Il sert à ce que toute personne ayant accès au dépôt puisse suivre l'historique scientifique complet.

## Règles

- **Une entrée par test**, expérience ou analyse. **La plus récente en haut.**
- Date et heure en **heure de Zurich** (Europe/Zurich). Une entrée reconstituée après coup est marquée *(rétroactive)* ; si l'heure exacte n'a pas été notée, elle est indiquée « heure non consignée ».
- Un test abandonné ou un résultat négatif est consigné comme les autres : c'est souvent là qu'on apprend le plus.
- Les dépôts tiers (ex. `theresa-reisch/Bump_Generation`) sont **en lecture seule** : on les clone et on les lit, on ne les modifie jamais.

## Modèle d'entrée

```markdown
### AAAA-MM-JJ HH:MM — Titre court
- **Statut :** retenu | abandonné | en cours | exploration
- **Objectif :** ce qu'on cherche à savoir, et pourquoi.
- **Méthode et paramètres :** ce qui a été fait, avec les réglages (seuils, lr, tailles…).
- **Données :** fichiers, nombre d'histogrammes, simulations.
- **Résultats :** chiffres (précision, Z, temps de calcul…) avec leur incertitude.
- **Conclusions :** ce qu'on en tire ; si abandonné, pourquoi.
- **Prochaines étapes :** ce que ça ouvre.
```

---

## Entrées

### 2026-12-03 ~10:30 — Lecture du générateur Bump_Generation (dépôt de theresa-reisch)
- **Statut :** exploration
- **Objectif :** comprendre le générateur de données d'entraînement reçu comme suite du Bump Hunt, et voir s'il peut produire des fonds plus réalistes que mon simulateur.
- **Méthode et paramètres :** clone local en **lecture seule** de https://github.com/theresa-reisch/Bump_Generation (aucune modification, aucun push, aucune issue). Lecture du code et génération d'un petit lot avec la configuration par défaut. C'est le générateur isolé de BumpNet (arXiv 2509.16282, JHEP02(2025)122) :
  - 11 formes de fond analytiques décroissantes (`sample_functions.py`) ;
  - signal = gaussienne d'environ 1 bin, amplitude μ calibrée pour que le Z d'Asimov vaille le Z voulu ;
  - bruit de Poisson ;
  - cible de régression `true_z` par bin, calculée avec le **vrai** fond.
- **Données :** histogrammes générés par le code, configuration par défaut.
- **Résultats :** 110 histogrammes générés en **3,5 s**. Écarts importants avec les données du challenge :
  - jusqu'à **10⁶ événements** dans le 1er bin (challenge : ≈ 200–4 500) ;
  - **moins de 1 événement** dans le dernier bin (challenge : ≈ 15–50) ;
  - une bosse dans **100 %** des histogrammes (challenge : 50 %).
- **Conclusions :** l'outil est rapide et bien conçu (cible Z par bin intéressante pour un réseau), mais ses réglages par défaut ne ressemblent pas aux données du challenge. Tel quel, il reproduirait le problème déjà vu : « une IA vaut ce que vaut son simulateur ».
- **Prochaines étapes :** dans une **copie perso**, ajouter les 3 familles de fond du challenge (dijet, chute brutale, plancher plat) à `functions.py`, régler les plages de comptage et la fraction d'histogrammes avec bosse, puis réentraîner.

### 2026-12-02 (heure non consignée) — Présentation « Bump Hunt, Act II » *(rétroactive)*
- **Statut :** retenu (synthèse)
- **Objectif :** présenter au responsable de stage les progrès depuis le 4 novembre, et répondre à la question laissée ouverte : une vraisemblance de Poisson peut-elle battre ~89 % ?
- **Méthode et paramètres :** synthèse des entrées du 3–4 novembre ci-dessous ; présentation HTML interactive (scan Z en 3D, seuil réglable).
- **Données :** 100 histogrammes étiquetés (`training.csv`), 10 de la boîte noire (`black_box.csv`).
- **Résultats :** scan de vraisemblance **92 %** (89–92 % pour un seuil de 3,25 à 3,75), erreur statistique **±3 %** ; plafond réaliste **≈ 95 %**.
- **Conclusions :**
  - Ma conclusion du 4 novembre (« ~89 % est une limite physique ») était **fausse** : c'était la limite de mon modèle de fond et de mon simulateur, pas des données.
  - Avec un bon modèle de fond, la méthode physique bat le réseau entraîné sur des simulations imparfaites.
  - 86, 88 et 89 % sont statistiquement équivalents avec 100 tests.
- **Prochaines étapes :** fonds simulés plus proches de train_013, 049, 056, 099 ; donner la courbe Z(m) au réseau ; spectres réels (CERN Open Data, HEPData) avec bosses injectées.

### 2026-11-03/04 (heure non consignée) — Combinaison IA + Z par un « juge » logistique *(rétroactive)*
- **Statut :** abandonné (moins bon que le scan seul)
- **Objectif :** combiner le réseau et le Z du scan pour dépasser chacun des deux.
- **Méthode et paramètres :** `fabriquer_sims_Z.py` calcule Z sur 5 000 simulations (réparti sur tous les cœurs CPU avec `ProcessPoolExecutor`, lancé en terminal car le multiprocessing Windows ne marche pas dans Jupyter). `combinaison_IA_scan.py` apprend une régression logistique : **0,87·logit(IA) + 0,38·Z − 1,46**.
- **Données :** 5 000 simulations (`simulateur_realiste.py`) pour l'apprentissage ; 100 vrais histos pour le test.
- **Résultats :** **89 %** sur les vrais, contre 92 % pour le scan seul.
- **Conclusions :** le juge hérite des angles morts du simulateur (certains vrais fonds ne sont pas imités). Abandonné tant que le simulateur n'est pas meilleur.
- **Prochaines étapes :** reprendre après amélioration des fonds simulés.

### 2026-11-03/04 (heure non consignée) — Scan de vraisemblance sur masse et largeur *(rétroactive)*
- **Statut :** retenu (meilleure méthode)
- **Objectif :** remplacer la règle à fenêtre fixe par une vraie recherche de bosse avec un fond adapté à chaque histogramme.
- **Méthode et paramètres :** `scan_vraisemblance.py` :
  - fond = meilleur de 4 familles (dijet, chute brutale, plancher plat, exp(polynôme 4)), ajusté par vraisemblance de Poisson, déviance D = 2 Σ [μ − n + n ln(n/μ)] ;
  - gaussienne de largeur 0,5 à 4 bins glissée partout, sauf 3 bins à chaque bord, puis ajustement complet fond + gaussienne ;
  - Z = √ΔD ; bosse si **Z > 3,5**. Environ 2 s par histogramme.
- **Données :** `training.csv` (100 histos), `black_box.csv` (10) ; Z enregistrés dans `vrais_Z.csv`.
- **Résultats :**
  - **92 %** sur les 100 (89–92 % pour un seuil entre 3,25 et 3,75) ;
  - train_003 : Z = 7,0 à 657 GeV, identique à l'ajustement manuel Regline ;
  - 5 bosses noyées, Z entre **2,5 et 3,3** : train_004, 064, 075, 092, 097 ;
  - 3 fausses alarmes : train_010, 029, 087 ;
  - boîte noire : bosses dans **002** (Z 3,8), **003**, **004**, **006** (bosse large, Z 4,5) ; fond seul : 001, 005, 007, 008, 009, 010 (Z 3,3, avec réserve).
- **Conclusions :** les bosses noyées sont dans les fluctuations du fond ; les trouver ferait exploser les fausses alarmes. Plafond réaliste ≈ 95 %. Ne pas régler la méthode jusqu'à 100/100 sur ces mêmes 100 histos.
- **Prochaines étapes :** garder une partie des données de côté pour la validation ; tester sur d'autres jeux.

### 2026-11-03/04 (heure non consignée) — Simulateur réaliste et ensemble de 5 réseaux *(rétroactive)*
- **Statut :** simulateur retenu ; gain de l'IA nul
- **Objectif :** vérifier si l'IA plafonnait à cause d'un simulateur trop éloigné des vraies données.
- **Méthode et paramètres :** `simulateur_realiste.py` construit à partir des vrais fichiers : bins égaux (30 à 200), 3 familles de fond (dijet 50 %, chute brutale 35 %, plancher plat 15 %), bosses ≈ 1 bin (1 sur 10 de 2 à 4 bins), 4–6σ, puis Poisson. Ensemble de 5 modèles, chacun sur ses propres simulations, meilleure époque gardée, lr = 3·10⁻⁴, RTX 4090, lots de 512.
- **Données :** simulations ; test sur les 100 vrais.
- **Résultats :** **86–87 %**, dans la barre d'erreur des résultats précédents.
- **Conclusions :** le réseau n'était pas le goulot d'étranglement. Changement d'approche vers le scan de vraisemblance. Fausses alarmes de l'IA surtout sur des fonds à plancher plat ou à chute brutale : train_013, 049, 056, 099, 001.
- **Ancien simulateur abandonné :** bins s'élargissant avec la masse, fond exponentiel + 30 % de coupure, bosses de 2–3 bins. Il ne ressemblait pas aux vrais fichiers.
- **Prochaines étapes :** rapprocher les fonds simulés des histos mal classés.

### 2026-11-03/04 (heure non consignée) — Réseau Conv1d sur les pulls *(rétroactive)*
- **Statut :** abandonné comme méthode principale
- **Objectif :** classer les histogrammes avec une IA entraînée sur des simulations.
- **Méthode et paramètres :** Conv1d 1→16→32→64 (noyau 5) + max global + Linear(64,1) ; entrée = pulls complétés à 200 bins. Variantes testées : 1 M de simulations, ensemble de 10 modèles, 2 canaux d'entrée.
- **Données :** histogrammes simulés (ancien simulateur) ; test sur les 100 vrais.
- **Résultats :** **85–89 %** quelle que soit la variante.
- **Conclusions :** plus de données ou de modèles n'aide pas. J'avais conclu que ~89 % était une limite physique ; conclusion **réfutée** le 2 décembre (voir plus haut).
- **Prochaines étapes :** améliorer le simulateur (fait, voir entrée précédente).

### 2026-11-03/04 (heure non consignée) — Règle simple sur les pulls *(rétroactive)*
- **Statut :** remplacé par le scan de vraisemblance
- **Objectif :** une première méthode automatique, simple et interprétable.
- **Méthode et paramètres :** fond = exp(polynôme de degré 4) ajusté sur log(counts) ; pulls = (counts − fond)/√fond ; bosse si la somme de 3 pulls voisins / √3 > 3.
- **Données :** `training.csv` (100 histos).
- **Résultats :** **88 %**.
- **Conclusions :** une seule forme de fond pour tous les histos crée de fausses bosses quand le fond réel a une autre forme ; la fenêtre fixe de 3 bins rate les largeurs différentes.
- **Prochaines étapes :** familles de fond multiples et scan en largeur (fait).

### 2026-11-03 (heure non consignée) — Ajustement manuel de train_003 dans Regline *(rétroactive)*
- **Statut :** retenu (référence)
- **Objectif :** comprendre une bosse à la main avant d'automatiser.
- **Méthode et paramètres :** Regline, fond a·exp(b·x + c·x² + d·x³) avec x = masse/1000, plus une gaussienne.
- **Données :** train_003.
- **Résultats :** m = **657 ± 1 GeV**, σ = **5 ± 1 GeV**, Δχ² ≈ 38 (≈ 6σ).
- **Conclusions :** la bosse est nette ; cette valeur sert de vérification pour les méthodes automatiques (le scan retrouve 657 GeV).
- **Prochaines étapes :** automatiser sur les 100 histos.
