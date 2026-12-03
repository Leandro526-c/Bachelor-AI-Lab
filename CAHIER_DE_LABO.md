# Cahier de labo : stage CERN, Bump Hunt

Ce cahier garde la trace de **tout ce qui a été testé** dans ce projet, y compris les essais qui n'ont pas été retenus, avec les raisons, les méthodes et les résultats. Il sert à ce que toute personne ayant accès au dépôt puisse suivre l'historique scientifique complet.

## Règles

- **Une entrée par test**, expérience ou analyse. **La plus récente en haut.**
- Date et heure en **heure de Zurich** (Europe/Zurich).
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

### 2026-12-03 13:50 — Premiers entraînements minuscules (vérification du code)
- **Statut :** exploration (arrêté à la demande de Leandro : les vrais entraînements se feront sur son PC)
- **Objectif :** vérifier que J1, J2, J3, la population évolutive, l'évaluation et le méta-juge tournent de bout en bout. Ce ne sont **pas** des résultats scientifiques.
- **Méthode et paramètres :** CPU 4 cœurs, sans GPU. Réseaux 64 canaux × 8 blocs (0,14 M paramètres), lots de 128, lr 5e-4, EMA 0,999. J1 et J2 : 4 tours × 200 pas. J3 : 3 pas seulement (test du code). Population : 4 réseaux × 3 tours × 15 pas, pour vérifier copies, perturbations et lignées.
- **Données :** stock d'entraînement Bump_Generation de 30 030 histos (3 000 fonds, seed 1), sélection 1 507 (seed 2), test 1 507 (seed 3), 50 % avec bosse, Z voulu entre 1 et 10.
- **Résultats :** AUC (bosse ou pas, score = Z max prédit) sur 800 histos de sélection après 800 pas : **J1 0,80**, **J2 0,77**, contre ≈ 0,92 pour l'oracle (scan avec le vrai fond). La population évolutive fonctionne (le quart le moins bon copie bien le meilleur, lr et weight decay perturbés). Sur 300 histos de test : méta-juge AUC 0,81. Comparaison rapide avec les 100 histos du premier challenge et la boîte noire : le script tourne, mais les scores n'ont aucun sens avec des modèles aussi peu entraînés.
- **Conclusions :** le pipeline est complet. Même minuscule et entraîné 2 minutes, J1 dépasse déjà les scans classiques (≈ 0,67).
- **Prochaines étapes :** stocks de 1 M d'histos et populations de 16 réseaux par famille sur la 4090 (voir `bump_hunt_v2/README.md`).

### 2026-12-03 13:30 — Abandon du calage sur les données du premier challenge
- **Statut :** abandonné
- **Objectif :** rendre les simulations semblables aux 100 histos du premier challenge (plages, 3 familles de fond, test de réalisme par classifieur).
- **Conclusions :** abandonné sur indication du prof : Bump_Generation est la nouvelle publication et corrige les erreurs du premier challenge. Les données de référence sont donc celles de Bump_Generation, avec ses réglages d'origine (sauf 50 % d'histos avec bosse). Les 100 histos ne servent plus qu'à une comparaison rapide (`comparer_vrais.py`).

### 2026-12-03 13:25 — Fonds « classiques » sur les données de Bump_Generation
- **Statut :** retenu (comme juges de référence S_poly et S_gp, et comme entrées de J2 et J3)
- **Objectif :** savoir ce que vaut un scan de vraisemblance quand on doit **estimer** le fond à partir des comptages, comparé à l'oracle qui connaît le vrai fond.
- **Méthode et paramètres :** régression de Poisson log-polynomiale (IRLS vectorisé) de degré 5, 8, 10, 12 et 15. Puis polynôme de Legendre de degré 4, 6 ou 8, plus les termes log(1 + ε − u) (chute en bout de spectre) et log(u + 1/L), avec ε ∈ {0,25 ; 1 ; 4 ; 16 ; 10⁶} bins, en gardant le meilleur ε par histo. Processus gaussien (scikit-learn, RBF, longueur ≥ 0,05 ou 0,1 × la plage, tendance de degré 3, bruit = 1/n). Ensuite scan Z à chaque bin avec ce fond, et score = Z max.
- **Données :** 400 à 1 100 histos du stock d'entraînement (tirés au hasard), 200 pour le GP.
- **Résultats (AUC) :** polynôme seul : 0,62 (degré 5) → 0,57 (degré 15). Plus le degré monte, moins il y a de mauvais pulls (|pull| > 3 sur 13,6 % → 3 % des bins sans bosse), mais le polynôme avale les bosses. Polynôme + bords, degré 6 : **0,66** (2,4 % de bins avec |pull| > 3). GP : **0,67** (1,1 %), environ 25 ms par histo. Oracle : 0,91 à 0,94. Par forme de fond : les pires sont linear, ln_negative et one_over_x (20 à 25 % de mauvais pulls avec un polynôme de degré 8), qui plongent vers 0 en bout de spectre.
- **Conclusions :** avec jusqu'à 10⁶ événements par bin, une erreur relative de 0,1 % sur le fond suffit à créer une fausse bosse. Les fonds classiques plafonnent vers 0,67 alors que l'oracle est à ≈ 0,93 : c'est la marge que les réseaux doivent combler. Polynôme seul abandonné ; polynôme + bords (degré 6) et GP (longueur ≥ 0,05) retenus.
- **Prochaines étapes :** comparer avec les réseaux sur les mêmes lots.

### 2026-12-03 13:20 — Scan de vraisemblance vectorisé contre true_z de Bump_Generation
- **Statut :** retenu
- **Objectif :** réécrire le calcul de `true_z` (workspace.py de Bump_Generation, une boucle Python d'ajustements) en PyTorch, pour tous les bins de tous les histos d'un coup. Il sert à J3 et aux scans classiques.
- **Méthode et paramètres :** même définition (gaussienne de 1 bin centrée sur chaque bin, normalisée à 1, μ̂ par vraisemblance de Poisson avec le fond fixé, q0 = 2[NLL(0) − NLL(μ̂)], Z = signe(μ̂)·√q0), Newton à 30 itérations avec la borne physique fond + μ·signal > 0.
- **Données :** 1 000 histos, avec le vrai fond.
- **Résultats :** écart à `true_z` : moyenne 0,005, 99e centile 0,11. Écart maximal 1,8, uniquement pour des déficits (Z < 0) dans des bins presque vides : l'ajusteur de Bump_Generation laisse fond + μ·signal devenir négatif (coupé à 10⁻¹²), ce qui donne un |Z| plus grand que la borne physique. Sans effet sur les bosses. Vitesse : 30 s pour 1 000 histos sur CPU, beaucoup plus rapide sur GPU.
- **Conclusions :** le scan vectorisé reproduit `true_z` pour les bosses.

### 2026-12-03 13:15 — Génération des stocks avec Bump_Generation (sans le modifier)
- **Statut :** retenu
- **Objectif :** fabriquer des lots d'entraînement, de sélection et de test indépendants.
- **Méthode et paramètres :** `generer_stocks.py` écrit une copie de `config.yaml` (seeds différents aux deux étapes pour chaque lot, `percent_with_signal` = 0,5, le reste d'origine) et lance `sample_functions.py` puis `generate.py` du dépôt cloné. Le dépôt de Theresa n'est pas modifié (`git status` vide après coup).
- **Résultats :** ≈ 50 histos/s par cœur pour l'étape 2 (135 histos/s sur 4 cœurs, 97 histos/s sur 2 cœurs). Fond GP : ≈ 25 ms par histo et par cœur, mais **30 fois plus lent** au début, parce que chaque processus lançait plusieurs threads de calcul. Corrigé en imposant 1 thread par processus.
- **Conclusions :** 1 M d'histos est faisable en moins d'une heure sur 20 cœurs (extrapolation, à vérifier).

