# Cahier de labo : stage CERN, Bump Hunt

Ce cahier garde la trace de **tout ce qui a été testé et décidé** dans ce projet, y compris les essais qui n'ont pas été retenus. Pour chaque chose, il dit **ce que c'est**, **pourquoi** on l'a faite, **qui** en a eu l'idée et **quelles autres options** on a écartées. Il sert à ce que toute personne ayant accès au dépôt puisse suivre le raisonnement, pas seulement le résultat.

## Le projet en bref

Dans un accélérateur de particules, on compte combien de collisions produisent des particules d'une certaine masse, et on obtient un histogramme (un « spectre de masse ») qui descend doucement : c'est le **fond**. Une nouvelle particule apparaîtrait comme une petite **bosse** au-dessus de ce fond. Le but de ce projet est de construire un détecteur, à base d'intelligence artificielle, qui repère ces bosses mieux que la méthode statistique classique, et qui dit à quel point chaque bosse est significative.

Les spectres utilisés sont simulés par **Bump_Generation**, un générateur publié par Theresa Reisch, ce qui permet de connaître la bonne réponse pour chacun et de noter les détecteurs.

## Petit lexique

- **Histo** : un spectre de masse simulé (un histogramme de 30 à 99 colonnes, les « bins »).
- **Fond** : la partie du spectre sans nouvelle particule, qui descend doucement.
- **Significance Z** : à quel point une bosse est improbable si elle n'était qu'une fluctuation du hasard. Z = 5 est le seuil d'une découverte en physique des particules.
- **true_z** : la significance calculée en connaissant le vrai fond. C'est la meilleure réponse possible, celle que les détecteurs essaient d'approcher.
- **Scan de vraisemblance** : la méthode statistique classique pour calculer Z, bin par bin.
- **Juge** : un détecteur. J1, J2 et J3 sont des réseaux de neurones ; S_poly et S_gp sont des méthodes classiques.
- **Méta-juge** : un petit modèle qui combine l'avis de tous les juges.
- **Oracle** : le scan fait avec le vrai fond, qu'on ne connaît jamais dans la réalité. Il sert de plafond.
- **AUC** : une note entre 0,5 (au hasard) et 1 (parfait), qui mesure si un juge distingue bien les histos avec bosse de ceux sans bosse.
- **Stocks** : les lots d'histos simulés. Entraînement : pour apprendre. Sélection : pour choisir les meilleurs réseaux. Test : pour l'examen final, utilisé une seule fois.

## Règles

- **Une entrée par test**, expérience, analyse **ou décision**. **La plus récente en haut.**
- Date et heure en **heure de Zurich** (Europe/Zurich).
- Chaque entrée commence par un **résumé** en français simple, écrit pour quelqu'un qui n'a pas participé au projet et veut suivre rapidement ce qui a été fait. Il explique ensuite **pourquoi** on l'a fait.
- **Chaque choix est justifié** : la raison, et son origine. Les origines possibles :
  - *demande de Leandro* ;
  - *indication du prof* (ou d'une autre personne : on dit qui) ;
  - *proposition de Claude* (l'assistant IA qui aide à coder), acceptée par Leandro ou non ;
  - *imposé par les données ou le matériel* (mesure, limite de mémoire, etc.).
- On note aussi les **alternatives écartées** et pourquoi.
- Le matériel n'est décrit qu'une fois, dans la section « Matériel » ci-dessous. Les entrées n'en parlent que quand il explique un choix (une limite de mémoire, par exemple).
- Un test abandonné ou un résultat négatif est consigné comme les autres : c'est souvent là qu'on apprend le plus.
- Les dépôts tiers (ex. `theresa-reisch/Bump_Generation`) sont **en lecture seule** : on les clone et on les lit, on ne les modifie jamais.

## Modèle d'entrée

```markdown
### AAAA-MM-JJ HH:MM — Titre court
- **Statut :** retenu | abandonné | écarté | en cours | exploration
- **Résumé :** ce qu'est cette entrée, en deux ou trois phrases compréhensibles par quelqu'un qui n'a pas participé au projet.
- **Pourquoi :** ce qui a amené à le faire, et ce qu'on cherche à savoir ou à obtenir.
- **Origine :** demande de Leandro | indication du prof | proposition de Claude | imposé par… (+ contexte).
- **Méthode et paramètres :** ce qui a été fait, avec les réglages ; pour chaque réglage important, pourquoi cette valeur.
- **Alternatives écartées :** ce qu'on aurait pu faire d'autre, et pourquoi on ne l'a pas fait.
- **Données :** fichiers, nombre d'histogrammes, simulations.
- **Résultats :** chiffres (précision, Z, temps de calcul…) avec leur incertitude.
- **Conclusions :** ce qu'on en tire ; si abandonné, pourquoi.
- **Prochaines étapes :** ce que ça ouvre.
```

## Matériel

Les durées de calcul de ce cahier ont été mesurées sur deux machines :

- **le PC de calcul du projet**, pour les vrais entraînements : processeur Intel i7 de 14e génération (20 cœurs), 32 Go de RAM, carte graphique NVIDIA RTX 4090 (24 Go de mémoire), Windows, Python 3.14, PyTorch 2.15 avec CUDA ;
- **un petit serveur sans carte graphique** (4 cœurs), utilisé seulement pour écrire et vérifier le code.

---

## Entrées

### 2026-12-03 18:15 — Vérification de J3 seul (fond appris + scan) sur le vrai stock
- **Statut :** retenu
- **Résumé :** on entraîne un seul réseau J3 pendant environ 30 minutes. Contrairement à J1 et J2, J3 ne prédit pas directement la significance : il devine la forme du fond, puis la significance est calculée avec la formule statistique classique (scan de vraisemblance).
- **Pourquoi :** même raison que pour J1 et J2 : vérifier qu'il apprend avant de lui consacrer une population entière, et mesurer sa durée, qui est différente parce que chaque évaluation fait un scan de vraisemblance.
- **Origine :** étape prévue dans le plan (proposition de Claude).
- **Méthode et paramètres :** `entrainer.py --famille J3 --population 1 --tours 20 --pas 1000 --refluctuer`, réseau 192 × 16 (2,42 M de paramètres), lr 5e-4, wd 1e-4, paquets de 512. `--refluctuer` tire un nouveau bruit de Poisson à chaque paquet : c'est possible pour J3 parce que sa cible (le vrai fond) ne dépend pas du bruit, contrairement à `true_z`.
- **Résultats :**
  - **AUC de sélection 0,847** au dernier tour (32,4 min). Courbe : 0,781 (tour 1) → 0,825 (5) → 0,831 (10) → 0,844 (15) → 0,847 (20).
  - Écart moyen au vrai Z au pic : 2,55 → 1,17.
  - La perte (écart au vrai fond en unités de σ²) passe de 102 au premier tour à ≈ 0,35, puis reste bruitée, ce qui est attendu puisque chaque paquet a un nouveau bruit.
  - Durée : ≈ 93 s par tour de 1 000 pas, contre ≈ 50 s pour J1. La différence vient surtout de l'évaluation, qui fait un scan de vraisemblance en double précision sur 4 000 histos à chaque tour.
- **Conclusions :**
  - J3 arrive au niveau de J1 (0,847 contre 0,850) et progresse encore à la fin (+0,003 sur les 5 derniers tours) : il bénéficiera aussi d'un entraînement plus long.
  - Classement des vérifications : J2 (0,879) > J1 (0,850) ≈ J3 (0,847). Les trois familles apprennent, et elles regardent les données de façons différentes, ce qui est ce dont le méta-juge a besoin.
  - **Problème de durée :** une population J3 avec les réglages prévus (16 réseaux × 40 tours × 1 000 pas) prendrait ≈ 16 h, pas 7 h. Il faudra adapter ses réglages (moins d'évaluations, ou moins d'histos de sélection par évaluation).
- **Prochaines étapes :** population J1 cette nuit ; réglages de la population J3 à revoir avant de la lancer.

### 2026-12-03 16:55 — Vérifications de J1 et J2 seuls sur le vrai stock (2 M d'histos)
- **Statut :** retenu
- **Résumé :** avant de lancer les populations, on entraîne un seul réseau J1 (comptages seuls) et un seul réseau J2 (comptages + avis du processus gaussien) pendant environ 17 minutes chacun, pour vérifier qu'ils apprennent bien et voir lequel va le plus loin.
- **Pourquoi :** une population prend ≈ 7 h. Si un réseau n'apprend pas, ou si l'information du GP gêne J2 au lieu de l'aider (S_gp était faible à l'essai en petit), il vaut mieux le voir en 17 minutes.
- **Origine :** étape prévue dans le plan (proposition de Claude) ; vérification de J2 ajoutée à la demande de Leandro (entrée de 16:25).
- **Méthode et paramètres :** `entrainer.py --population 1 --tours 20 --pas 1000`, un réseau 192 × 16 (2,41 M de paramètres), lr 5e-4, wd 1e-4, paquets de 512, soit 20 000 pas (≈ 10 M d'histos vus, 5 passages sur le stock). Note sur 4 000 histos de la sélection après chaque tour.
- **Données :** entraînement 1 996 760 histos ; sélection 20 000 (4 000 utilisés pour noter).
- **Résultats :**
  - **J1 : AUC de sélection 0,850** au meilleur tour (16,7 min). Courbe : 0,822 (tour 1) → 0,839 (5) → 0,846 (10) → 0,848 (15) → 0,850 (19–20). Perte d'entraînement 3,23 → 1,39, toujours en baisse. Écart moyen au vrai Z au pic : 1,43 → 1,01.
  - **J2 : AUC de sélection 0,879** au meilleur tour (17,1 min). Le journal tour par tour de J2 a été effacé par un second lancement de J2, arrêté juste après (fichier CSV vide à 16:50:56) ; le modèle et le résumé du premier lancement, eux, sont intacts.
  - Vitesse : ≈ 50 s par tour de 1 000 pas, soit ≈ 50 ms par pas, comme à l'essai en petit.
- **Conclusions :**
  - Avec 100 fois plus de données et 20 fois plus de pas qu'à l'essai en petit, J1 passe de 0,827 à 0,850.
  - Sa perte et son AUC progressent encore lentement ensemble à la fin (≈ +0,001 par tour) : le réseau n'est pas trop petit, il lui faut surtout plus de pas, ce que les populations (40 000 pas) lui donneront.
  - **L'avis du GP aide nettement : J2 fait +0,03 d'AUC par rapport à J1**, alors que le GP seul (S_gp) est faible. Le réseau sait donc corriger le GP et s'en servir.
  - La copie du stock sur la carte graphique n'a pas changé la vitesse mesurée : soit elle n'était pas encore récupérée (`git pull`) quand J1 a été lancé, soit la carte graphique était déjà le facteur limitant. À confirmer sur la prochaine mesure.
- **Prochaines étapes :** vérification de J3 (en cours), puis population J1 pour la nuit.

### 2026-12-03 16:50 — L'ancien scan du premier challenge ajouté comme point de comparaison
- **Statut :** en cours (code prêt, à lancer à la fin avec les vrais modèles)
- **Résumé :** la méthode classique qui avait obtenu 92 % sur les 100 histos du premier challenge est appliquée telle quelle aux données de Bump_Generation, et comparée aux nouveaux juges sur exactement les mêmes histos.
- **Pourquoi :** c'était la meilleure méthode du premier challenge. Pour savoir si le nouveau système est vraiment un progrès, il faut le comparer à elle sur les mêmes données, et pas seulement au scan S_poly, qui en est une version simplifiée.
- **Origine :** question de Leandro (« à la fin, on pourra comparer avec cette même méthode, une parmi d'autres ? ») ; script écrit par Claude.
- **Méthode :** `ancien_scan.py` reprend sans modification les fonctions de `scan_vraisemblance.py` (4 familles de fond ajustées par vraisemblance de Poisson, gaussienne de 0,5 à 4 bins, 3 bins de garde à chaque bord, Z = √Δdéviance) et garde sa règle de décision d'origine, Z > 3,5. Il tourne sur 5 000 histos du test tirés au hasard, parce qu'il est lent (≈ 1,6 s par histo et par cœur). `evaluer.py` compare ensuite tous les juges sur ce même sous-ensemble, chacun avec son seuil choisi sur la sélection, et écrit `resultats/comparaison_ancien_scan.md`.
- **Alternatives écartées :** l'ajouter comme juge du méta-juge. Il ne donne qu'un Z par histo et non une courbe Z(m), et il est trop lent pour tourner sur les 20 000 histos de la sélection.
- **Limite à garder en tête :** ses 4 familles de fond avaient été choisies en regardant les 100 vrais histos, et il ne cherche pas de bosse dans les 3 premiers et 3 derniers bins, alors que Bump_Generation peut en mettre partout. La comparaison mesure donc aussi à quel point cette méthode était adaptée à l'ancien challenge.
- **Résultats :** vérifié sur 40 histos du petit serveur (0 échec, 1,6 s par histo) ; chiffres sans valeur à cette taille.

### 2026-12-03 16:45 — Réseaux plus gros (5 à 10 M de paramètres) : écartés
- **Statut :** écarté
- **Résumé :** on s'est demandé si des réseaux 2 à 4 fois plus gros feraient mieux. On garde 2,4 M de paramètres au maximum.
- **Pourquoi :** un réseau plus gros peut apprendre des choses plus fines, donc c'était une piste naturelle pour s'approcher de l'oracle.
- **Origine :** question de Leandro ; arguments de Claude ; décision de Leandro de garder 2,4 M.
- **Raisons de l'écarter :**
  1. La limite vient des données, pas du réseau : l'oracle (vrai fond connu) plafonne à une AUC de 0,935, car certaines bosses sont noyées dans le bruit. Un histo fait au plus 128 nombres, et repérer un motif local sur un fond lisse est une tâche à la portée d'un réseau de 2,4 M.
  2. Le temps d'entraînement grandit à peu près comme la taille : ≈ 14 h par population à 5 M, ≈ 28 h à 10 M, ce qui ne tient pas avant mercredi pour trois familles.
  3. Un réseau plus gros apprend plus lentement et retient plus facilement par cœur : à nombre de pas égal, il peut finir moins bon.
- **Alternative proposée et non retenue :** une vérification de J1 à 4,8 M de paramètres (272 canaux × 16 blocs, ≈ 40 min), pour comparer sa courbe à celle de 2,4 M. Leandro a préféré ne pas la faire.

### 2026-12-03 16:40 — Taille des réseaux de la population : 0,55 à 2,41 M de paramètres
- **Statut :** retenu
- **Résumé :** on fixe la gamme de tailles des réseaux tirés au hasard dans la population : de 0,55 à 2,41 millions de paramètres. Les tout petits réseaux sont retirés, les plus gros sont gardés.
- **Pourquoi :** le code tirait des largeurs 64, 96, 128 ou 192 canaux, soit de 0,14 à 2,41 M de paramètres. Les plus petits (0,14 à 0,3 M) ont peu de chances de rivaliser : ils auraient surtout servi à être éliminés au premier tour de la population, ce qui gaspille une place sur 16.
- **Origine :** question de Leandro sur le nombre de paramètres. Claude a d'abord cru à tort qu'une limite de 2 M avait été décidée et a réduit le maximum à 2,03 M ; Leandro a précisé qu'aucune limite n'avait été fixée et que les réseaux sont à 2,4 M. Le maximum de 2,41 M (192 canaux × 16 blocs) est donc rétabli.
- **Méthode :** largeurs par défaut 128, 160 et 192 canaux, profondeurs 8, 12 et 16 blocs. Nombres de paramètres mesurés : de 0,55 M (128×8) à 2,41 M (192×16). Le réseau seul des vérifications prend la plus grande taille, 192×16, comme lors de l'essai en petit.
- **Prochaines étapes :** la vérification de J1 seul dira si 2,41 M suffit. Si la perte d'entraînement et l'AUC de sélection plafonnent ensemble, le réseau est trop petit et on essaiera plus gros ; si l'AUC plafonne alors que la perte baisse encore, il apprend par cœur et plus gros n'aiderait pas.

### 2026-12-03 16:25 — Vérification de J2 seul ajoutée avant sa population
- **Statut :** retenu
- **Résumé :** avant de lancer les 16 réseaux J2 pendant toute une journée, on entraîne d'abord un seul J2 pendant environ 20 minutes pour vérifier qu'il apprend bien.
- **Pourquoi :** le plan prévoyait cette vérification pour J1 et J3 seulement, en pensant que J2 ressemblait assez à J1 (même réseau, même cible `true_z`) pour être couvert par sa vérification. Mais J2 reçoit en plus les écarts au fond GP, et le juge S_gp a été faible lors de l'essai en petit (AUC 0,585). Si ces entrées gênent le réseau au lieu de l'aider, mieux vaut le voir en 20 minutes qu'après 7 heures.
- **Origine :** question de Leandro (« et J2, on ne la teste pas ? ») ; Claude a reconnu que l'avoir sautée était un raccourci et l'a ajoutée au README.
- **Méthode :** `entrainer.py --famille J2 --population 1 --tours 20 --pas 1000`, mêmes réglages que la vérification J1, pour pouvoir comparer les deux courbes d'apprentissage directement.
- **Ce qu'on regardera :** si l'AUC de J2 sur la sélection monte au moins aussi vite que celle de J1. Si elle reste nettement en dessous, les entrées GP sont à revoir avant la population.

### 2026-12-03 16:00 — Règle : expliquer et justifier chaque entrée
- **Statut :** retenu
- **Résumé :** chaque entrée de ce cahier commence désormais par un résumé simple, puis dit pourquoi on l'a faite, d'où vient l'idée et ce qu'on a écarté.
- **Pourquoi :** les premières entrées donnaient les méthodes et les chiffres, mais pas les raisons. En les relisant, on avait l'impression que tout était juste du premier coup, sans comprendre d'où venait chaque idée.
- **Origine :** demande de Leandro (règle pour tout le projet).
- **Méthode :** ajout des champs « Résumé », « Pourquoi », « Origine » et « Alternatives écartées » au modèle d'entrée ; réécriture des entrées du 3 décembre ; ajout des décisions qui manquaient ; description du matériel regroupée dans une seule section.

### 2026-12-03 15:25 — Génération du vrai stock d'entraînement (2 M d'histos)
- **Statut :** en cours (la compression du fichier final et les stocks de sélection et de test sont en train de tourner)
- **Résumé :** on fabrique avec Bump_Generation les 2 millions de spectres simulés sur lesquels les réseaux vont apprendre.
- **Pourquoi :** l'essai en petit (entrée de 14:30) montrait que le réseau J1 progressait encore quand on l'a arrêté. Pour aller plus loin, il lui faut beaucoup plus d'exemples différents ; sinon il finit par apprendre les histos par cœur au lieu d'apprendre à reconnaître une bosse.
- **Origine :** taille proposée par Claude à partir des vitesses mesurées ; Leandro a demandé si on pouvait aller au-delà de 2 M (voir l'entrée de 14:40).
- **Méthode et paramètres :** `generer_stocks.py --histos 2000000 --fonds 200000 --seed 1 --coeurs 20`.
  - 200 000 formes de fond, chacune répétée 10 fois avec un bruit de Poisson et une bosse différents : le plus de variété de fonds possible dans la mémoire disponible.
  - 20 processus en parallèle, un par cœur.
- **Résultats :**
  - 199 676 fonds gardés sur 200 000. Bump_Generation en a jeté 324, tous exponentiels (« exponential too big: skipping ») : les paramètres tirés donnaient un débordement numérique. Cela fait 1,8 % d'exponentielles en moins, sans effet attendu sur l'entraînement.
  - 1 996 760 histos générés en 38 min 21 s (≈ 870 histos/s), 0 histo raté.
  - Quelques avertissements de scipy (« overflow encountered in scalar multiply ») pendant le calcul de `true_z` : sur des histos extrêmes, la recherche du minimum essaie un point démesuré puis repart. Aucun histo n'a été jeté à cause de ça.
- **Prochaines étapes :** stocks de sélection (20 000) et de test (50 000), puis `ajouter_fonds.py` sur les trois.

### 2026-12-03 15:00 — Génération des histos sur la carte graphique : écartée
- **Statut :** écarté
- **Résumé :** on s'est demandé s'il fallait fabriquer les spectres simulés sur la carte graphique plutôt que sur le processeur, et on a décidé que non.
- **Pourquoi :** pendant la génération, la carte graphique ne fait rien ; on pouvait espérer aller plus vite en l'utilisant aussi.
- **Origine :** question de Leandro ; analyse de Claude.
- **Raisons de l'écarter :**
  1. La génération est le code de Theresa (numpy, processeur), qu'on ne modifie pas. La passer sur la carte graphique voudrait dire remplacer son calcul de `true_z` par le nôtre. Notre version le reproduit bien (entrée de 13:20), mais la cible des réseaux ne viendrait plus du générateur officiel, et on ne pourrait plus dire qu'on utilise les mêmes données que la publication.
  2. Le gain serait petit : la génération et les fonds prennent ≈ 1 h 20 une seule fois, alors que l'entraînement prend plus de 20 h et tourne déjà sur la carte graphique.
  3. Générer pendant un entraînement mettrait deux copies du stock en mémoire, ce qui dépasse les 32 Go de RAM.
- **Conséquence :** cette question a fait regarder de près la boucle d'entraînement, ce qui a mené à l'entrée suivante.

### 2026-12-03 14:58 — Stock d'entraînement copié sur la carte graphique
- **Statut :** en cours (le gain de vitesse reste à mesurer)
- **Résumé :** au lieu de garder les histos d'entraînement dans la RAM et de les envoyer par petits paquets à la carte graphique, on les copie une seule fois dans la mémoire de la carte au début de l'entraînement.
- **Pourquoi :** en relisant `entrainer.py`, on a vu qu'à chaque pas le processeur allait chercher 512 histos dans la RAM, les envoyait à la carte graphique, puis attendait la fin du calcul (`loss.item()`) avant de préparer le paquet suivant. La carte graphique restait donc en pause une partie du temps, et l'entraînement durait plus longtemps que nécessaire.
- **Origine :** remarqué par Claude en répondant à la question de Leandro sur le calcul en parallèle.
- **Méthode :**
  - Seules les colonnes utiles à la famille de réseau sont copiées : J1 `counts, mask, label, true_z` ; J2 en plus `gp_bkg` ; J3 `bkg, poly_bkg` (et `mu, sig` avec `--refluctuer`). Cela fait ≈ 2 à 5 Go, ce qui tient dans les 24 Go de la carte.
  - Les paquets sont tirés directement sur la carte (`torch.randint`).
  - La perte est additionnée sur la carte et lue une seule fois par tour, au lieu d'une fois par pas.
  - Si la carte manque de mémoire, le code revient tout seul à l'ancienne méthode. `--stock_cpu` permet de la forcer.
- **Alternatives écartées :** un `DataLoader` avec plusieurs processus. C'est plus compliqué sous Windows, et ça aurait gardé le stock en RAM, où la place est déjà serrée.
- **Résultats :** vérifié sur quelques pas, sans carte graphique : J1 et J3 donnent les mêmes résultats qu'avant. Vitesse à mesurer pendant la vérification J1 (référence : ≈ 10 s pour 200 pas avant le changement).

### 2026-12-03 14:40 — Taille des stocks : 2 M d'histos d'entraînement, 50 000 de test
- **Statut :** retenu
- **Résumé :** on fixe combien de spectres simulés on fabrique : 2 millions pour que les réseaux apprennent, 20 000 pour choisir les meilleurs réseaux, 50 000 pour l'examen final.
- **Pourquoi :** la génération s'est révélée bien plus rapide que prévu (≈ 830 histos/s, contre une estimation de ≈ 50 par cœur faite sur le petit serveur). On pouvait donc viser plus gros que le million prévu au départ, et il fallait savoir jusqu'où aller.
- **Origine :** demande de Leandro (« combien on peut faire pour avoir les meilleurs résultats ? », puis « seulement 2 M ? ») ; calcul de Claude ; limite imposée par la RAM (32 Go).
- **Raisonnement :**
  - **Mémoire :** le stock est chargé entièrement en RAM, à raison d'environ 8 Go par million d'histos au pic. C'est une estimation à partir de la taille des tableaux, pas une mesure. Avec 32 Go, 2 M est le maximum raisonnable ; 5 M aurait demandé 64 Go.
  - **Exemples vus :** une population, c'est 40 000 pas × 512 histos ≈ 20 M d'exemples par réseau, soit environ 10 passages sur 2 M. Au-delà de 2 M, le gain serait faible.
  - **Test à 50 000 :** l'incertitude sur l'AUC passe d'environ ±0,01 (2 000 histos) à environ ±0,004.
- **Alternatives écartées :** 5 M d'histos (pas assez de RAM) ; 10 M (impossible en RAM, et la plupart des histos ne seraient jamais vus).
- **Budget d'entraînement qui en découle :** une vérification par famille (20 tours × 1 000 pas), puis des populations de 16 réseaux × 40 tours × 1 000 pas, ≈ 7 h chacune (extrapolé de l'essai en petit).

### 2026-12-03 14:30 — Essai complet en petit (étape 0)
- **Statut :** retenu (validation de la chaîne ; chiffres pas encore définitifs)
- **Résumé :** on fait tourner toute la chaîne (génération, fonds classiques, entraînement d'un réseau, évaluation) en version réduite, pour vérifier que tout marche avant de lancer les gros calculs.
- **Pourquoi :** avant de lancer des nuits de calcul, il fallait être sûr que tout fonctionne sur le PC de calcul et mesurer les vraies durées. Les durées estimées jusque-là venaient du petit serveur.
- **Origine :** proposition de Claude (étape 0 du README), lancée par Leandro.
- **Méthode et paramètres :**
  - `generer_stocks.py` avec des seeds 1, 2 et 3 : un seed différent par stock, pour que sélection et test ne partagent aucun fond avec l'entraînement.
  - 50 % des histos avec bosse : Bump_Generation en met 100 % par défaut, ce qui empêcherait d'apprendre à dire « pas de bosse ».
  - Z voulu entre 1 et 10 : réglage d'origine de Bump_Generation.
  - `ajouter_fonds.py` : fond polynomial et GP.
  - `entrainer.py --famille J1 --tours 5 --pas 200` : un seul réseau 192×16, la plus grande taille prévue, pour mesurer la durée dans le pire cas. lr 5e-4 et wd 1e-4 sont des valeurs classiques pour AdamW. Paquets de 512 histos.
  - `evaluer.py` : méta-juge logistique sur J1, S_poly et S_gp, ajusté sur la sélection.
- **Données :** entraînement 20 010 histos, sélection 1 992, test 1 999.
- **Résultats (test) :**

| Juge | AUC | Précision | Bosses trouvées | Fausses alarmes | Écart Z au pic |
| --- | --- | --- | --- | --- | --- |
| J1 (réseau) | 0,817 | 76,5 % | 62,1 % | 9,0 % | −0,69 ± 2,19 |
| S_poly (scan classique) | 0,671 | 64,4 % | 72,4 % | 43,6 % | −2,93 ± 3,65 |
| S_gp (scan GP) | 0,585 | 58,7 % | 34,8 % | 17,0 % | −4,57 ± 4,29 |
| méta-juge | 0,837 | 77,1 % | 65,9 % | 11,6 % | — |
| moyenne des juges | 0,803 | 72,9 % | 59,1 % | 13,2 % | — |
| oracle (vrai fond) | 0,935 | 87,3 % | 84,2 % | 9,6 % | 0 |

  - Vitesses : génération ≈ 830 histos/s ; GP 20 000 histos en 24 s ; entraînement J1 ≈ 10 s par tour de 200 pas (≈ 50 ms par pas) ; J1 met 0,02 ms par histo pour répondre.
  - Courbe d'apprentissage J1 (AUC sélection par tour) : 0,759 → 0,797 → 0,816 → 0,824 → 0,827, perte 6,8 → 2,1 : **pas encore convergé**.
  - Bonne position du pic : J1 95 %, S_poly 59 %, S_gp 75 %, oracle 97 %.
  - Méta-juge : poids dominant sur J1:Zmax (1,88), puis S_poly:Zmax (0,46) et S_gp:Zmax (0,36).
- **Conclusions :** la chaîne marche de bout en bout. Avec seulement 1 000 pas et 20 000 histos, le réseau bat déjà nettement les scans classiques (AUC 0,82 contre 0,67), et le méta-juge gagne encore 0,02 en combinant les juges. Il reste 0,10 d'AUC avant l'oracle : c'est la marge à aller chercher avec plus de données et un entraînement plus long. S_gp est ici plus faible (0,585) que sur le petit essai du serveur (0,67) : à surveiller sur des stocks plus gros. Les 1 999 histos de test donnent une incertitude d'environ ±0,01 sur l'AUC.
- **Prochaines étapes :** stocks plus gros (entrée de 14:40).

### 2026-12-03 14:00 — Élimination précoce des mauvais réseaux : écartée
- **Statut :** écarté
- **Résumé :** on s'est demandé s'il fallait arrêter tôt les réseaux qui démarrent mal, pour ne pas perdre de temps de calcul. On a gardé la méthode actuelle.
- **Pourquoi :** dans une population, un réseau parti avec de mauvais réglages (taux d'apprentissage trop grand, etc.) consomme du temps de calcul pour rien.
- **Origine :** question de Leandro ; Claude a proposé une option `--elimination` (« successive halving » : on coupe la moitié la moins bonne à intervalles réguliers). Leandro a préféré garder le fonctionnement actuel.
- **Raison :** la population évolutive (PBT) règle déjà le problème. À chaque tour, le quart le moins bon est remplacé par une copie légèrement modifiée d'un réseau du quart le meilleur. Un mauvais départ ne survit donc pas plus d'un tour, et le temps n'est pas vraiment perdu.

### 2026-12-03 13:50 — Premiers entraînements minuscules (vérification du code)
- **Statut :** exploration (arrêté à la demande de Leandro : les vrais entraînements se font sur le PC de calcul)
- **Résumé :** des entraînements de quelques minutes, avec des réseaux minuscules, juste pour vérifier que le code fonctionne. Ce ne sont **pas** des résultats scientifiques.
- **Pourquoi :** avant de passer le code à Leandro, il fallait vérifier que J1, J2, J3, la population évolutive, l'évaluation et le méta-juge tournent de bout en bout sans erreur.
- **Origine :** vérification faite par Claude en écrivant le code, sur le petit serveur. Leandro a demandé de ne pas aller plus loin : « ne gaspille pas de ressources à entraîner les IA, c'est moi qui vais faire ça ».
- **Méthode et paramètres :** réseaux 64 canaux × 8 blocs (0,14 M paramètres), la plus petite taille qui garde la même architecture. Paquets de 128, lr 5e-4, EMA 0,999. J1 et J2 : 4 tours × 200 pas. J3 : 3 pas seulement (test du code). Population : 4 réseaux × 3 tours × 15 pas, pour vérifier copies, perturbations et lignées.
- **Données :** stock d'entraînement Bump_Generation de 30 030 histos (3 000 fonds, seed 1), sélection 1 507 (seed 2), test 1 507 (seed 3), 50 % avec bosse, Z voulu entre 1 et 10.
- **Résultats :** AUC (bosse ou pas, score = Z max prédit) sur 800 histos de sélection après 800 pas : **J1 0,80**, **J2 0,77**, contre ≈ 0,92 pour l'oracle (scan avec le vrai fond). La population évolutive fonctionne (le quart le moins bon copie bien le meilleur, lr et weight decay perturbés). Sur 300 histos de test : méta-juge AUC 0,81. Comparaison rapide avec les 100 histos du premier challenge et la boîte noire : le script tourne, mais les scores n'ont aucun sens avec des modèles aussi peu entraînés.
- **Conclusions :** le pipeline est complet. Même minuscule et entraîné 2 minutes, J1 dépasse déjà les scans classiques (≈ 0,67).
- **Prochaines étapes :** vrais stocks et populations sur le PC de calcul (voir `bump_hunt_v2/README.md`).

### 2026-12-03 13:30 — Abandon du calage sur les données du premier challenge
- **Statut :** abandonné
- **Résumé :** au départ, on voulait régler les simulations pour qu'elles ressemblent aux 100 spectres du premier challenge. On y a renoncé : la référence est désormais Bump_Generation tel quel.
- **Pourquoi :** le but de départ était que les réseaux marchent bien sur ces 100 histos (mêmes plages, 3 familles de fond tirées de ces données, test de réalisme par un classifieur). Mais si ces données contiennent des erreurs, s'y caler n'a plus de sens.
- **Origine de l'abandon :** indication du prof, rapportée par Leandro : Bump_Generation est la nouvelle publication et corrige les erreurs du premier challenge. Les 100 histos passent au second plan.
- **Conséquences :** les données de référence sont celles de Bump_Generation, avec ses réglages d'origine, sauf 50 % d'histos avec bosse (voir l'entrée de 14:30 pour la raison). La référence devient `true_z`, le scan calculé avec le vrai fond. Les 100 histos ne servent plus qu'à une comparaison rapide (`comparer_vrais.py`).

### 2026-12-03 13:25 — Fonds « classiques » sur les données de Bump_Generation
- **Statut :** retenu (comme juges de référence S_poly et S_gp, et comme entrées de J2 et J3)
- **Résumé :** on mesure à quel point la méthode classique trouve les bosses quand elle doit deviner elle-même la forme du fond (par un polynôme ou par un processus gaussien), au lieu de la connaître.
- **Pourquoi :** dans la vraie vie, on ne connaît pas le fond : il faut l'estimer à partir des comptages. Avant d'entraîner des réseaux, il fallait savoir ce que vaut la méthode classique, et donc combien il reste à gagner.
- **Origine :** proposition de Claude. Le GP vient d'une piste donnée par le prof à Leandro (« une méthode de Gauss » : les processus gaussiens sont utilisés pour estimer les fonds dans les recherches de résonances au LHC).
- **Méthode et paramètres :**
  - Régression de Poisson log-polynomiale (IRLS vectorisé) de degré 5, 8, 10, 12 et 15 : c'est la méthode la plus simple, à tester en premier.
  - Polynôme de Legendre de degré 4, 6 ou 8, plus les termes log(1 + ε − u) et log(u + 1/L), avec ε ∈ {0,25 ; 1 ; 4 ; 16 ; 10⁶} bins, en gardant le meilleur ε par histo. Ces deux termes ont été ajoutés parce que le polynôme seul ratait les fonds qui plongent vers 0 en bout de spectre. Ils imitent la forme de la fonction « dijet » utilisée par ATLAS et CMS.
  - Processus gaussien (scikit-learn, noyau RBF, tendance de degré 3, bruit = 1/n). La longueur de corrélation est d'au moins 0,05 × la plage : en dessous, le GP est assez souple pour « avaler » une bosse d'un bin.
  - Ensuite, scan Z à chaque bin avec ce fond, et score = Z max.
- **Données :** 400 à 1 100 histos du stock d'entraînement (tirés au hasard, parce que les histos sont rangés par famille de fond), 200 pour le GP.
- **Résultats (AUC) :** polynôme seul : 0,62 (degré 5) → 0,57 (degré 15). Plus le degré monte, moins il y a de mauvais pulls (|pull| > 3 sur 13,6 % → 3 % des bins sans bosse), mais le polynôme avale les bosses. Polynôme + bords, degré 6 : **0,66** (2,4 % de bins avec |pull| > 3). GP : **0,67** (1,1 %), environ 25 ms par histo. Oracle : 0,91 à 0,94. Par forme de fond, les pires sont linear, ln_negative et one_over_x (20 à 25 % de mauvais pulls avec un polynôme de degré 8), qui plongent vers 0 en bout de spectre.
- **Conclusions :** avec jusqu'à 10⁶ événements par bin, une erreur relative de 0,1 % sur le fond suffit à créer une fausse bosse. Les fonds classiques plafonnent vers 0,67 alors que l'oracle est à ≈ 0,93 : c'est la marge que les réseaux doivent combler. Polynôme seul abandonné ; polynôme + bords (degré 6) et GP (longueur ≥ 0,05) retenus.

### 2026-12-03 13:20 — Scan de vraisemblance vectorisé contre true_z de Bump_Generation
- **Statut :** retenu
- **Résumé :** on réécrit le calcul de la significance Z de Bump_Generation (la mesure « à quel point une bosse est improbable ») pour qu'il traite des milliers d'histos d'un coup, et on vérifie qu'il donne les mêmes valeurs.
- **Pourquoi :** le calcul de `true_z` de Bump_Generation (workspace.py) est une boucle Python d'ajustements, beaucoup trop lente pour être appelée des milliers de fois pendant l'entraînement. Or J3 et les scans classiques ont besoin de ce calcul avec leur propre fond.
- **Origine :** proposition de Claude.
- **Méthode et paramètres :** exactement la même définition que Bump_Generation (gaussienne de 1 bin centrée sur chaque bin, normalisée à 1, μ̂ par vraisemblance de Poisson avec le fond fixé, q0 = 2[NLL(0) − NLL(μ̂)], Z = signe(μ̂)·√q0), pour que les Z des juges soient comparables à `true_z`. Résolution par la méthode de Newton (30 itérations), pour tous les bins de tous les histos en même temps, avec la borne physique fond + μ·signal > 0.
- **Données :** 1 000 histos, avec le vrai fond.
- **Résultats :** écart à `true_z` : moyenne 0,005, 99e centile 0,11. Écart maximal 1,8, uniquement pour des déficits (Z < 0) dans des bins presque vides : l'ajusteur de Bump_Generation laisse fond + μ·signal devenir négatif (coupé à 10⁻¹²), ce qui donne un |Z| plus grand que la borne physique. Sans effet sur les bosses. Vitesse : 30 s pour 1 000 histos sans carte graphique, beaucoup plus rapide avec.
- **Conclusions :** le scan vectorisé reproduit `true_z` pour les bosses.

### 2026-12-03 13:15 — Génération des stocks avec Bump_Generation (sans le modifier)
- **Statut :** retenu
- **Résumé :** un script qui utilise le générateur de Theresa, sans le modifier, pour fabriquer trois lots séparés de spectres simulés : un pour apprendre, un pour choisir, un pour l'examen final.
- **Pourquoi :** il faut trois lots indépendants. L'entraînement sert à apprendre. La sélection sert à choisir les meilleurs réseaux et à ajuster le méta-juge. Le test sert à l'examen final, une seule fois, pour que le chiffre annoncé ne soit pas biaisé par nos propres choix.
- **Origine :** proposition de Claude ; contrainte de Leandro : ne rien modifier dans le dépôt de Theresa.
- **Méthode et paramètres :** `generer_stocks.py` écrit une copie de `config.yaml` dans notre dossier (seeds différents aux deux étapes pour chaque lot, `percent_with_signal` = 0,5, le reste d'origine), puis lance `sample_functions.py` et `generate.py` du dépôt cloné. Le dépôt de Theresa n'est jamais modifié (`git status` vide après coup). Les histos sont complétés par des zéros jusqu'à 128 bins, avec un masque, pour pouvoir les grouper en paquets de taille fixe (Bump_Generation fait entre 30 et 99 bins).
- **Alternatives écartées :** réécrire notre propre générateur (risque de s'éloigner de la publication) ; modifier le dépôt de Theresa (interdit).
- **Résultats :** ≈ 50 histos/s par cœur sur le petit serveur. Fond GP : ≈ 25 ms par histo et par cœur, mais **30 fois plus lent** au début, parce que chaque processus lançait plusieurs threads de calcul qui se gênaient. Corrigé en imposant 1 thread par processus.

### 2026-12-03 12:30 — Conception du système : un jury d'IA (heure approximative)
- **Statut :** retenu
- **Résumé :** le plan d'ensemble : plusieurs réseaux de neurones et deux méthodes classiques examinent chaque spectre, et un « méta-juge » combine leurs avis pour décider s'il y a une bosse.
- **Pourquoi :** le but est de faire nettement mieux que le scan de vraisemblance classique pour trouver une bosse et mesurer sa significance, sur les données de Bump_Generation, d'ici le mercredi 9 décembre. Un seul réseau a ses angles morts ; des juges de natures différentes se trompent sur des histos différents, et les combiner corrige une partie de ces erreurs.
- **Origine de chaque élément :**
  - **Plusieurs IA entraînées différemment, on garde les meilleures et on recommence** : piste donnée à Leandro. Elle a été traduite en *Population Based Training* (PBT) : 16 réseaux par famille, avec des tailles, taux d'apprentissage et régularisations différents. À chaque tour, les moins bons copient les meilleurs avec de petites variations.
  - **Plus de réseaux et des réseaux plus gros que lors du premier challenge** : demande de Leandro. Taille maximale retenue ≈ 2,4 M de paramètres (192 canaux × 16 blocs). Au-delà, sur des histos de 128 bins au plus, le risque d'apprendre par cœur augmente plus vite que le gain.
  - **Processus gaussien** : piste du prof (« une méthode de Gauss »). Le GP sert deux fois : comme juge classique (S_gp) et comme entrée du réseau J2.
  - **Garder plusieurs IA comme juges, de méthodes différentes** : idée de Leandro. Des juges qui font des erreurs différentes se corrigent mutuellement, c'est le principe des ensembles.
  - **Un méta-juge qui combine les juges** : proposition de Claude, à la question de Leandro « le méta-juge c'est aussi une IA ? ». C'est une régression logistique d'une vingtaine de poids, volontairement petite : elle est ajustée sur la sélection (20 000 histos), et un gros modèle y apprendrait par cœur. Ses poids se lisent directement (« combien on fait confiance à chaque juge »).
- **Les juges retenus et pourquoi :**
  - **J1** (comptages → Z par bin) : l'approche de BumpNet, l'article d'où vient Bump_Generation. C'est la référence « réseau ».
  - **J2** (comptages + écarts au fond GP → Z) : on donne au réseau l'avis du GP, qu'il peut corriger.
  - **J3** (apprend le fond, puis scan de vraisemblance) : le Z final est calculé avec la vraie formule statistique, donc il est plus facile à interpréter pour un physicien.
  - **S_poly, S_gp** (scans classiques, sans apprentissage) : servent de point de comparaison et de juges supplémentaires.
- **Choix d'architecture :** réseau à convolutions 1D, parce qu'un spectre de masse est une suite de bins sur un seul axe, et qu'une bosse est un motif local que les convolutions détectent bien, où qu'il se trouve. Les convolutions sont « dilatées » (trous de plus en plus grands) pour que chaque bin voie aussi la forme du fond sur tout l'histo. Elles sont complétées par plusieurs tailles de filtre à l'entrée (3, 5, 9, 15 bins).
- **Alternatives écartées (faute de temps avant mercredi) :** un transformer (J4) ; la génération des histos sur carte graphique ; le calage sur les données du premier challenge (voir 13:30).
- **Données d'évaluation :** séparation stricte entraînement / sélection / test (voir 13:15). La référence est `true_z`, le scan avec le **vrai** fond : d'après le lemme de Neyman–Pearson, c'est le meilleur test possible quand on connaît le fond, donc une limite théorique.
