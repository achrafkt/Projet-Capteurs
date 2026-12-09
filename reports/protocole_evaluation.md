# Protocole d'évaluation

> Ce protocole est **figé avant toute modélisation**. Toute modification ultérieure doit
> être datée et justifiée dans le [journal des modifications](#7-journal-des-modifications).
> Les valeurs par défaut sont centralisées dans `src/config.py`.

## 1. Objectif évalué

Un détecteur produit un **score d'anomalie** par instant, puis une **alerte binaire** après
seuillage et filtre anomalie/bruit. On évalue sa capacité à **lever une alerte avant chaque
panne** tout en **limitant les fausses alertes** en fonctionnement normal.

## 2. Paramètres

| Paramètre | Défaut | Sensibilité testée | Rôle |
|---|---|---|---|
| `PRE_FAILURE_WINDOW` (W) | **48 h** | 12 h, 24 h, 72 h | Fenêtre pré-panne `[t_f − W, t_f[` = zone positive |
| `LOFO_PURGE` | 24 h | — | Zone tampon retirée de l'entraînement autour du cycle de test |
| `ALERT_MERGE_GAP` | 30 min | — | Deux alertes séparées de moins de 30 min forment un seul épisode |
| `MAX_FALSE_ALARMS_PER_DAY` | 1,0 | — | Contrainte opérationnelle pour le choix du seuil |

`t_f` désigne le premier point `BROKEN` d'une panne. Une panne est une séquence contiguë de `BROKEN`.

## 3. Zones temporelles (Pump)

Chaque instant reçoit une zone unique, calculée par `src/events.py::time_zones` :

| Zone | Définition | Entraînement | Évaluation |
|---|---|---|---|
| `pre_failure` | `[t_f − W, t_f[`, tronquée à la fin de la remise en service précédente | **exclue** (contamination probable par la dégradation) | positif |
| `normal` | `NORMAL` hors fenêtre pré-panne | **seule zone utilisée** | négatif |
| `excluded` | `BROKEN` et **`RECOVERING`** | **exclue** | ignorée (machine arrêtée ou en redémarrage) |
| `censored` | les W dernières heures des données, sans panne observée ensuite | exclue | ignorée (étiquette inconnue) |

Règles :
- Les modèles non supervisés sont entraînés **uniquement sur la zone `normal`** des cycles d'entraînement.
- Toute étape apprise sur les données (imputation, normalisation, PCA, régimes, seuils)
  est ajustée **dans le pli d'entraînement uniquement**, puis appliquée au pli de test.
- Les alertes émises en zone `excluded` ou `censored` ne comptent ni comme vrais ni comme faux positifs.

## 4. Validation croisée : leave-one-failure-out (LOFO)

**Cycle k** = `]fin de la remise en service de la panne k−1, fin de la remise en service de la panne k]`
(le premier cycle commence au début des données). Le segment après la dernière remise en service
est un cycle sans panne, toujours placé à l'entraînement, hors zone `censored`.

Pour chaque panne k (7 plis) :
- **Test** : le cycle k entier. Sa fenêtre pré-panne fournit les positifs, sa zone `normal` les négatifs.
- **Entraînement** : la zone `normal` de tous les autres cycles, **moins une purge de 24 h** de part
  et d'autre des bornes du cycle k. La purge limite la fuite d'information due à l'autocorrélation.
- **Seuil** : choisi sur les scores d'entraînement. Par défaut, c'est le quantile q tel que le taux
  d'épisodes d'alerte sur l'entraînement reste ≤ 1 par jour. Il n'est **jamais** ajusté sur le cycle de test.
- **Hyperparamètres** (persistance k, fenêtres, nombre de composantes PCA…) : fixés a priori, ou
  réglés par un LOFO interne sur les 6 cycles d'entraînement.

Limite assumée : le LOFO entraîne sur des cycles postérieurs au cycle de test. On ajoute donc un
**contrôle chronologique** (entraînement sur les cycles < k, test sur le cycle k, pour k = 2…7), présenté à côté.

## 5. Métriques (par événement)

Les alertes binaires sont regroupées en **épisodes** : séquences contiguës d'alertes, fusionnées
si elles sont séparées de moins de `ALERT_MERGE_GAP`.

Classement d'un épisode :
- **TP** s'il recoupe la fenêtre pré-panne d'une panne **et** commence au plus 2W avant `t_f`. Un épisode déjà en cours plus tôt est un FP.
- **FP** sinon, s'il recoupe la zone `normal`. Un épisode FP compte **une fausse alerte par jour entamé** de durée (un épisode de 20 min compte 1, un épisode continu de 4 semaines compte 28).
- **Ignoré** s'il est entièrement en zone `excluded` ou `censored`.
- Les FP situés dans `[t_f − 2W, t_f − W[` sont aussi comptés à part comme **alertes précoces**.
  Ce sont des signaux précurseurs possibles, à analyser en phase 5. Ils restent des FP pour les métriques.

| Métrique | Définition |
|---|---|
| **Rappel** | pannes détectées (au moins un épisode TP) / pannes testées |
| **Précision** | pannes détectées / (pannes détectées + FP) : plusieurs épisodes dans la même fenêtre comptent une fois |
| **F1 événementiel** | moyenne harmonique de la précision et du rappel ci-dessus |
| **Délai d'anticipation** | `t_f − début du premier épisode TP`, borné à W. Médiane, min et max sur les pannes détectées |
| **Fausses alertes par jour** | FP (pondérés par la durée, ci-dessus) / durée de la zone `normal` évaluée (en jours). Le seuil d'entraînement utilise le même comptage |
| **Part du temps normal en alerte** | durée en alerte dans la zone `normal` / durée de la zone `normal`, publiée à côté |
| **PR-AUC** | `average_precision_score` **par point**, sur le score continu, en zones `normal` et `pre_failure` uniquement. Indépendante du seuil. Toujours la comparer à la **prévalence** des positifs (score d'un modèle aléatoire) |

Agrégation sur les 7 plis : les épisodes TP et FP et les durées sont **additionnés sur tous les plis**
avant de calculer précision, rappel et taux de fausses alertes. Les métriques par pli sont aussi
publiées : avec 7 pannes, la dispersion compte autant que la moyenne.

**Critère principal de comparaison** : F1 événementiel sous la contrainte fausses alertes par jour ≤ 1.
Ensuite, à F1 égal : délai d'anticipation, puis PR-AUC.

**Ablation obligatoire (anomalie ou bruit)** : chaque détecteur est évalué **avec et sans** la couche
de filtrage (persistance, cohérence entre capteurs, seuil par régime, masquage des transitions).
Un filtre utile réduit fortement les fausses alertes par jour pour une perte de rappel nulle ou faible.

## 6. Jeu de contrôle : NASA C-MAPSS FD002

| Élément | Choix |
|---|---|
| Unité de temps | le cycle |
| Événement | la fin de vie de chaque moteur du jeu `train` (run-to-failure) |
| Fenêtre pré-panne | les **30 derniers cycles** (`CMAPSS_PRE_FAILURE_CYCLES`), sensibilité testée à 15 et 50 |
| Données saines d'entraînement | cycles où RUL > 125 (`CMAPSS_HEALTHY_RUL`, convention usuelle de RUL plafonnée) |
| Régimes | 6 conditions opératoires connues (`op_1..3`) : normalisation **par condition**, ajustée sur l'entraînement |
| Validation | `GroupKFold(5)` par moteur : un moteur n'est jamais à la fois en entraînement et en test |
| Test final | `test_FD002` + `RUL_FD002`, utilisé **une seule fois**, à la fin |
| Métriques | les mêmes qu'en section 5, avec les fausses alertes rapportées **pour 100 cycles** au lieu de par jour |

## 7. Journal des modifications

| Date | Modification | Justification |
|---|---|---|
| 2026-10-23 | Version initiale | — |
| 2026-11-17 | `sensor_50` exclu des variables, décision prise sur tout le jeu | Exclusion structurelle, pas une statistique apprise : le capteur cesse d'émettre le 2018-07-09 (100 % de NaN en août) et manquerait entièrement dans les cycles de test 6 et 7 |
| 2026-11-17 | Régimes appris dans chaque pli (`RegimeModel().fit(X[train])`). Le « seuil par régime » de la couche de filtrage n'est plus le défaut : il passe en ablation (avec et sans, k = 2 et k = 3) | Phase 3 : le régime 1 (bloc `sensor_14`–`33` bas) couvre 73 à 100 % des fenêtres pré-panne des pannes 1, 2 et 5. Normaliser par régime effacerait ce signal |
| 2026-11-17 | Interdiction de choisir des capteurs ou des variables à partir des cartes de chaleur de la phase 1 pour les évaluer ensuite sur les mêmes pannes | Ces cartes voient les 7 pannes : s'en servir pour choisir, puis évaluer en LOFO sur les mêmes pannes, serait une fuite de sélection. Tout choix de variables se fait dans le pli |
| 2026-12-05 | Phase 4 : détecteurs et filtre travaillent sur les médianes de 10 min (`DETECT_RESAMPLE`), comme les régimes et les zones du protocole | Coût de calcul (LOF, Isolation Forest, PCA sur environ 22 000 pas au lieu de 220 000) et même grille temporelle que la phase 3 |
| 2026-12-05 | Hyperparamètres de la phase 4 fixés a priori dans `src/config.py` : persistance 30 min, cohérence d'au moins 3 capteurs avec z supérieur à 3,5 en valeur absolue, CUSUM (dérive 0,5, plafond 50, supprimé le jour même : voir la ligne CUSUM ci-dessous), PCA à 90 % de variance, LOF à 35 voisins, 200 arbres. Aucun n'est réglé sur un cycle de test | Section 4 : hyperparamètres fixés a priori ou réglés par un LOFO interne. Valeurs à valider ensemble avant la première exécution |
| 2026-12-05 | Échelle des z-scores des détecteurs : MAD, plancher à 1 % de la valeur absolue de la médiane, bornée à 20 | Conséquence 5 de la phase 3 : sans plancher, le z-score sature sur des capteurs très stables pour des écarts de 2 à 3 % |
| 2026-12-05 | Seuil : plus petit quantile (grille de 0,50 à 0,99995) dont le taux d'épisodes d'alerte sur les scores d'entraînement reste d'au plus 1 par jour, avec le filtre appliqué dans la boucle. Les scores d'entraînement sont calculés en échantillon | Application de la section 4. Limite assumée : un modèle flexible note moins sévèrement les points qu'il a vus, donc les fausses alertes par jour du test peuvent dépasser 1 ; elles sont rapportées telles quelles |
| 2026-12-05 | Filtre rendu causal : la persistance retient l'alerte au pas où la série atteint la durée exigée (retard de persistance moins un pas). Les alertes hors zones `normal` et `pre_failure` sont supprimées avant la persistance. Ablation en six configurations : brut, persistance, persistance + cohérence, complet, complet + seuil par régime avec k = 2, avec k = 3 | Section 5 (ablation obligatoire) et décision de la phase 3 sur le seuil par régime |
| 2026-12-05 | CUSUM calculé sur l'écart du z-score à la médiane glissante des 24 dernières heures (`CUSUM_BASELINE`, causale), et non sur le z-score brut. Les pas d'arrêt machine remettent la somme à zéro et sont exclus de la référence | Constaté à la première exécution : sur le z-score brut, un régime inhabituel qui dure (régime 1, jusqu'à 9 jours) bloque la somme à son plafond. Le quantile d'entraînement vaut alors le plafond, le seuil est inatteignable et le détecteur ne produit aucune alerte dans aucun pli. La correction répond à un défaut de fonctionnement (aucune alerte), pas à une performance jugée insuffisante : aucun réglage n'a été fait pour améliorer un score |
| 2026-12-06 | Comptage des épisodes (section 5) : un TP doit commencer au plus 2W avant `t_f` ; un FP compte une fausse alerte par jour entamé de durée, à l'entraînement (choix du seuil) comme au test ; précision calculée par panne ; part du temps normal en alerte publiée | Faille du protocole révélée par la phase 4 : CUSUM restait en alerte jusqu'à 4 semaines d'affilée (pli 3), ce qui comptait comme 1 TP et 0 FP. Son seuil retombait au quantile 0,50 dans les 7 plis, et la précision gonflait quand le filtre découpait une alerte en morceaux. La règle corrige la mesure, pas un détecteur, et s'applique à tous |
| 2026-12-06 | CUSUM : oubli exponentiel des sommes, demi-vie 6 h (`CUSUM_HALF_LIFE`), fixée a priori | Sans oubli, la somme ne redescend que de la dérive (0,5 par pas) : plus de 50 jours pour revenir à zéro après un pic à 3 700. Avec 6 h, elle revient sous 1 % de son pic en environ 40 h, sous la fenêtre de 48 h. Correction d'un défaut de fonctionnement, pas d'un score |
| 2026-12-06 | Phase 5, fixée avant toute exécution : précurseur « entrée en régime non nominal ». Dans chaque pli, `RegimeModel(n_regimes=k).fit(X[train])` puis `confirm_regimes` (1 h), comme en phase 4. Le régime nominal est le régime 0 (le plus fréquent sur l'entraînement du pli) ; les régimes cibles sont tous les autres : le régime 1 (bloc `sensor_14`–`33` bas) pour k = 2, les régimes 1 et 2 pour k = 3. Une **entrée** est un pas où l'étiquette confirmée passe d'un autre régime valide à un régime cible (`HORS_REGIME` et `MANQUANT` ne rompent pas la séquence ; avec k = 3, un passage 1 → 2 ou 2 → 1 est une entrée). Deux définitions de l'alerte, déclarées avant exécution, publiées toutes les deux, et aucune ne sera retirée selon ses résultats : **A (principale)**, l'alerte dure tant que l'étiquette confirmée reste dans un régime cible, de l'entrée jusqu'à la sortie vers le régime nominal, sans aucun paramètre ; **B (secondaire)**, chaque entrée lève une alerte pendant `[t_entrée, t_entrée + 24 h[`. Évaluation avec `src/evaluation.py` sans modification : masque binaire, configuration « brut », mêmes règles de comptage (journal du 2026-12-06), LOFO et contrôle chronologique. Aucun seuil ni paramètre n'est choisi : 24 h, k et la confirmation de 1 h sont fixés ici. Le profil des régimes cibles sur le bloc 14–33 est publié pour vérification, sans servir à les choisir | Conséquence 4 de la phase 3. Limite assumée : l'idée de ce précurseur vient de l'observation des 7 pannes en phase 3 (modèle global). Le LOFO empêche d'ajuster le précurseur sur la panne testée, mais pas ce biais de sélection : les résultats sont à lire comme une borne optimiste. La définition A a été ajoutée après avoir lu les délais du modèle global de la phase 3 (73 h, 103 h et 55 h entre le début de l'épisode en régime 1 et la panne). Elle ne dépend d'aucun paramètre réglé sur ces délais, mais ce biais s'ajoute au précédent |
| 2026-12-06 | Phase 5, second précurseur, fixé avant toute exécution : « capteurs choisis dans le pli ». Dans chaque pli : (1) z-score robuste `RobustZ` de la phase 4, ajusté sur la zone `normal` d'entraînement uniquement ; (2) pour chaque capteur, PR-AUC (`average_precision_score`) de \|z\| sur les pas des cycles d'entraînement en zone `pre_failure` (positifs) contre `normal` (négatifs), avec la même purge de 24 h autour du cycle de test, pas manquants ignorés ; (3) les **3 capteurs** de PR-AUC la plus élevée sont retenus (ex æquo départagés par nom) ; (4) score = **max de \|z\|** de ces 3 capteurs à chaque pas ; (5) seuil choisi comme en phase 4 (`choose_threshold` : plus petit quantile des scores d'entraînement dont la charge d'alerte reste d'au plus 1 par jour, comptage du 2026-12-06). Deux configurations du filtre, publiées toutes les deux : « complet » (principale) et « brut ». Évaluation avec `src/evaluation.py`, LOFO et contrôle chronologique (cycles < k pour le classement comme pour le seuil). Les capteurs retenus et leur PR-AUC d'entraînement sont publiés pour chaque pli. Le nombre de capteurs (3), l'agrégation (max) et le critère (PR-AUC) sont fixés ici et ne seront pas modifiés selon les résultats | Réponse à la règle du 2026-11-17 : le choix de capteurs se fait dans le pli, jamais à partir des cartes de chaleur de la phase 1 qui voient les 7 pannes. Écart assumé à la section 3 : les fenêtres pré-panne des cycles d'entraînement servent ici au **classement** des capteurs (étape supervisée), alors que les détecteurs de la phase 4 n'utilisent que la zone `normal` ; la fenêtre pré-panne du cycle de test n'est jamais vue. Limites : chaque pli ne classe qu'à partir de 6 pannes (LOFO), et de 1 à 5 en contrôle chronologique (une seule pour le pli 2) ; le classement peut varier d'un pli à l'autre, d'où la publication des capteurs retenus |
| 2026-12-06 | Précurseur « capteurs choisis dans le pli » : le score est manquant (NaN) à un pas où moins de 2 des 3 capteurs retenus sont présents | Précision d'une règle que l'entrée précédente ne fixait pas. Elle est héritée telle quelle du détecteur MAD de la phase 4 (pas valide si au moins la moitié des capteurs sont présents), réutilisé pour calculer le score. Elle n'a pas été choisie selon les résultats |
| 2026-12-06 | Phase 6, contrôle C-MAPSS FD002 (section 6), fixé avant toute exécution. **Données** : `train_FD002`, les 21 capteurs `s_1`–`s_21`, sans `op_1`–`op_3` (ni `unit`, `cycle`, `rul`). **Vérité terrain** : la condition opératoire de chaque cycle, obtenue en arrondissant `op_1` à l'unité, `op_2` au centième et `op_3` à l'unité (6 combinaisons) ; elle n'est jamais donnée au modèle. **Modèle** : `RegimeModel()` tel quel, avec les réglages de la phase 3 (k choisi par silhouette entre 2 et 6, PCA à 90 % de variance, z-score robuste borné à 10, enveloppe à 99,5 %). `confirm_regimes` et `transition_mask` ne sont pas appliqués : la condition change d'un cycle à l'autre, et un cycle n'est pas un pas de temps régulier. **Validation** : `GroupKFold(5)` par moteur ; modèle ajusté sur les cycles sains (RUL > 125, `CMAPSS_HEALTHY_RUL`) des moteurs d'entraînement, prédiction sur tous les cycles des moteurs de test. **Mesures** : k choisi dans chaque pli ; ARI entre régimes prédits et conditions réelles, sur les cycles de test hors `HORS_REGIME` ; part de cycles `HORS_REGIME` ; matrice de confusion régimes × conditions, sommée sur les plis. **Analyses secondaires**, déclarées ici et publiées avec l'analyse principale : (a) la même chose avec k imposé à 6 (`RegimeModel(n_regimes=6)`), pour séparer le choix de k de la qualité de la partition ; (b) la même chose avec k choisi par silhouette entre 2 et 10 (`k_range=(2, 10)`). Le critère de réussite reste celui de la plage 2–6 ; si la plage 2–10 choisit k > 6, c'est publié comme un signe de surdécoupage. Un modèle ajusté sur tous les moteurs sert uniquement à décrire les régimes (silhouette, profils). **Critère, fixé ici** : le contrôle est réussi si la silhouette choisit k = 6 dans les 5 plis et si l'ARI médian sur les plis atteint au moins 0,9. Sinon, le résultat est publié comme un échec, total ou partiel, du contrôle | Vérifier sur une structure connue que la segmentation de la phase 3 retrouve de vrais régimes de fonctionnement, ce que le jeu Pump ne permet pas (pas de variable de consigne). Les réglages de la phase 3 ne sont pas modifiés : c'est eux qu'on contrôle. Limite : 6 est la borne haute de la plage de k, donc la silhouette ne peut pas surestimer le nombre de conditions ; un k = 6 signifie « au moins 6 » (d'où l'analyse b). Autre limite : les 6 conditions de FD002 séparent très fortement les capteurs. Réussir ce contrôle montre que la méthode retrouve des régimes francs, pas des régimes subtils comme le léger décalage du bloc 14–33 en avril sur Pump |
| 2026-12-06 | Contrôle C-MAPSS, avant exécution : la matrice de confusion régimes × conditions est publiée **pli par pli**, et non sommée sur les plis | Les régimes sont numérotés par taille dans chaque pli, et cinq des six conditions ont presque le même nombre de cycles (8 002 à 8 122). Un même numéro de régime peut donc désigner une condition différente d'un pli à l'autre : sommer les matrices mélangerait des régimes différents. L'ARI, insensible à la numérotation, n'est pas concerné. Constaté en écrivant le code, sans aucun résultat |
| 2026-12-09 | Phase 4, avant toute nouvelle exécution : le score du MAD (`MADDetector`) est calculé sur \|z\| **non plafonné** ; le plancher d'échelle (`SCALE_FLOOR_FRAC`) reste appliqué. Les autres détecteurs (CUSUM, PCA, Isolation Forest, LOF) gardent la borne `DETECT_CLIP` = 20, de même que le z-score du filtre de cohérence. La correction s'applique aussi au précurseur « capteurs choisis dans le pli » de la phase 5, dont le score est le même max de \|z\| plafonné sur les 3 capteurs retenus (même défaut possible) ; son classement des capteurs (`rank_sensors`) n'utilise pas ce score et n'est pas modifié. Extension au précurseur ajoutée après la réexécution de `04_detection` et avant celle de `05b_precurseurs_capteurs`. Aucun autre réglage n'est modifié | Défaut de fonctionnement, et non performance jugée insuffisante : le score du MAD, plus grand \|z\| parmi les capteurs, sature au plafond de 20 ; le seuil retenu vaut alors ce plafond et, une alerte exigeant un score strictement supérieur au seuil, aucune alerte n'est possible dans les 7 plis (0 TP, 0 FP, constats du notebook `04_detection`). La correction est décidée avant de connaître ses résultats |
