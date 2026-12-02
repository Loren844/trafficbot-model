# Protocole de benchmark : trafficbot-model

Détection de panneaux et de feux tricolores sur le nœud caméra du TurtleBot3. Protocole en 8 étapes (cours *Edge AI Benchmarking*), écrit avant toute mesure.

| 1 Goal | 2 Workload | 3 Variables | 4 Metrics | 5 Setup | 6 Measure | 7 Analyze | 8 Report |
| --- | --- | --- | --- | --- | --- | --- | --- |
| exigences, axes des abaques | modèle, données | fixées / variées | définitions | matériel, environnement | runs, logs | statistiques | paquet reproductible |

**Question** : quelle configuration permet au robot de détecter panneaux et feux en temps réel ? Trois options : le Pi 4 embarqué, un Pi 5 + Hailo, ou l'image déportée vers un PC.

---

## Étape 1 : Goal

- Produire des abaques qui relient les choix de conception (machine, accélérateur, précision, résolution) aux résultats mesurés (latence, FPS, puissance, énergie, mAP, coût).
- Lecture à l'envers : partir de la spec ci-dessous et lister les configurations qui la respectent.
- Périmètre : toujours le pipeline complet, de la capture à la détection. Les temps par étage servent à expliquer les résultats et trouver le goulot, pas à remplacer la mesure de bout en bout.
- Les exigences viennent du robot, pas du modèle : la batterie fixe un budget global d'autonomie, dont la détection n'est qu'un sous-budget, et la vitesse du robot fixe le temps disponible pour réagir à un panneau. Les valeurs ci-dessous sont des ordres de grandeur ; ce qui compte est la démarche, et chaque hypothèse sera remplacée par une mesure dès qu'elle est disponible.

### Budget global : autonomie du robot

| Grandeur | Valeur | Source |
| --- | --- | --- |
| Batterie du TurtleBot3 Burger | LiPo 11,1 V, 1800 mAh, 19,98 Wh | [fiche ROBOTIS](https://emanual.robotis.com/docs/en/platform/turtlebot3/features/) |
| Autonomie de base retenue | 2 h 30 sans détection, valeur annoncée par ROBOTIS (conditions d'usage non précisées), soit P_base = 19,98 Wh / 2,5 h ≈ 8 W pour tout le robot | [fiche ROBOTIS](https://emanual.robotis.com/docs/en/platform/turtlebot3/features/), à recaler sur une mesure robot en marche |
| Autonomie visée avec détection | 1 h 45 | choix de l'équipe |
| Puissance moyenne maximale du robot | P_max = 19,98 Wh / 1,75 h ≈ 11,4 W | calcul |
| Sous-budget de la détection | P_det_max = P_max − P_base ≈ 3,4 W côté batterie | calcul |

Le sous-budget ne dépend que du rapport des autonomies : P_det_max = P_base × (2,5 / 1,75 − 1) ≈ 0,43 × P_base. Si une mesure du robot en marche sans détection donne une autre P_base, on garde le même rapport. Les 3,4 W sont comptés côté batterie ; côté Pi, en 5 V, il en reste un peu moins à cause du rendement du régulateur de l'OpenCR (non publié, ≈ 90 % supposé, soit ≈ 3 W).

L'exigence énergie porte sur le surcroît de puissance dû à la détection : puissance du Pi 4 en charge moins sa puissance au repos, mesurées au TC66C. Pour chaque configuration, on en déduit l'autonomie du robot : T = 19,98 Wh / (P_base + P_det). À titre de repère, un Pi 4 dont les 4 cœurs tournent à fond consomme environ 3,5 W de plus qu'au repos (ordre de grandeur courant, à mesurer), ce qui dépasserait le budget : il faudra limiter la cadence ou alléger le modèle. Une configuration qui remplace le Pi 4 (Pi 5 + Hailo) compte la différence de puissance totale entre les deux cartes, idle compris.

La sortie 5 V de l'OpenCR est limitée à 4 A, alors que le Pi 5 demande une alimentation 5 V / 5 A : un Pi 5 + Hailo embarqué devrait se contenter de 4 A ou avoir sa propre alimentation.

### Budget de temps : réagir à un stop

Le robot doit être arrêté avant la ligne d'arrêt. La distance dont il dispose, divisée par sa vitesse, donne le temps total de réaction, dont la détection n'est qu'une partie.

| Grandeur | Valeur | Source |
| --- | --- | --- |
| Vitesse de croisière v | 0,2 m/s (maximum du Burger : 0,22 m/s) | à confirmer avec trafficBot ; maximum : [fiche ROBOTIS](https://emanual.robotis.com/docs/en/platform/turtlebot3/features/) |
| Distance de détection fiable d_det | 0,5 m : un panneau de 10 cm y fait entre ≈ 53 px (champ de 62°) et ≈ 63 px (champ de 54°) à l'entrée 320 | calcul ; le champ de nos modules OV5647 n'est pas publié et dépend de l'objectif, à mesurer |
| Distance d'arrêt voulue d_arrêt | 0,15 m avant le panneau | hypothèse, à fixer avec trafficBot (règle du circuit) |
| Distance de freinage d_frein | ≈ 0,02 m | hypothèse, à mesurer |
| Distance disponible | d_det − d_arrêt − d_frein ≈ 0,33 m, soit ≈ 1,65 s à 0,2 m/s | calcul |
| Vote sur 3 images avant de décider | 2 périodes d'image, soit 0,4 s à 5 FPS | choix (filtre les faux positifs) |
| Décision et commande (FSM, `cmd_vel`) | ≈ 0,1 s | hypothèse, à mesurer côté trafficBot |
| Reste pour la latence capture → détection | ≈ 1,15 s | calcul |

On prend un facteur de sécurité d'environ 4 (panneau détecté plus tard que prévu, image ratée, sortie du champ de la caméra en approche), d'où p95 ≤ 250 ms et p99 ≤ 400 ms. L'ancien seuil de 100 ms n'était pas justifié : le resserrer sans raison écarterait des configurations plus lentes mais plus sobres, qui tiennent l'exigence. À titre de repère, 500 ms à 0,2 m/s font déjà 10 cm parcourus sans réaction, près d'un tiers de la distance disponible.

Sources : [fiche technique du TurtleBot3, ROBOTIS](https://emanual.robotis.com/docs/en/platform/turtlebot3/features/) (batterie, autonomie annoncée, vitesse maximale, sorties de l'OpenCR) ; [documentation des caméras Raspberry Pi](https://www.raspberrypi.com/documentation/accessories/camera.html) (champ horizontal de 62,2° de la Camera Module 2 ; la Camera Module 1 à capteur OV5647 n'y figure plus). Les autres valeurs sont des hypothèses, à remplacer par des mesures.

### Exigences

| Type | Exigence | Justification | Dimension du benchmark |
| --- | --- | --- | --- |
| Fonctionnelle | 6 classes : `stop`, `sens_interdit`, `interdit_gauche`, `interdit_droite`, `feu_rouge` (rouge ou orange), `feu_vert` | panneaux et feu du circuit (trafficBot) | modèle, dataset |
| Fonctionnelle | rappel ≥ 95 % par image sur les classes critiques (`stop`, `sens_interdit`, `interdit_gauche`, `interdit_droite`, `feu_rouge`) | un panneau manqué = une infraction ; le panneau est vu sur plusieurs images, donc 5 % d'erreur par image est rattrapé par le vote | rappel par classe |
| Fonctionnelle | mAP@0.5 ≥ 85 % | qualité globale (exemple du cours) ; les classes critiques sont tenues par le rappel | mAP |
| Fonctionnelle | confusion gauche / droite < 5 % ; rouge / vert < 1 % | tourner du mauvais côté est rattrapable par le vote ; passer au rouge est la faute la plus grave | matrice de confusion |
| Fonctionnelle | objets dès 32 × 32 px à l'entrée du modèle | marge sous les 53 à 63 px du panneau à d_det = 0,5 m | résolution |
| Optimisation | perte INT8 vs FP32 ≤ 1 point de mAP | exemple du cours ; la quantification ne doit pas faire passer sous 85 % | précision, mAP sur la cible |
| Temps réel | capture → détection p95 ≤ 250 ms, p99 ≤ 400 ms | budget de temps ci-dessus | latence pipeline (p50/p95/p99) |
| Temps réel | ≥ 5 FPS tenus 10 min, < 5 % d'images perdues | 3 images pour le vote en 0,4 s, ≈ 8 images dans la fenêtre de 1,65 s | FPS soutenus, images perdues |
| Énergie | surcroît de puissance de la détection ≤ 3,4 W côté batterie, autonomie du robot ≥ 1 h 45 (2 h 30 sans détection) | budget global ci-dessus | puissance idle et en charge, énergie par inférence, autonomie déduite |
| Thermique | pas de throttling après 10 min de charge | une baisse de fréquence en cours de démo ferait sortir du budget de temps | température, fréquence CPU, drapeaux de throttling |
| Mémoire | RSS ≤ 500 Mo | le Pi 4 de 4 Go fait aussi tourner ROS2, le suivi de ligne et la FSM | mémoire max |
| Coût | coût par configuration (carte + accélérateur + caméra) | critère de choix demandé par le cours | coût unitaire |
| Intégration, robustesse | intégration dans trafficBot sans retouche ; 0 crash sur 10 min | une démo ne doit pas planter | couverture d'opérateurs, temps de chargement, stabilité sur un run long |

**Abaques visés** : latence p95 vs résolution par machine ; latence p95 x86 vs ARM à précision égale (FP32 / INT8) ; énergie par inférence vs mAP (front de Pareto) ; autonomie du robot vs rappel des classes critiques, un point par configuration ; FPS soutenus vs puissance ; tableau exigences × configurations.

**Question type à laquelle le benchmark répond** : « pour passer de 1 h 45 à 2 h d'autonomie avec la même batterie, que faut-il changer dans la détection (modèle, précision, résolution, carte), et que perd-on en rappel ? »

---

## Étapes 2 et 3 : Workload / Variables

| Fixées (contrôlées) | Variées (indépendantes) | Mesurées (dépendantes) |
| --- | --- | --- |
| Architecture YOLO nano, jeu de test figé, prétraitement (`preprocess.py`), batch 1, nombre de runs, refroidissement, image OS, température ambiante relevée | Machine (Dell XPS, MacBook M5, Pi 4, Pi 5), architecture CPU (x86 Intel / ARM), accélérateur (CPU / Hailo), précision (FP32 / INT8), runtime (ONNX Runtime, TFLite, HailoRT), résolution (320 / 640) | Latence par étage, FPS, puissance, énergie / inférence, mémoire, temps de chargement, mAP, température, couverture d'opérateurs Hailo |

- **Modèle** : YOLO nano, présent sur tous les runtimes et dans le Hailo Model Zoo. Entrée 320 × 320, variante 640. Chaque conversion, quantification et compilation est journalisée.
- **Données** : photos réelles des panneaux imprimés (caméra du robot) et captures Gazebo, annotées au format YOLO. Version figée, split avec graine, checksums SHA-256.
- **Augmentation** : pas de retournement horizontal, car il transformerait `interdit_gauche` en `interdit_droite` (ou alors il faut échanger les deux étiquettes) ; pas de variation de teinte forte, qui mélangerait les couleurs des feux.
- **Calibration INT8** : ≈ 200 images du train, disjointes du test.
- **Test sur cible** : sous-ensemble figé de 200 à 1000 images (taille à fixer), identique sur toutes les machines.
- **Rejeu** : la même séquence enregistrée (rosbag, ≥ 1000 images) est rejouée sur chaque machine pour les comparaisons.
- **Caméra live** : sur chaque Pi, un run avec la Camera Module 2 en direct valide l'exigence capture → détection (le Dell XPS et le MacBook M5 restent en rosbag).
- **Plan** : faire varier un facteur à la fois, puis croiser les facteurs pour construire les abaques.

| Machine | Architecture | Runtime | Précisions | Résolutions |
| --- | --- | --- | --- | --- |
| Dell XPS (Intel) | x86-64 | ONNX Runtime (CPU) | FP32, INT8 | 320, 640 |
| MacBook M5 | ARM64 (Apple Silicon) | ONNX Runtime (CPU) | FP32, INT8 | 320, 640 |
| Pi 4 (4 Go) | ARM64 (Cortex-A72) | ONNX Runtime (CPU), puis TFLite (XNNPACK) | FP32, INT8 | 320, 640 |
| Pi 5 | ARM64 (Cortex-A76) | ONNX Runtime (CPU), puis TFLite (XNNPACK) | FP32, INT8 | 320, 640 |
| Pi 5 + Hailo | ARM64 + NPU Hailo | HailoRT (pas d'alternative ONNX) | INT8 | 320, 640 |

- **Comparaison entre machines** : les quatre CPU (Dell XPS, MacBook M5, Pi 4, Pi 5) tournent avec le même runtime (ONNX Runtime CPU), les mêmes fichiers `.onnx`, la même précision et la même résolution. Seule la machine change. TFLite n'est mesuré que sur les Pi, à machine fixée, comme variable « runtime ». Le Hailo n'a que HailoRT : l'écart avec le Pi 5 CPU mêle accélérateur et runtime, et le rapport le dit. On compare la latence, et le gain INT8 vs FP32 sur chaque architecture (les instructions INT8 diffèrent : VNNI côté Intel, dotprod / i8mm côté ARM).
- Pour que la comparaison soit honnête, on fixe le nombre de threads, on note le modèle exact de CPU et on branche les deux portables sur secteur.

---

## Étape 4 : Metrics

| Métrique | Définition (horodatage de début → horodatage de fin) | Unité |
| --- | --- | --- |
| Latence d'inférence | tenseur d'entrée prêt → tenseur de sortie disponible | ms |
| Latence d'appel modèle | appel au runtime → résultats en mémoire hôte (copies PCIe du Hailo incluses) | ms |
| Latence pipeline | image capturée → détections après NMS ; p50 / p95 / p99 | ms |
| Temps par étage | capture, prétraitement, inférence, post-traitement (NMS) | ms |
| FPS soutenus | images traitées / durée d'observation en régime établi | FPS |
| Images perdues | images capturées non traitées / images capturées | % |
| Puissance | moyenne et pic sur une fenêtre en régime établi | W |
| Énergie / inférence | (∫₀ᵀ (P(t) − P_idle) dt) / N, pour N inférences en T | mJ |
| Qualité | mAP@0.5, rappel par classe, matrice de confusion, mesurés sur la cible ; perte vs FP32 | %, points |
| Mémoire, démarrage | RSS max ; temps du fichier modèle à la 1re inférence | Mo, s |
| Thermique | température SoC / Hailo, fréquence CPU, throttling | °C, MHz |

---

## Étape 5 : Setup

**Placement du wattmètre** : point B.

| Point | Ce qui est mesuré | Notre choix |
| --- | --- | --- |
| B : DC, en ligne (USB-C) | carte + caméra + Hailo + ventilateur | JT-TC66C entre l'alimentation et la carte |
| D : capteurs internes | rails et température, lus par logiciel | recoupement : `vcgencmd pmic_read_adc` (Pi 5), `hailortcli` (Hailo), `vcgencmd measure_temp` / `get_throttled` |

Le Dell XPS et le MacBook M5 ne sont pas mesurables avec le TC66C : on y compare seulement latence et précision, et le rapport le dit.

**Contrôle de l'environnement**

- **Thermique** : refroidissement fixe et noté par carte ; température et throttling journalisés pendant chaque run.
- **Horloges** : governor `performance` sur les Pi ; Dell XPS en mode d'alimentation « performances » et MacBook M5 sans mode économie d'énergie, tous deux sur secteur.
- **Isolation** : même image Raspberry Pi OS, services inutiles et interfaces non utilisées coupés, pas d'interface graphique.
- **Connexions** : même alimentation par carte (Pi 4 : 5 V / 3 A, Pi 5 : 5 V / 5 A), même câble, même port ; câble caméra avec adaptateur 22 broches sur le Pi 5 ; lien PCIe du Hailo relevé (`lspci -vv`).
- **Ambiance** : température de la salle relevée ; pas de mesure juste après la mise sous tension.
- **Ordre** : runs entrelacés entre configurations pour éviter la dérive.

---

## Étape 6 : Measure

**Latence**

- **Chronomètre** : `time.perf_counter_ns()`, appels synchrones, un horodatage par étage.
- **Warm-up** : les 50 premières inférences sont écartées.
- **Runs** : ≥ 1000 images par run, chaque échantillon est gardé (CSV).
- **Scénarios** : *single-stream* (débit maximal) et *cadencé caméra* (5 FPS imposés, seuil de l'exigence, puis 10 FPS).

**Puissance et énergie**

- **Idle d'abord** : 60 s, avec Hailo et caméra branchés.
- **Régime établi** : ≥ 60 s de charge après le warm-up ; run long de 10 min pour les exigences temps réel et thermique.
- **Synchronisation** : horodatages de début et de fin de chaque run, pour les aligner sur la trace du TC66C.
- **Calcul** : énergie par inférence avec la puissance idle soustraite.

**Logs** : un dossier par run contenant la config YAML, les versions, le CSV des latences, la trace de puissance, la trace de température et de fréquence. Une commande par configuration : `bench.py --config <config>.yaml`.

---

## Étape 7 : Analyze

- **Mêmes données** : même jeu de calibration et même jeu de test sur chaque machine.
- **Précision sur la cible** : mAP recalculée sur les sorties du modèle compilé, pas sur celles du modèle PC.
- **Seuil de qualité** : on écarte des abaques toute configuration avec une perte > 1 point de mAP vs FP32 ou un rappel < 95 % sur une classe critique.
- **Exigence non tenue** : si aucune configuration ne tient une exigence, on le dit et on explique pourquoi (seuil trop serré, matériel, modèle), plutôt que de l'écarter en silence. On indique ce qu'il faudrait changer (budget, batterie, carte) pour la tenir.
- **Répétitions** : 5 runs indépendants par configuration.
- **Résumés** : médiane + IQR ; percentiles p50 / p95 / p99 pour la latence.
- **Figures** : CDF de latence, box plots, latence empilée par étage, front de Pareto latence × énergie × mAP, tableau exigences × configurations.

---

## Étape 8 : Report

- **Paquet** : code, configs, logs bruts et scripts lançables en une commande (`train`, `export`, `bench`, `analyze`).
- **Versions** : OS, noyau, Python, ONNX Runtime, TFLite, HailoRT, Dataflow Compiler, fichiers modèle avec checksums (release GitHub).
- **Notes matériel** : refroidissement, alimentation, câbles, position du TC66C, fréquence d'échantillonnage.
- **Erreurs à éviter** : comparer des précisions ou résolutions différentes sans le dire ; ne donner que la moyenne ou le meilleur run ; ignorer la puissance idle, le throttling ou le repli CPU du Hailo.

---

## Synthèse

| Étape | Choix pour « détection de panneaux et de feux sur le TurtleBot3 » |
| --- | --- |
| 1 Goal | Budgets déduits du robot : autonomie ≥ 1 h 45 au lieu de 2 h 30 sans détection (sous-budget ≈ 3,4 W pour la détection), p95 ≤ 250 ms capture → détection (distance d'arrêt à 0,2 m/s), ≥ 5 FPS soutenus, mAP@0.5 ≥ 85 %, rappel ≥ 95 % sur les classes critiques, perte INT8 ≤ 1 point, RSS ≤ 500 Mo, sans throttling. Abaques de latence, puissance, autonomie et mAP par machine |
| 2 Workload | YOLO nano INT8/FP32 en 320 (variante 640), jeu de test figé de panneaux imprimés réels + Gazebo ; séquence enregistrée rejouée pour les comparaisons, caméra live sur les Pi pour valider capture → détection |
| 3 Variables | Fixées : modèle, jeu de test, batch 1. Variées : machine (Dell XPS x86, MacBook M5 ARM, Pi 4, Pi 5, Pi 5 + Hailo), architecture x86 / ARM, précision, runtime, résolution 320 ou 640 |
| 4 Metrics | Latence pipeline p50/p95/p99, temps par étage, FPS soutenus, images perdues, puissance, mJ par inférence, mAP sur cible, RSS, température |
| 5 Setup | TC66C en point B, même alimentation et même refroidissement, governor `performance`, lien PCIe relevé, idle journalisé |
| 6 Measure | Warm-up, ≥ 1000 images par run, 10 min par configuration, single-stream et cadencé 5 puis 10 FPS, horodatages par étage, puissance journalisée en parallèle |
| 7 Analyze | 5 répétitions, médiane + IQR, CDF de latence, perte vs FP32, front de Pareto énergie × mAP |
| 8 Report | Dépôt avec scripts, versions, logs bruts, README et abaques |
