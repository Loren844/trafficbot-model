# Banc d'énergie : JT-TC66C

Notes matériel de l'étape 5 (Setup) du [protocole](BENCHMARK.md) pour la puissance et l'énergie : montage, réglages, méthode de mesure et premières mesures du Pi 5 + Hailo. Ticket #7. Les valeurs à relever sont marquées **À relever**.

## Montage

```
alimentation USB-C 5 V ──► JT-TC66C (point B) ──► Raspberry Pi (carte + caméra + Hailo + ventilateur)
                              │ Bluetooth
                              ▼
                  application TC66C (iPhone, exécutée sur le Mac) ──► export .xlsx
```

| Élément | Valeur |
| --- | --- |
| Wattmètre | Joy-IT JT-TC66C (clone du RD Tech TC66C), placé entre l'alimentation et la carte (point B du cours) |
| Plage annoncée | 0,005 – 30 V, 0 – 5 A ([fiche Joy-IT](https://www.joy-it.net/en/products/JT-TC66C)) |
| Tension relevée | 5,08 V (le `EXT5V_V` du PMIC du Pi 5 donne 5,07 V) |
| Courant maximal mesuré | 1,48 A (7,5 W), sur toute la session, soit 30 % de la plage |
| Échantillonnage | 1 échantillon par seconde dans l'export `.xlsx` (vérifié : `t` = 0, 1, 2, …). L'écran du wattmètre se rafraîchit à 2 Hz selon la fiche |
| Liaison de données | Bluetooth vers l'application TC66C ; le port micro-USB latéral n'est pas utilisé (pas de câble) |
| Cartes | Pi 5 + Hailo-8L (13 TOPS) + caméra OV5647 (adaptateur 22 broches), mesuré le 2 décembre 2026. Pi 4 : mesuré le 9 décembre 2026 (voir plus bas) |
| Refroidissement | Pi 5 : ventilateur actif (~2100 tr/min) pendant toutes les mesures ; Hailo : dissipateur passif. Pi 4 : dissipateurs métalliques passifs, sans ventilateur |
| Réseau pendant les mesures | Wi-Fi allumé (hotspot iPhone), pas de câble Ethernet, session SSH ouverte. Même réglage à garder sur le Pi 4 |
| Alimentation (modèle), position du switch PWR/PD du wattmètre | **À relever** |
| Température ambiante | **À relever** |

Le refroidissement, l'alimentation, les câbles et le réseau ne changent pas pendant une campagne.

### Limites du banc

- Le TC66C mesure **la carte entière** : la puissance du Hailo ou de la caméra n'est donc obtenue qu'en différence entre deux cas.
- Un câble Ethernet branché ajoute quelques dixièmes de watt : à proscrire pendant les mesures.
- Un ventilateur actif masque le throttling : l'exigence « pas de throttling sans ventilateur actif » n'est pas testée sur le Pi 5 (voir les mesures ci-dessous).
- Le Dell XPS et le MacBook M5 ne se mesurent pas avec le TC66C (alimentation secteur) : seuls la latence et la précision y sont comparées.
- Les capteurs internes (`vcgencmd pmic_read_adc` sur Pi 5, RAPL sur x86, `powermetrics` sur Mac) donnent la puissance de composants, pas de la carte : ils ne sont **pas comparables** au TC66C ni entre eux.

## Méthode

### Lecture directe par le port micro-USB (à privilégier)

Le port micro-USB latéral du TC66C est un port série. `bench/energie/mesurer.py` l'interroge plusieurs fois par seconde et enchaîne tous les cas d'un fichier JSON (`bench/energie/cas/pi4.json`, `pi5.json`), en alternance et avec des répétitions.

```bash
python3 bench/energie/mesurer.py --cas bench/energie/cas/pi5.json --repetitions 5
```

- Brancher le câble micro-USB **sur le Pi mesuré** : le wattmètre et les runs partagent alors la même horloge, il n'y a plus de marqueur à repérer ni d'export à faire. Le port est détecté seul (`/dev/ttyACM0` sous Linux, `/dev/cu.usbmodem*` sous macOS), et il faut fermer l'application TC66C (une seule liaison à la fois).
- Le script n'a aucune dépendance (AES et port série en Python standard) et tourne donc sur un Pi sans internet.
- Il enregistre : `tc66c_brut.csv` (tension, courant, puissance, résistance, températures, D+/D−, compteurs mAh/mWh), `echantillons.csv` (puissance étiquetée par run), `runs/<n>_<cas>_rep<r>/` (température, fréquence ARM, throttling, ventilateur, PMIC sur Pi 5, sortie de la commande), `resume_runs.csv` (puissance, énergie, surcoût vs idle, images, FPS, mJ par image, température max, throttling), `resume_cas.csv` (médiane et quartiles sur les répétitions) et `meta.json` (machine, noyau, governor, Wi-Fi, Ethernet, version du wattmètre, intervalle réel entre deux mesures, courant maximal).
- Les images et les FPS sont lus dans la sortie de `rpicam-hello --verbose 2` et de `hailortcli run` ; un cas peut aussi donner son nombre d'inférences (`"images": N`).
- Le protocole du TC66C (commande `getva`, clé AES fixe, trois blocs `pac1`/`pac2`/`pac3`) vient de projets publics ([TheHWcave/TC66](https://github.com/TheHWcave/TC66), [savrcbl/tc66-serial](https://github.com/savrcbl/tc66-serial), [sigrok](https://sigrok.org/wiki/RDTech_TC66C)). Il est testé sans matériel (`bench/energie/test_tc66c.py`, contre un faux wattmètre) et a été vérifié sur un vrai TC66C (v1.18) branché sur un Pi 4 : `python3 bench/energie/tc66c.py --secondes 10` pour le refaire.
- **Interroger plus vite fausse la mesure : rester à 1 lecture par seconde.** Comparaison alternée sur le Pi 4 au repos, 3 tours de 45 s : 2,52 / 2,48 / 2,59 W à 1 Hz, 2,88 / 2,87 / 2,92 W à 10 Hz, soit environ +0,35 W à chaque tour. Ce n'est pas le calcul (décodage allégé : 0,9 ms par lecture sur Pi 4, contre 25 ms au premier essai), mais l'échange USB lui-même. À 1 Hz, l'idle (≈ 2,5 W) reste proche de celui relevé avec l'application sans câble (2,4 W). Le décalage résiduel est constant : il s'annule dans les surcoûts (P − P_idle) et l'énergie par inférence, à condition de garder la même fréquence d'interrogation dans toute la campagne. `mesurer.py` interroge à 1 Hz par défaut.
- Fréquence réelle : le TC66C répond en 60 à 80 ms, soit au moins 8 à 10 lectures par seconde, contre 1 par seconde dans l'export de l'application.

### Lecture par Bluetooth et marqueur (méthode des premières mesures du Pi 5)

Une série de runs est mesurée par **un seul enregistrement continu** du TC66C, exporté à la fin ; on évite d'exporter en cours de série (l'application se fige).

1. Sur le Pi, `bench/energie/run_case.sh <nom> <commande>` journalise 1 Hz la température, la fréquence ARM, le throttling (et le ventilateur) puis exécute le cas. Chaque run commence par un **marqueur** : 5 s de charge sur 4 cœurs (`stress-ng`, ou `burn.py` s'il est absent), suivies de 10 s d'attente. Les heures Unix du marqueur et du cas sont écrites dans `heures.txt`.
2. `bench/energie/analyse_energie.py` repère dans la courbe du TC66C les montées de puissance de plus de 1,5 W, en déduit le décalage entre le temps du wattmètre et l'heure Unix du Pi (il apparie les marqueurs de tous les runs), puis moyenne la puissance sur la fenêtre `CAS_DEBUT`..`CAS_FIN`, **sans le premier ni le dernier échantillon**. Les horloges du Pi et de l'application ne sont donc pas à synchroniser.
3. Contrôle : l'écart entre deux marqueurs mesuré par l'application est resté à 0,2 s de celui du Pi (338 s contre 338,2 s).
4. Énergie par inférence = (P − P_idle) · T / N, avec P_idle moyenné sur les trois mesures au repos.

```bash
python3 bench/energie/analyse_energie.py --runs logs/raw/pi5_hailo \
    --export serie0_pipe6=logs/raw/power_tc66c/serie0_5runs_20261202.xlsx \
    --export serie1_b99=logs/raw/power_tc66c/serie1_6runs_20261202.xlsx \
    --out logs/processed
```

## Premières mesures : Pi 5 + Hailo-8L + caméra (2 décembre 2026)

Le pipeline est `rpicam-hello` avec le post-traitement Hailo YOLOv8s (modèle d'essai, pas le modèle du projet). Idle de 120 s, autres cas de 60 s.

| Cas | Répétitions (W) | Moyenne | Étendue |
| --- | --- | --- | --- |
| Idle (caméra et Hailo branchés) | 3,871 / 3,916 / 3,938 | 3,908 W | 0,067 W |
| Caméra seule | 4,485 / 4,513 / 4,507 | 4,502 W | 0,028 W |
| Pipeline caméra + YOLOv8s sur Hailo | 5,132 / 5,098 / 5,118 | 5,116 W | 0,034 W |
| CPU 4 cœurs (1 mesure) | 7,090 | | |
| Hailo seul, `hailortcli run` YOLOv6n (1 mesure) | 6,331 | | |

- Surcoût du pipeline sur l'idle : **+1,21 W** (+31 %) ; sur la caméra seule : +0,61 W. Le budget de 3,4 W du protocole concerne le Pi 4, il n'est pas encore vérifié.
- Pipeline : 1717 et 1718 images en 60,4 s, soit **28,4 images/s** sans image perdue ; la caméra limite le débit (le Hailo seul atteint 355 images/s). Énergie par image : **42,5 mJ** pour le surcoût de la détection, 180 mJ pour la carte entière.
- Température maximale 61 °C (CPU 4 cœurs), fréquence ARM stable à 2,4 GHz, aucune ligne de throttling.
- Seule la moyenne sur 3 répétitions est donnée pour idle, caméra et pipeline ; le CPU 4 cœurs et le Hailo seul n'ont qu'une mesure et le protocole demande 5 répétitions (médiane et IQR) pour la campagne.

Données : `logs/processed/power_runs_summary.csv` (une ligne par run) et `power_samples.csv` (échantillons à 1 Hz avec leur run et leur phase), calculés depuis `logs/raw/`.

## Mesures : Pi 4 + caméra (9 décembre 2026)

Première campagne par lecture USB directe (`mesurer.py --cas bench/energie/cas/pi4.json`, interrogation à 1 Hz), 3 répétitions par cas, brut dans `logs/raw/pi4_campagne_20261209/`. Conditions : caméra OV5647, Ethernet et Wi-Fi `Unice-HotSpot` actifs (non comparable en absolu au Pi 5, qui n'avait que le Wi-Fi : seuls les écarts le sont), pas de ventilateur, aucun throttling.

| Cas | Puissance médiane | Q1–Q3 | Surcoût vs idle | Temp. max |
|---|---|---|---|---|
| idle (120 s) | 2,578 W | 2,563–2,583 | – | 56 °C |
| caméra seule (60 s) | 2,935 W | 2,912–2,936 | +0,36 W | 53 °C |
| CPU 4 cœurs (`burn.py`, 60 s) | 5,984 W | 5,974–6,007 | +3,41 W | 74 °C |

Courant maximal 1,23 A, 1223 mesures, 0 erreur de lecture, intervalle médian 1,008 s.

Limites : pas de cas YOLO ni Hailo (le Pi 4 n'a ni onnxruntime ni accélérateur), donc pas d'énergie par image ; 3 répétitions au lieu des 5 du protocole ; modèle de la carte absent de `meta.json`.

## À faire

- Mesurer le Pi 4 (idle, caméra, CPU 4 cœurs, détection sur CPU) avec les mêmes scripts.
- Compléter les valeurs **À relever** ci-dessus.
- Refaire les runs avec le modèle du projet et 5 répétitions (tickets #8, #17, #18).
