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
| Cartes | Pi 5 + Hailo-8L (13 TOPS) + caméra OV5647 (adaptateur 22 broches), mesuré le 2 décembre 2026. Pi 4 : **À relever** |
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

## À faire

- Mesurer le Pi 4 (idle, caméra, CPU 4 cœurs, détection sur CPU) avec les mêmes scripts.
- Compléter les valeurs **À relever** ci-dessus.
- Refaire les runs avec le modèle du projet et 5 répétitions (tickets #8, #17, #18).
