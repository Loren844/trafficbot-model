# train

Entraînement du détecteur (Ultralytics YOLO11n ou YOLOv8n, 6 classes) en deux étapes :

| Étape | Config | Départ | Données |
| --- | --- | --- | --- |
| 1. pré-entraînement | `configs/pretrain_mtsd.yaml` | poids COCO (`yolo11n.pt` / `yolov8n.pt`) | crops MTSD, `data/processed/v3` (4 classes de panneaux) |
| 2. réglage fin | `configs/finetune_gazebo.yaml` | `best.pt` de l'étape 1 (même arch, même taille) | Gazebo auto-annoté, `data/processed/gazebo_v1` (**à venir**) |

Les deux étapes partagent les 6 classes, dans l'ordre de `data-prep/classes.py` :
`stop`, `no_entry`, `no_turn_right`, `no_turn_left`, `red_light`, `green_light`. La tête de détection a
donc déjà 6 sorties à l'étape 1 (les feux n'y ont aucun exemple) et est conservée entière à l'étape 2.
`train.py` refuse de lancer si `labels.txt` du dataset ne correspond pas à la liste du fichier `datasets/*.yaml`.

Taille d'entrée : **320** (modèle principal), **640** en variante de comparaison (`--imgsz 640`).

## Installation

```bash
# depuis la racine du dépôt, dans le venv
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126   # GPU NVIDIA
pip install -r src/train/requirements.txt
```

## Lancer

Depuis la racine du dépôt :

```bash
# Étape 1 : COCO -> crops MTSD
python src/train/train.py --config src/train/configs/pretrain_mtsd.yaml                  # yolo11n, 320
python src/train/train.py --config src/train/configs/pretrain_mtsd.yaml --imgsz 640      # variante 640
python src/train/train.py --config src/train/configs/pretrain_mtsd.yaml --arch yolov8n   # autre archi

# Étape 2 : réglage fin sur Gazebo (reprend runs/train/pretrain_mtsd/<arch>_<imgsz>/weights/best.pt)
python src/train/train.py --config src/train/configs/finetune_gazebo.yaml
python src/train/train.py --config src/train/configs/finetune_gazebo.yaml --imgsz 640

# Test rapide (1 époque sur 5 % des données, dossier suffixé _smoke)
python src/train/train.py --config src/train/configs/pretrain_mtsd.yaml --smoke

# Voir les réglages résolus sans entraîner
python src/train/train.py --config src/train/configs/finetune_gazebo.yaml --dry-run
```

Température du GPU : l'entraînement tourne en continu mais ralenti juste assez pour garder le GPU vers
**75 °C** : après chaque batch, le GPU se repose une fraction du temps de calcul, et cette fraction s'ajuste
toutes les 10 itérations selon la température (lue par `nvidia-smi`, pas de droits administrateur). Une ligne
`[thermal]` donne régulièrement la température et la vitesse. Réglages :

- `--target-temp 70` : viser plus frais (plus lent) ;
- `--gpu-load 0.6` : vitesse fixe à 60 %, sans adaptation ;
- `--max-temp 85` : pause complète de sécurité si le GPU l'atteint quand même ;
- `--no-thermal` : aucune limite.

Reprendre un run interrompu (Ctrl+C, surchauffe...) : relancer la même commande avec `--resume`, il repart
de `weights/last.pt`. Seuls `--batch` et `--device` peuvent changer à la reprise (par exemple un batch plus petit
après un manque de mémoire GPU) ; `--dry-run` affiche ce qui serait repris sans lancer l'entraînement.

Options utiles : `--weights <.pt>` (autre point de départ, par exemple COCO directement pour l'ablation
« sans pré-entraînement »), `--epochs`, `--batch`, `--device cpu`, `--tag <suffixe>` (plusieurs runs de même
arch/taille), `--exist-ok` (écraser un run).

## Sorties

`runs/train/<étape>/<arch>_<imgsz>[_<tag>]/` (ignoré par git) :

- sorties Ultralytics : `weights/best.pt`, `weights/last.pt`, `results.csv`, courbes, `args.yaml` ;
- `dataset.yaml` : le fichier dataset résolu (chemin absolu) réellement utilisé ;
- `provenance.json` : config, ligne de commande, commit git, sha256 du `manifest.json` du dataset et des
  poids de départ, versions (Python, Ultralytics, PyTorch, CUDA, GPU) ;
- `test/` : mAP sur le split test du dataset de l'étape (pas le jeu de test réel final).

Les poids COCO sont téléchargés une fois dans `weights/` (ignoré par git).

## Dataset Gazebo

Les enregistrements Gazebo (`sim_v1/`, `sim_v2/`, `sim_v3_murs/`... : `images/*.png`, `labels/*.txt`, `data.yaml`,
`meta.csv`) se placent dans `data/raw/gazebo/`. Ensuite, depuis `src/data-prep` :

```bash
python convert_sim.py                                                       # -> data/interim/gazebo
python build_dataset.py --sources ../../data/interim/gazebo --name gazebo_v1 --seed 2
```

- `convert_sim.py` remappe les classes **par nom** (`classes.SIM_MAP`) : l'ordre du simulateur n'est pas le
  nôtre (2 = `interdit_gauche`, 3 = `interdit_droite` chez lui), convertit les PNG en JPEG, et groupe les images
  par point de vue du robot (grille de 0,15 m et 15° sur la pose de `meta.csv`, commune à tous les
  enregistrements) : deux images prises presque au même endroit, même dans deux enregistrements, restent dans le
  même split.
- `--seed 2` : la graine qui met des exemples de chaque classe en val et en test (avec 42, `no_entry` manquait
  en val). Chaque classe n'est qu'un seul objet dans un seul monde : les scores sur ce test mesurent
  l'adaptation au simulateur, pas la performance sur photos réelles.
- Pour Gazebo + photos réelles : `--sources ../../data/interim/gazebo ../../data/interim/real`, nouvelle version.

Réglage fin depuis le modèle pré-entraîné sur Colab (copié dans `weights/pretrained/`) :

```bash
python src/train/train.py --config src/train/configs/finetune_gazebo.yaml --weights weights/pretrained/pretrain_mtsd_yolo11n_320_colab.pt --tag from_colab
```

Sur Colab : `src/finetune-notebook.ipynb` (dataset à déposer dans `MyDrive/trafficbot/gazebo_v1.zip`).

## Choix de réglage

- **Pas de retournement horizontal** (`fliplr: 0`) : il transformerait `no_turn_left` en `no_turn_right`.
- Teinte peu perturbée (`hsv_h: 0.015`) car rouge / vert est une classe ; luminosité fortement perturbée
  (`hsv_v: 0.5`) pour l'éclairage variable de la salle.
- Rotation aléatoire jusqu'à ±45° (`degrees: 45`) : panneaux inclinés, roulis de la caméra. Ultralytics
  recalcule la boîte englobante des coins tournés, donc les boîtes s'agrandissent un peu sur les fortes rotations.
- Cisaillement ±2° (`shear`) et légère perspective (`perspective: 0.0005`) : panneau vu un peu de côté.
- Flou sur 15 % des images (section `blur:` de la config, flou de mouvement 3-9 px ou flou gaussien 3-7 px),
  via `albumentations` : robot en mouvement, mise au point. Remplace les effets à 1 % par défaut d'Ultralytics.
- Optimiseur fixé (SGD, `lr0` 0.01 puis 0.002) : `optimizer: auto` d'Ultralytics ignore `lr0` et change
  selon la taille du dataset, ce qui rend les runs moins comparables.
- `batch` 32 à 320 et 8 à 640, prévu pour un GPU de 4 Go (GTX 1650 Ti). Ultralytics désactive l'AMP
  sur les GTX 16xx (risque de NaN), l'entraînement est donc en FP32 : 64 à 320 prend 4,2 Go et 16 à 640
  prend 6 Go, ce qui déborde sur la mémoire partagée et ralentit fortement. À ajuster avec `--batch` sur un
  autre GPU.
- `seed: 0`, `deterministic: true` pour la reproductibilité.
