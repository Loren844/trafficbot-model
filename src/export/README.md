# export

Exporte un modèle entraîné vers les formats du benchmark et le range dans `models/` (voir
[models/README.md](../../models/README.md)).

```bash
# depuis la racine du dépôt, dans le venv
pip install -r src/export/requirements.txt

# un run (nom seul ou <étape>/<run>, cherché dans runs/train/ puis sur le Drive), ou un .pt
python src/export/export.py finetune_gazebo/yolo11n_320_colab_v2 --version v1
python src/export/export.py path/to/best.pt --version v1 --config src/export/configs/onnx_pc.yaml

# voir ce qui sera fait sur cette machine, sans rien exporter
python src/export/export.py yolo11n_320_colab_v2 --version v1 --dry-run

# seulement certains couples (remplace targets: de la config)
python src/export/export.py yolo11n_320_colab_v2 --version v1 --only onnx:fp32 onnx:int8
```

Résultat : `models/<version>_<arch>_<imgsz>/` (par exemple `models/v1_yolo11n_320/`) avec `model.pt`,
`<précision>.<onnx|tflite|hef>`, `metrics.json`, et une entrée dans `models/registry.yaml`.

- Les runs sont cherchés dans `runs/train/<étape>/<run>/weights/best.pt`, puis
  `G:\My Drive\trafficbot\runs\train\...` (Windows) ou `/content/drive/MyDrive/trafficbot/runs/train/...`
  (Colab). Autres dossiers : variable `TRAFFICBOT_RUNS` (séparés par `;` sous Windows, `:` ailleurs).
- Une release ne mélange jamais deux checkpoints : si `model.pt` existe déjà et vient d'un autre `.pt`,
  le script refuse (changer `--version`). On peut compléter une release plus tard depuis une autre machine
  (par exemple ajouter `int8.hef` depuis Ubuntu) : les fichiers déjà présents sont gardés, `--force` les refait.
- Les classes du modèle doivent être exactement celles de `models/labels.txt`.

## Config

`configs/release.yaml` (tous les couples) et `configs/onnx_pc.yaml` (ONNX seulement) :

| Clé | Rôle |
| --- | --- |
| `targets` | couples `format:précision` parmi `onnx`, `tflite` (`fp32`, `fp16`, `int8`) et `hef` (`int8` seulement) |
| `calibration.source` | liste d'images (un chemin par ligne, relatif au dossier du fichier) ou dossier d'images |
| `calibration.max_images` | limite du nombre d'images de calibration |
| `evaluate.data`, `.split` | dataset (`src/train/datasets/*.yaml`) et split où mesurer le mAP de chaque fichier |
| `imgsz` | taille d'entrée, par défaut celle de l'entraînement |
| `opset`, `simplify` | options ONNX |
| `hailo_arch` | `hailo8l` (Pi 5 + Hailo-8L) |

**Une seule calibration** pour toutes les variantes INT8 (ONNX, TFLite, HEF), pour que le benchmark compare
les quantifieurs et pas les jeux de calibration. Par défaut : `data/processed/gazebo_v2_lights/calibration.txt`
(200 images de train, disjointes du test ; Ultralytics recommande au moins 300, Hailo 1 024).

## Formats et outils

Tous les exports sont tracés sur CPU : chaque fichier a une entrée et des sorties FP32 (`1×3×320×320`),
la même pour le code d'inférence quelle que soit la précision.

| Couple | Outil | Où |
| --- | --- | --- |
| `onnx:fp32` | Ultralytics | partout |
| `onnx:fp16` | Ultralytics : poids convertis en FP16, entrée/sorties gardées en FP32 (pas besoin de GPU) | partout |
| `onnx:int8` | Ultralytics : quantification statique ONNX Runtime (QDQ, par canal), Conv/MatMul seulement, tête de décodage en float | partout |
| `tflite:fp32`, `tflite:int8` | Ultralytics, export LiteRT (`litert-torch` + `ai-edge-quantizer`, installés au premier usage) | Linux x86_64 (WSL2) ou macOS |
| `tflite:fp16` | `fp32.tflite` + `ai-edge-quantizer` : poids convertis en FP16 (même chaîne que fp32/int8), calcul et entrée/sorties FP32 | Linux x86_64 (WSL2) ou macOS |
| `hef:int8` | Ultralytics, export Hailo (Hailo Dataflow Compiler v3.x, optimisation niveau 2) | Linux x86_64 (Ubuntu 22.04) |

`hef:fp32` et `hef:fp16` sont refusés : le Hailo-8L n'exécute que des modèles INT8. Un couple impossible sur la
machine courante est sauté avec la raison, les autres sont faits quand même.

Le plus simple sous Windows : **WSL2** (Ubuntu 22.04) pour les TFLite et le `.hef`, voir « Faire une release ». Colab marche aussi pour les TFLite. La version de HailoRT sur le Pi doit correspondre à celle du compilateur.

## Faire une release (PC Windows + WSL2)

1. PC, depuis le run (provenance complète, ONNX, mAP) puis vérification :
   `python src/export/export.py finetune_gazebo/<run> --version v1 --config src/export/configs/onnx_pc.yaml`
   puis `python src/export/compare.py v1_yolo11n_320`
2. WSL2 (Ubuntu 22.04, une fois) : deux venvs Python 3.10 pour éviter les conflits de versions entre
   TensorFlow/LiteRT et le Hailo Dataflow Compiler :
   - `~/venvs/tb-tflite` : `pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu`,
     `pip install ultralytics==8.4.224 -r src/export/requirements.txt -r src/export/requirements-tflite.txt` ;
   - `~/venvs/tb-hailo` : mêmes paquets + la wheel du Dataflow Compiler 3.x (compte Hailo), après
     `sudo apt install python3.10-venv python3-dev python3-tk graphviz libgraphviz-dev build-essential`.
   Le compilateur Hailo tourne sur CPU seulement sous WSL2. Si la compilation est tuée : augmenter `memory=`
   dans `%UserProfile%\.wslconfig`.
3. WSL2, dans `/mnt/c/Cours/5A/IOT/model/trafficbot-model`, depuis le `model.pt` de la release (la provenance
   est conservée) :
   `~/venvs/tb-tflite/bin/python src/export/export.py models/v1_yolo11n_320/model.pt --version v1 --only tflite:fp32 tflite:fp16 tflite:int8`
   puis `~/venvs/tb-tflite/bin/python src/export/compare.py v1_yolo11n_320` (vérifie les `.tflite`) ;
   `~/venvs/tb-hailo/bin/python src/export/export.py models/v1_yolo11n_320/model.pt --version v1 --only hef:int8`.
4. Pi 5 + Hailo-8L : `python src/export/compare.py v1_yolo11n_320 --files int8.hef`.
5. `git lfs install`, commit de `models/`, release GitHub avec `fp32.onnx`, `int8.tflite`, `int8.hef`, `labels.txt`.

## metrics.json

- `source` : run, dataset, sha256 du manifest du dataset, commit de l'entraînement ;
- `files` : sha256 et taille de chaque fichier ;
- `accuracy.files` : mAP50, mAP50-95, précision, rappel de chaque fichier que la machine peut exécuter
  (`.pt`, `.onnx`, `.tflite` si un runtime TFLite est installé ; le `.hef` se mesure sur le Pi) ;
- `latency` : vide, à remplir par le benchmark (par machine et par fichier).

Le mAP est mesuré avec une entrée carrée (letterbox 320×320, `rect=False`) pour **tous** les fichiers, y
compris `model.pt` : c'est l'entrée réelle des modèles exportés. Il est donc plus bas que le mAP affiché par
l'entraînement, qui utilise des batches rectangulaires (320×256 pour des images 4:3).

## Vérifier l'alignement avec le modèle PyTorch

`compare.py` passe `model.pt` et chaque fichier exporté d'une release sur les mêmes images (letterbox carré,
même pré- et post-traitement via l'`AutoBackend` d'Ultralytics) et compare chaque fichier à `model.pt` :

- sorties brutes : écart max et moyen des scores de classe, écart moyen des boîtes (px, sur les ancres où
  `model.pt` détecte quelque chose), similarité cosinus minimale ;
- détections après le même NMS : part des détections de `model.pt` retrouvées (même classe, IoU ≥ 0,5),
  détections en trop, IoU moyen et écart de confiance moyen des paires.

```bash
python src/export/compare.py v1_yolo11n_320                                  # 200 images de test, tous les fichiers
python src/export/compare.py v1_yolo11n_320 --files int8.onnx --n 0          # tout le split
python src/export/compare.py v1_yolo11n_320 --images data/processed/gazebo_v2_lights/calibration.txt
```

Verdict : un fichier passe si son accord atteint 0,99 en FP32/FP16 et 0,90 en INT8 (`--min-agreement` pour
changer). Le rapport va dans `models/<release>/alignment.json` (les résultats des fichiers non vérifiés cette
fois sont gardés, par exemple un `.hef` vérifié sur le Pi) ; code de sortie 1 si un fichier échoue. Les `.hef`
ne tournent que sur le Hailo-8L et les `.tflite` demandent un runtime TFLite (`pip install ai-edge-litert`) :
sinon ils sont sautés.

Exemple (PC, run `yolo11n_320_colab_v2`, 200 images de test, 232 détections de référence) :

| Fichier | Accord | En trop | IoU moyen | Écart score max | Écart boîte (px) |
| --- | --- | --- | --- | --- | --- |
| fp32.onnx | 1,000 | 0 | 1,000 | 0,0001 | 0,000 |
| fp16.onnx | 1,000 | 0 | 0,997 | 0,039 | 0,023 |
| int8.onnx | 0,991 | 2 | 0,922 | 0,899 | 1,227 |

L'INT8 retrouve presque toutes les détections mais avec des boîtes moins précises (IoU 0,92), ce qui explique
sa perte en mAP50-95 plus forte qu'en mAP50.

## Testé

Sur le PC Windows (2026-12-09, Ultralytics 8.4.224, ONNX Runtime 1.32.0) : `onnx:fp32`, `onnx:fp16`,
`onnx:int8` exportés, évalués, chargés par `bench/latency.py` et comparés à `model.pt` par `compare.py`. Sous WSL2 (Ubuntu 22.04, `~/venvs/tb-tflite`) : `tflite:fp32`,
`tflite:fp16`, `tflite:int8` exportés, évalués et comparés (tous PASS). `hef:int8` pas encore lancé.
