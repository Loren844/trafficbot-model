# bench

`bench.py` mesure un modèle exporté (`.onnx`, `.tflite` ou `.hef`) sur un dossier d'images, avec le même
prétraitement et le même NMS pour tous les runtimes. Protocole : [docs/BENCHMARK.md](../docs/BENCHMARK.md).

```bash
pip install -r bench/requirements.txt

# phase A : 5 répétitions de 1000 images au débit maximal
python bench/bench.py models/v1_yolo11n_320/fp32.onnx --machine dell --threads 4 --repeat 5 --tag phaseA
python bench/bench.py models/v1_yolo11n_320/int8.tflite --machine pi5 --threads 4 --repeat 5 --tag phaseA
python bench/bench.py models/v1_yolo11n_320/int8.hef --machine pi5-hailo --repeat 5 --tag phaseA

# phase B : 60 s à 5 FPS pendant la lecture du TC66C (les horodatages de début et de fin sont affichés)
python bench/bench.py models/v1_yolo11n_320/int8.tflite --machine pi5 --runs 0 --duration 60 --fps 5 --tag phaseB
```

| Option | Rôle |
| --- | --- |
| `--images` | dossier (récursif) ou fichier liste ; défaut `data/processed/gazebo_v2_lights/images/test` |
| `--n`, `--seed` | sous-ensemble fixe d'images, le même sur toutes les machines |
| `--warmup` | images de chauffe non comptées (50) |
| `--runs`, `--duration` | au moins N images **et** au moins S secondes (en bouclant sur les images) |
| `--repeat` | répétitions indépendantes, une ligne CSV chacune |
| `--fps` | cadence imposée (0 = max) ; les images en retard de plus d'une période sont comptées |
| `--threads` | threads du runtime CPU (ONNX Runtime, LiteRT) |
| `--provider` | ONNX Runtime : `cpu`, `cuda`, `tensorrt`, `coreml`, `openvino` (CPU Intel du Dell, paquet `onnxruntime-openvino` à la place d'`onnxruntime`) |
| `--ov-device` | avec `--provider openvino` : `CPU` (défaut), `GPU` (iGPU Intel), `NPU` |
| `--delegate` | LiteRT : `xnnpack` (défaut) ou `none` |
| `--save-dets` | écrit les détections en jsonl, pour calculer la mAP sur la cible |

## Ce qui est chronométré

| Étage | Contenu |
| --- | --- |
| `decode` | décodage JPEG/PNG depuis la mémoire (tient lieu de capture, hors latence pipeline) |
| `pre` | letterbox carré, BGR → RGB, mise au format du runtime (NCHW float32 / NHWC uint8...) |
| `infer` | appel au runtime jusqu'aux sorties en mémoire hôte |
| `post` | seuil de confiance, NMS par classe, retour aux coordonnées de l'image |

Latence pipeline = `pre + infer + post`. Le `.hef` sort de HailoRT déjà passé par son NMS (exécuté par HailoRT sur
le CPU, donc compté dans `infer`) ; le même NMS numpy est réappliqué pour garder le post-traitement identique,
et la colonne `nms_in_runtime` vaut 1.

## Sorties (`results/`)

- `bench_summary.csv` : une ligne par répétition, avec la machine, le CPU, le runtime et sa version, le
  provider, la précision, la taille d'entrée, la latence pipeline p50 / p95 / p99, la médiane de chaque étage,
  les FPS, la RSS, le temps de chargement, la température et le throttling (Pi), les horodatages de début et de fin.
- `runs/<run_id>.csv` : les temps de chaque image, pour les CDF et les box plots.
- `runs/<run_id>_dets.jsonl` : les détections, avec `--save-dets`.

`latency.py` est l'ancien script (ONNX Runtime seul, entrée aléatoire, inférence seule).
