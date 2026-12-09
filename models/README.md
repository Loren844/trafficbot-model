# models

Modèles publiés (releases). Les runs d'entraînement restent dans `runs/` et sur le Drive (ignorés par git) ;
seules les releases choisies arrivent ici, via `src/export/export.py` (voir [src/export/README.md](../src/export/README.md)).

```
models/
├── registry.yaml          une entrée par release : run source, dataset, mAP test, date, fichiers
├── labels.txt             les 6 classes, dans l'ordre des ids YOLO
└── <version>_<arch>_<imgsz>/        par exemple v1_yolo11n_320/
    ├── model.pt           poids PyTorch d'origine
    ├── fp32.onnx  fp16.onnx  int8.onnx
    ├── fp32.tflite  fp16.tflite  int8.tflite
    ├── int8.hef           Hailo-8L
    ├── metrics.json       sha256 des fichiers, mAP par fichier, latence par machine (benchmark)
    └── alignment.json     écarts de chaque export par rapport à model.pt (src/export/compare.py)
```

**Contrat pour le nœud ROS et la démo webcam** : charger `models/<release>/<précision>.<extension>` et lire les
noms de classes dans `models/labels.txt`. Entrée `1×3×imgsz×imgsz` float32 RGB dans [0, 1] (letterbox), sorties
FP32 au format Ultralytics, quelle que soit la précision.

Les fichiers `*.pt`, `*.onnx`, `*.tflite` et `*.hef` de ce dossier sont stockés avec **Git LFS**
(`.gitattributes`) : `git lfs install` une fois par clone.
