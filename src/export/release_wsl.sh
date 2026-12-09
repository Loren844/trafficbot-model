#!/usr/bin/env bash
# Build a full release from WSL2 / Linux x86_64 in one go: ONNX + TFLite, then the Hailo .hef, then the
# alignment check. Two venvs because the Hailo Dataflow Compiler pins numpy 1.26 while LiteRT needs numpy 2
# (see src/export/README.md). Run from the repo root:
#   bash src/export/release_wsl.sh finetune_gazebo/yolo11n_320_colab_lights v1
# The run is looked up in runs/train/ (copy it there from Drive: weights/best.pt + provenance.json).
set -euo pipefail
RUN=${1:?usage: release_wsl.sh <run or .pt> <version> [config]}
VERSION=${2:?usage: release_wsl.sh <run or .pt> <version> [config]}
CONFIG=${3:-src/export/configs/release.yaml}
PY_TFLITE=${PY_TFLITE:-$HOME/venvs/tb-tflite/bin/python}
PY_HAILO=${PY_HAILO:-$HOME/venvs/tb-hailo/bin/python}

"$PY_TFLITE" src/export/export.py "$RUN" --version "$VERSION" --config "$CONFIG" \
  --only onnx:fp32 onnx:fp16 onnx:int8 tflite:fp32 tflite:fp16 tflite:int8
# The .hef is built from the same checkpoint; mAP of a .hef is measured on the Pi, not here.
"$PY_HAILO" src/export/export.py "$RUN" --version "$VERSION" --config "$CONFIG" --only hef:int8 --no-eval
RELEASE=$("$PY_TFLITE" - "$RUN" "$VERSION" <<'PY'
import sys; sys.path.insert(0, "src/export")
import export
info = export.model_info(export.resolve_model(sys.argv[1]))
print(f"{sys.argv[2]}_{info['arch']}_{info['imgsz']}")
PY
)
"$PY_TFLITE" src/export/compare.py "$RELEASE"
echo "release ready: models/$RELEASE (check int8.hef on the Pi: python src/export/compare.py $RELEASE --files int8.hef)"
