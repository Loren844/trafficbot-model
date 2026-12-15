"""Find the trained models the webcam demo can run: local runs and Colab runs synced by Google Drive.

A run is a folder <root>/train/<stage>/<run>/ as written by src/train/train.py (or the Colab notebook),
with weights/best.pt and args.yaml. Exported .onnx files anywhere under a root are listed too.
Smoke-test runs (*_smoke) are skipped.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
LOCAL_RUNS = REPO / "runs"
# Google Drive for desktop mounts "My Drive" as G: by default; override with --colab-dir or this variable.
COLAB_RUNS = Path(os.environ.get("TRAFFICBOT_COLAB_RUNS", r"G:\My Drive\trafficbot\runs"))


@dataclass
class ModelEntry:
    name: str        # e.g. local:pretrain_mtsd/yolo11n_320
    path: Path
    source: str      # local | colab
    imgsz: int | None
    mtime: float

    def describe(self) -> str:
        size = f"{self.imgsz}" if self.imgsz else "?"
        when = time.strftime("%Y-%m-%d %H:%M", time.localtime(self.mtime))
        return f"{self.name:<45} imgsz {size:<4} {self.path.name:<10} {when}"


def _run_imgsz(run_dir: Path) -> int | None:
    args = run_dir / "args.yaml"
    try:
        return int(yaml.safe_load(args.read_text(encoding="utf-8")).get("imgsz"))
    except (OSError, TypeError, ValueError, AttributeError, yaml.YAMLError):
        return None


def _scan(root: Path, source: str) -> list[ModelEntry]:
    out: list[ModelEntry] = []
    train = root / "train"
    if train.is_dir():
        for best in sorted(train.glob("*/*/weights/best.pt")):
            run = best.parent.parent
            if run.name.endswith("_smoke"):
                continue
            out.append(ModelEntry(f"{source}:{run.parent.name}/{run.name}", best, source,
                                  _run_imgsz(run), best.stat().st_mtime))
    if root.is_dir():
        for onnx in sorted(root.rglob("*.onnx")):
            if any(p.endswith("_smoke") for p in onnx.parts):
                continue
            run = onnx.parent.parent if onnx.parent.name == "weights" else onnx.parent
            rel = onnx.relative_to(root).with_suffix("").as_posix()
            out.append(ModelEntry(f"{source}:{rel}.onnx", onnx, source, _run_imgsz(run), onnx.stat().st_mtime))
    return out


def discover(colab_dir: Path | None = None) -> list[ModelEntry]:
    """Local models first (so local 320 is entry 1), then Colab ones."""
    entries = _scan(LOCAL_RUNS, "local")
    entries.sort(key=lambda e: (e.imgsz != 320, e.name))  # main 320 model first
    colab = _scan(colab_dir or COLAB_RUNS, "colab")
    return entries + sorted(colab, key=lambda e: e.name)


def resolve(choice: str, entries: list[ModelEntry]) -> ModelEntry:
    """A 1-based number from the list, an exact name, or a unique substring of a name."""
    if choice.isdigit() and 1 <= int(choice) <= len(entries):
        return entries[int(choice) - 1]
    exact = [e for e in entries if e.name == choice]
    if exact:
        return exact[0]
    hits = [e for e in entries if choice.lower() in e.name.lower()]
    if len(hits) == 1:
        return hits[0]
    if not hits:
        raise ValueError(f"no model matches '{choice}'")
    raise ValueError(f"'{choice}' matches several models: " + ", ".join(e.name for e in hits))


def print_list(entries: list[ModelEntry]) -> None:
    for i, e in enumerate(entries, 1):
        print(f"  {i:>2}. {e.describe()}")
