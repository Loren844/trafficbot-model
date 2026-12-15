#!/usr/bin/env python3
"""Export a trained detector to the release formats and store it under models/.

One call = one release folder models/<version>_<arch>_<imgsz>/ holding:

  model.pt                          the PyTorch weights the release was built from
  fp32.onnx  fp16.onnx  int8.onnx   ONNX Runtime
  fp32.tflite fp16.tflite int8.tflite   TFLite / LiteRT
  int8.hef                          Hailo-8L (INT8 only)
  metrics.json                      file hashes, test mAP per file, later latency per device

plus an entry in models/registry.yaml. The class list is models/labels.txt (shared by every release).
Which format/precision pairs to build, the calibration images and the evaluation split come from a YAML
config (see configs/release.yaml). All INT8 variants use the same calibration images, so the benchmark
compares quantizers, not calibration sets.

Toolchains (Ultralytics, exports always traced on CPU so every file has FP32 inputs/outputs):
  onnx   fp32/fp16/int8  Ultralytics (fp16: weights converted to FP16, IO kept FP32;
                         int8: ONNX Runtime static QDQ quantization with the calibration images)
  tflite fp32/int8       Ultralytics LiteRT exporter (litert-torch + ai-edge-quantizer): Linux x86_64 / macOS only
  tflite fp16            fp32 LiteRT file + ai-edge-quantizer FP16 weight casting (same toolchain as fp32/int8)
  hef    int8            Ultralytics Hailo exporter (Hailo Dataflow Compiler): Linux x86_64 only
A pair that cannot be built on this machine is skipped with the reason; the rest still runs.

Examples (from the repo root):
  python src/export/export.py yolo11n_320_colab_v2 --version v1 --config src/export/configs/release.yaml
  python src/export/export.py finetune_gazebo/yolo11n_320_colab_v2 --version v1 --only onnx:fp32 onnx:int8
  python src/export/export.py path/to/best.pt --version v0 --config src/export/configs/release.yaml --dry-run
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import traceback
from datetime import datetime, timezone
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = REPO_ROOT / "models"
LABELS_FILE = MODELS_DIR / "labels.txt"
REGISTRY_FILE = MODELS_DIR / "registry.yaml"
LOCAL_RUNS = REPO_ROOT / "runs" / "train"
# Training runs synced to Google Drive (Windows Drive for desktop, then Colab). TRAFFICBOT_RUNS adds roots.
DRIVE_RUNS = [Path("G:/My Drive/trafficbot/runs/train"), Path("/content/drive/MyDrive/trafficbot/runs/train")]

SUPPORTED = {"onnx": ("fp32", "fp16", "int8"), "tflite": ("fp32", "fp16", "int8"), "hef": ("int8",)}
EXT = {"onnx": ".onnx", "tflite": ".tflite", "hef": ".hef"}
QUANTIZE = {"fp32": None, "fp16": 16, "int8": 8}
LINUX_X86 = sys.platform.startswith("linux") and platform.machine() in ("x86_64", "AMD64")
MACOS = sys.platform == "darwin"


class Skip(Exception):
    """A pair that cannot be built on this machine (missing toolchain, wrong OS)."""


# ---------------------------------------------------------------------------------------------- helpers

def repo_path(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else (REPO_ROOT / p).resolve()


def load_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, check=True)
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=REPO_ROOT, capture_output=True, text=True)
        return out.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")
    except (OSError, subprocess.CalledProcessError):
        return None


def read_labels() -> list[str]:
    if not LABELS_FILE.exists():
        sys.exit(f"{LABELS_FILE} is missing: it is the class contract shared by every release")
    return [line.strip() for line in LABELS_FILE.read_text(encoding="utf-8").splitlines() if line.strip()]


def parse_target(t: str) -> tuple[str, str]:
    """'onnx:int8' / 'onnx int8' / {format: onnx, precision: int8} -> ('onnx', 'int8'), with clear errors."""
    if isinstance(t, dict):
        fmt, prec = str(t.get("format", "")), str(t.get("precision", ""))
    else:
        parts = str(t).replace(":", " ").replace("/", " ").split()
        if len(parts) != 2:
            sys.exit(f"bad target {t!r}: expected '<format>:<precision>', e.g. 'onnx:int8'")
        fmt, prec = parts
    fmt, prec = fmt.lower(), prec.lower()
    if fmt not in SUPPORTED:
        sys.exit(f"unknown format {fmt!r} in {t!r}: expected one of {', '.join(SUPPORTED)}")
    if prec not in SUPPORTED[fmt]:
        if fmt == "hef":
            sys.exit(f"hef:{prec} is not possible: the Hailo-8L only runs INT8 models, use hef:int8")
        sys.exit(f"unknown precision {prec!r} for {fmt}: expected one of {', '.join(SUPPORTED[fmt])}")
    return fmt, prec


# ------------------------------------------------------------------------------------------ model lookup

def run_roots() -> list[Path]:
    extra = [Path(p) for p in os.environ.get("TRAFFICBOT_RUNS", "").split(os.pathsep) if p]
    return [r for r in [LOCAL_RUNS, *extra, *DRIVE_RUNS] if r.is_dir()]


def resolve_model(spec: str) -> Path:
    """A .pt path, or a run name ('<run>' or '<stage>/<run>') looked up in runs/train and on Drive."""
    p = Path(spec)
    if p.suffix == ".pt" or p.exists():
        p = repo_path(p) if not p.is_absolute() else p
        if p.is_dir():
            p = p / "weights" / "best.pt"
        if not p.is_file():
            sys.exit(f"model not found: {p}")
        return p
    name = spec.replace("\\", "/").strip("/")
    hits, seen = [], set()
    for root in run_roots():  # local runs first: a run also synced to Drive resolves to the local copy
        for best in root.glob("*/*/weights/best.pt"):
            run = best.parent.parent
            key = f"{run.parent.name}/{run.name}"
            if (key == name or run.name == name) and key not in seen:
                seen.add(key)
                hits.append(best)
    if not hits:
        sys.exit(f"no run named {spec!r} (with weights/best.pt) in: " + ", ".join(map(str, run_roots())))
    if len(hits) > 1:
        sys.exit(f"run name {spec!r} is ambiguous, pass '<stage>/<run>' or the .pt path:\n  "
                 + "\n  ".join(map(str, hits)))
    return hits[0]


def model_info(pt: Path) -> dict:
    """Arch, input size, classes and provenance of a checkpoint (provenance.json of its run when present)."""
    from ultralytics import YOLO

    m = YOLO(str(pt))
    ta = m.ckpt.get("train_args", {}) if isinstance(m.ckpt, dict) else {}
    run_dir = pt.parent.parent if pt.parent.name == "weights" else None
    prov = {}
    if run_dir and (run_dir / "provenance.json").exists():
        prov = json.loads((run_dir / "provenance.json").read_text(encoding="utf-8"))
    arch = prov.get("arch") or Path(m.model.yaml.get("yaml_file", "model")).stem
    imgsz = prov.get("imgsz") or ta.get("imgsz") or 320
    ds = prov.get("dataset", {}).get("path") or ta.get("data")
    return {
        "arch": arch,
        "imgsz": int(imgsz if not isinstance(imgsz, (list, tuple)) else imgsz[0]),
        "names": [m.names[i] for i in sorted(m.names)],
        "run": f"{run_dir.parent.name}/{run_dir.name}" if run_dir else None,
        "run_dir": str(run_dir) if run_dir else None,
        "dataset": Path(ds).name if ds else None,
        "dataset_manifest_sha256": prov.get("dataset_manifest_sha256"),
        "train_git_commit": prov.get("git_commit"),
    }


# --------------------------------------------------------------------------------- calibration / eval data

def calibration_list(cfg: dict) -> list[Path]:
    """Image paths from a list file (one path per line, relative to the file's folder) or an image folder."""
    spec = cfg.get("calibration") or {}
    src = repo_path(spec["source"]) if spec.get("source") else None
    if src is None or not src.exists():
        sys.exit(f"calibration source not found: {src} (config: calibration.source)")
    if src.is_dir():
        imgs = sorted(p for p in src.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"))
    else:
        base = src.parent
        imgs = [(base / line.strip()).resolve() for line in src.read_text(encoding="utf-8").splitlines()
                if line.strip() and not line.startswith("#")]
    missing = [p for p in imgs if not p.exists()]
    if missing:
        sys.exit(f"{len(missing)} calibration image(s) missing, first: {missing[0]}")
    n = spec.get("max_images")
    imgs = imgs[: int(n)] if n else imgs
    if not imgs:
        sys.exit(f"no calibration images in {src}")
    return imgs


def write_calibration_yaml(imgs: list[Path], names: list[str], tmp: Path) -> Path:
    """Dataset file whose train/val splits are exactly the calibration images (Ultralytics calibrates on val)."""
    lst = tmp / "calibration_images.txt"
    lst.write_text("\n".join(p.as_posix() for p in imgs) + "\n", encoding="utf-8")
    f = tmp / "calibration.yaml"
    f.write_text(yaml.safe_dump({"path": tmp.as_posix(), "train": lst.as_posix(), "val": lst.as_posix(),
                                 "names": dict(enumerate(names))}), encoding="utf-8")
    return f


def write_eval_yaml(spec: dict, names: list[str], tmp: Path) -> tuple[Path, str]:
    """Resolve a src/train/datasets/*.yaml file (relative 'path') to an absolute one for validation."""
    ds_file = repo_path(spec["data"])
    ds = load_yaml(ds_file)
    root = repo_path(ds["path"])
    split = spec.get("split", "test")
    if not (root / ds.get(split, "")).is_dir():
        sys.exit(f"evaluation split '{split}' not found in {root} (config: evaluate.data = {spec['data']})")
    out = {"path": root.as_posix(), "train": ds["train"], "val": ds["val"], split: ds[split],
           "names": dict(enumerate(names))}
    f = tmp / "eval.yaml"
    f.write_text(yaml.safe_dump(out), encoding="utf-8")
    return f, split


# ------------------------------------------------------------------------------------------------ exports

def check_platform(fmt: str, prec: str) -> None:
    """Raise Skip before any work when the pair cannot be built here."""
    if fmt == "tflite" and not (LINUX_X86 or MACOS):
        raise Skip("the Ultralytics LiteRT exporter runs on Linux x86_64 or macOS only (use WSL2, Colab or Ubuntu)")
    if fmt == "hef":
        if not LINUX_X86:
            raise Skip("the Hailo Dataflow Compiler runs on x86_64 Linux only (Ubuntu 22.04 boot)")
        try:
            import hailo_sdk_client  # noqa: F401
        except ImportError:
            raise Skip("hailo_sdk_client not importable: install the Hailo Dataflow Compiler v3.x wheel in this venv")


def ultralytics_export(src_pt: Path, **kw) -> Path:
    from ultralytics import YOLO

    out = YOLO(str(src_pt)).export(device="cpu", **kw)
    if not out:
        raise RuntimeError(f"Ultralytics export returned nothing for {kw}")
    return Path(out)


def tflite_fp16(fp32_tflite: Path, out: Path) -> Path:
    """FP16 weights, FP32 compute and IO: weight-only float casting of the fp32 LiteRT file.

    Same converter as fp32/int8 (litert-torch + ai-edge-quantizer), so the three TFLite variants differ only by
    precision. Ultralytics' metadata (appended zip entry, read by its LiteRT backend) is copied over.
    """
    import zipfile

    from ai_edge_quantizer import quantizer, recipe_manager
    from ai_edge_quantizer.algorithm_manager import AlgorithmName
    from ai_edge_quantizer.qtyping import TFLOperationName

    rm = recipe_manager.RecipeManager()
    rm.add_weight_only_config(regex=".*", operation_name=TFLOperationName.ALL_SUPPORTED, num_bits=16,
                              algorithm_key=AlgorithmName.FLOAT_CASTING)
    qt = quantizer.Quantizer(str(fp32_tflite))
    qt.load_quantization_recipe(rm.get_quantization_recipe())
    qt.quantize().export_model(str(out), overwrite=True)
    if zipfile.is_zipfile(fp32_tflite):
        with zipfile.ZipFile(fp32_tflite) as src, zipfile.ZipFile(out, "a", zipfile.ZIP_DEFLATED) as dst:
            if "metadata.json" in src.namelist():
                dst.writestr("metadata.json", src.read("metadata.json"))
    return out


def build(fmt: str, prec: str, src_pt: Path, imgsz: int, cfg: dict, calib_yaml: Path | None,
          work: Path, release: Path) -> Path:
    """Build one pair, return the produced file (still in a working location)."""
    q = QUANTIZE[prec]
    data = str(calib_yaml) if prec == "int8" else None
    if fmt == "onnx":
        return ultralytics_export(src_pt, format="onnx", imgsz=imgsz, quantize=q, data=data,
                                  opset=cfg.get("opset"), simplify=cfg.get("simplify", True))
    if fmt == "tflite" and prec in ("fp32", "int8"):
        return ultralytics_export(src_pt, format="litert", imgsz=imgsz, quantize=q, data=data)
    if fmt == "tflite" and prec == "fp16":
        fp32 = release / "fp32.tflite"
        if not fp32.exists():
            fp32 = shutil.copy2(ultralytics_export(src_pt, format="litert", imgsz=imgsz), work / "fp32.tflite")
        return tflite_fp16(Path(fp32), work / "fp16.tflite")
    if fmt == "hef":
        out = ultralytics_export(src_pt, format="hailo", imgsz=imgsz, quantize=8, data=data,
                                 name=cfg.get("hailo_arch", "hailo8l"))
        hefs = list(out.rglob("*.hef")) if out.is_dir() else [out]
        if not hefs:
            raise RuntimeError(f"no .hef found in {out}")
        return hefs[0]
    raise ValueError(f"{fmt}:{prec}")


# --------------------------------------------------------------------------------------------- evaluation

def can_evaluate(path: Path) -> bool:
    if path.suffix in (".pt", ".onnx"):
        return True
    if path.suffix == ".tflite":
        for mod in ("ai_edge_litert", "tflite_runtime", "tensorflow"):
            try:
                __import__(mod)
                return True
            except ImportError:
                pass
    return False  # .hef runs on the Pi only


def evaluate(path: Path, eval_yaml: Path, split: str, imgsz: int) -> dict:
    from ultralytics import YOLO

    # rect=False: exported files have a fixed square input, so the .pt is scored with the same square letterbox
    # (Ultralytics' default rect batches for .pt would give it a different, non-comparable mAP).
    with tempfile.TemporaryDirectory() as d:
        r = YOLO(str(path), task="detect").val(data=str(eval_yaml), split=split, imgsz=imgsz, batch=1, rect=False,
                                               device="cpu" if path.suffix != ".pt" else None,
                                               project=d, name="val", plots=False, verbose=False)
    return {"mAP50": round(float(r.box.map50), 4), "mAP50-95": round(float(r.box.map), 4),
            "precision": round(float(r.box.mp), 4), "recall": round(float(r.box.mr), 4)}


# -------------------------------------------------------------------------------------------- bookkeeping

def update_registry(entry: dict) -> None:
    reg = load_yaml(REGISTRY_FILE) if REGISTRY_FILE.exists() else {}
    releases = [r for r in (reg.get("releases") or []) if r.get("name") != entry["name"]]
    releases.append(entry)
    releases.sort(key=lambda r: r["name"])
    header = ("# One entry per model release in models/<name>/, written by src/export/export.py.\n"
              "# Files: models/<name>/<precision>.<onnx|tflite|hef>, classes in models/labels.txt.\n")
    REGISTRY_FILE.write_text(header + yaml.safe_dump({"releases": releases}, sort_keys=False, allow_unicode=True),
                             encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", help="a .pt file, a run folder, or a run name ('<run>' or '<stage>/<run>')")
    ap.add_argument("--version", required=True, help="release version, e.g. v1 -> models/v1_<arch>_<imgsz>/")
    ap.add_argument("--config", default=str(Path(__file__).parent / "configs" / "release.yaml"),
                    help="YAML with targets, calibration and evaluation (default: configs/release.yaml)")
    ap.add_argument("--only", nargs="+", metavar="FMT:PREC", help="build only these pairs (overrides targets:)")
    ap.add_argument("--force", action="store_true", help="rebuild files that already exist in the release")
    ap.add_argument("--no-eval", action="store_true", help="skip the mAP evaluation")
    ap.add_argument("--dry-run", action="store_true", help="resolve everything and print the plan, export nothing")
    args = ap.parse_args()

    cfg = load_yaml(repo_path(args.config))
    targets = [parse_target(t) for t in (args.only or cfg.get("targets") or [])]
    if not targets:
        sys.exit("no targets: list them under 'targets:' in the config or pass --only onnx:fp32 ...")
    targets = list(dict.fromkeys(targets))
    labels = read_labels()

    pt = resolve_model(args.model)
    info = model_info(pt)
    if info["names"] != labels:
        sys.exit(f"class mismatch between the model and {LABELS_FILE}:\n  model : {info['names']}\n  labels: {labels}")
    imgsz = int(cfg.get("imgsz") or info["imgsz"])
    name = f"{args.version}_{info['arch']}_{imgsz}"
    release = MODELS_DIR / name
    calib = calibration_list(cfg) if any(p == "int8" for _, p in targets) else []

    print(f"model     : {pt}\n            run {info['run']}, {info['arch']}, imgsz {imgsz}")
    print(f"release   : {release.relative_to(REPO_ROOT)}")
    print(f"targets   : {', '.join(f'{f}:{p}' for f, p in targets)}")
    if calib:
        print(f"calibrate : {len(calib)} images from {cfg['calibration']['source']}")
    ev = None if args.no_eval else cfg.get("evaluate")
    if ev:
        print(f"evaluate  : {ev['data']} split {ev.get('split', 'test')}")
    if args.dry_run:
        for fmt, prec in targets:
            try:
                check_platform(fmt, prec)
                print(f"  {fmt}:{prec:5s} -> {prec}{EXT[fmt]}")
            except Skip as e:
                print(f"  {fmt}:{prec:5s} -> skipped here: {e}")
        return

    # model.pt is the release's source of truth: a release never mixes two checkpoints.
    release.mkdir(parents=True, exist_ok=True)
    model_pt = release / "model.pt"
    if model_pt.exists() and sha256(model_pt) != sha256(pt) and not args.force:
        sys.exit(f"{model_pt} comes from another checkpoint: pick a new --version (or --force to replace it)")
    built: set[str] = set()  # files (re)written by this call: their accuracy is (re)measured
    if not model_pt.exists() or sha256(model_pt) != sha256(pt):
        shutil.copy2(pt, model_pt)
        built.add(model_pt.name)

    metrics_file = release / "metrics.json"
    metrics = json.loads(metrics_file.read_text(encoding="utf-8")) if metrics_file.exists() else {}
    results: dict[str, str] = {}
    with tempfile.TemporaryDirectory(prefix="trafficbot_export_") as tmp:
        tmp = Path(tmp)
        # Ultralytics writes next to its input: export from a scratch copy so the release folder stays clean.
        src_pt = tmp / "model.pt"
        shutil.copy2(model_pt, src_pt)
        calib_yaml = write_calibration_yaml(calib, labels, tmp) if calib else None
        # fp32 TFLite before fp16 TFLite, which is cast from it.
        for fmt, prec in sorted(targets, key=lambda t: (t[0], t[1] != "fp32", t[1])):
            key = f"{fmt}:{prec}"
            dest = release / f"{prec}{EXT[fmt]}"
            if dest.exists() and not args.force:
                results[key] = f"kept existing {dest.name} (use --force to rebuild)"
                continue
            try:
                check_platform(fmt, prec)
                work = tmp / f"{fmt}_{prec}"
                work.mkdir()
                print(f"\n=== {key} ===")
                out = build(fmt, prec, src_pt, imgsz, cfg, calib_yaml, work, release)
                shutil.move(str(out), dest)
                results[key] = f"ok -> {dest.name}"
                built.add(dest.name)
            except Skip as e:
                results[key] = f"skipped: {e}"
            except Exception as e:  # keep going with the other pairs, report at the end
                traceback.print_exc()
                results[key] = f"FAILED: {type(e).__name__}: {e}"
            for leftover in tmp.glob("model*"):  # Ultralytics side outputs (model.onnx, model_hailo_model/...)
                if leftover != src_pt:
                    shutil.rmtree(leftover, ignore_errors=True) if leftover.is_dir() else leftover.unlink()

        files = sorted([model_pt] + [p for p in release.iterdir()
                                     if p.suffix in (".onnx", ".tflite", ".hef")])
        accuracy = metrics.get("accuracy", {})
        if ev:
            eval_yaml, split = write_eval_yaml(ev, labels, tmp)
            accuracy.update({"dataset": ev["data"], "split": split})
            per_file = accuracy.setdefault("files", {})
            for f in files:
                if not can_evaluate(f) or (f.name in per_file and f.name not in built and not args.force):
                    continue
                print(f"\n=== evaluate {f.name} on {split} ===")
                try:
                    per_file[f.name] = evaluate(f, eval_yaml, split, imgsz)
                except Exception as e:
                    traceback.print_exc()
                    per_file[f.name] = {"error": f"{type(e).__name__}: {e}"}

    metrics.update({
        "release": name,
        "arch": info["arch"],
        "imgsz": imgsz,
        "classes": labels,
        # A bare .pt (e.g. the release's own model.pt, passed from WSL or Colab) has no run folder: keep the
        # provenance recorded when the release was created from its run.
        "source": metrics["source"] if info["run"] is None and metrics.get("source") else
        {"weights": str(pt), "run": info["run"], "dataset": info["dataset"],
         "dataset_manifest_sha256": info["dataset_manifest_sha256"],
         "train_git_commit": info["train_git_commit"]},
        "calibration": {"source": cfg.get("calibration", {}).get("source"), "images": len(calib)} if calib
        else metrics.get("calibration"),
        "files": {f.name: {"sha256": sha256(f), "bytes": f.stat().st_size} for f in files},
        "accuracy": accuracy,
        "latency": metrics.get("latency", {}),  # filled by the benchmark, per device and file
        "exported_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "export_git_commit": git_commit(),
        "versions": {"python": platform.python_version(), "os": platform.platform(),
                     **{m: getattr(__import__(m), "__version__", "?") for m in ("ultralytics", "torch")}},
    })
    metrics_file.write_text(json.dumps(metrics, indent=1) + "\n", encoding="utf-8")

    pt_acc = accuracy.get("files", {}).get("model.pt", {})
    update_registry({
        "name": name,
        "arch": info["arch"],
        "imgsz": imgsz,
        "source_run": metrics["source"].get("run"),
        "dataset": metrics["source"].get("dataset"),
        "test_mAP50": pt_acc.get("mAP50"),
        "test_mAP50-95": pt_acc.get("mAP50-95"),
        "eval_split": f"{accuracy.get('dataset')}:{accuracy.get('split')}" if pt_acc else None,
        "date": datetime.now().date().isoformat(),
        "files": [f.name for f in files],
    })

    print("\n=== summary ===")
    for key, msg in sorted(results.items(), key=lambda kv: targets.index(parse_target(kv[0]))):
        print(f"  {key:12s} {msg}")
    for fname, acc in accuracy.get("files", {}).items():
        if "mAP50" in acc:
            print(f"  {fname:12s} mAP50 {acc['mAP50']:.4f}  mAP50-95 {acc['mAP50-95']:.4f}")
    print(f"release: {release}")
    if any(m.startswith("FAILED") for m in results.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
