#!/usr/bin/env python3
"""Train one stage of the detector with Ultralytics (YOLO11n / YOLOv8n).

Stages are described by a config in configs/ (dataset, initial weights, hyper-parameters):

  pretrain_mtsd    COCO weights -> MTSD sign crops (data/processed/v3)
  finetune_gazebo  pretrain_mtsd best.pt -> Gazebo auto-labelled frames (placeholder until the data exists)

The architecture and input size are chosen on the command line, so the same config gives the main model
(320) and the comparison variant (640). Each run lands in runs/train/<stage>/<arch>_<imgsz>[_<tag>]/ with,
next to the Ultralytics outputs, the resolved dataset file and a provenance.json (config, CLI, git commit,
dataset manifest hash, library versions).

Examples (from the repo root):
  python src/train/train.py --config src/train/configs/pretrain_mtsd.yaml
  python src/train/train.py --config src/train/configs/pretrain_mtsd.yaml --imgsz 640
  python src/train/train.py --config src/train/configs/finetune_gazebo.yaml --arch yolov8n
  python src/train/train.py --config src/train/configs/pretrain_mtsd.yaml --smoke   # 1 short epoch
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
TRAIN_DIR = Path(__file__).resolve().parent
RUNS_DIR = REPO_ROOT / "runs" / "train"
WEIGHTS_DIR = REPO_ROOT / "weights"  # COCO checkpoints downloaded by Ultralytics land here
ARCHS = ("yolo11n", "yolov8n")

THERMAL_CHECK_EVERY = 10   # batches between two GPU temperature reads
THERMAL_REPORT_EVERY = 200 # batches between two status lines
THERMAL_MIN_LOAD = 0.15    # the adaptive limiter never slows training below this share of full speed
THERMAL_MAX_PAUSE = 180    # safety pause at --max-temp lasts at most this long (s)

SMOKE = {"epochs": 1, "fraction": 0.05, "batch": 16, "workers": 2, "plots": False}


def repo_path(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else (REPO_ROOT / p).resolve()


def load_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, check=True)
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=REPO_ROOT, capture_output=True, text=True)
        return out.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")
    except (OSError, subprocess.CalledProcessError):
        return None


def gpu_temperature() -> float | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=5, check=True)
        return float(out.stdout.split()[0])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


def add_thermal_guard(model, target_temp: float, max_temp: float, fixed_load: float | None) -> None:
    """Keep the GPU cool by idling a little after every batch (no admin rights needed).

    The GPU works for a batch, then rests for busy_time * (1/load - 1), so it runs continuously at `load`
    of full speed. With --gpu-load the share is fixed; otherwise it adapts every few batches to hold
    the GPU around target_temp (lower when hotter, higher when cooler). A full pause at max_temp stays as
    a last-resort safety.
    """
    import torch

    if not torch.cuda.is_available() or gpu_temperature() is None:
        return
    st = {"batches": 0, "t0": 0.0, "load": fixed_load or 1.0, "slept": 0.0, "busy": 0.0}

    def on_train_batch_start(trainer) -> None:
        st["t0"] = time.perf_counter()

    def on_train_batch_end(trainer) -> None:
        torch.cuda.synchronize()  # wait for the GPU so busy time is real, not just queued work
        busy = time.perf_counter() - st["t0"]
        st["busy"] += busy
        st["batches"] += 1
        if st["batches"] % THERMAL_CHECK_EVERY == 0:
            t = gpu_temperature()
            if t is not None and max_temp > 0 and t >= max_temp:
                t1 = time.time()
                while t is not None and t > target_temp and time.time() - t1 < THERMAL_MAX_PAUSE:
                    time.sleep(2)
                    t = gpu_temperature()
                print(f"\n[thermal] safety pause at {max_temp:.0f} C for {time.time() - t1:.0f} s, now {t} C")
            elif t is not None and fixed_load is None:
                err = t - target_temp
                if err > 0:
                    st["load"] = max(THERMAL_MIN_LOAD, st["load"] * (1 - 0.02 * err))
                elif err < -2:
                    st["load"] = min(1.0, st["load"] * 1.03)
            if st["batches"] % THERMAL_REPORT_EVERY == 0:
                share = st["busy"] / max(st["busy"] + st["slept"], 1e-9)
                print(f"\n[thermal] GPU {t} C, speed {st['load']:.0%} now, {share:.0%} on average")
        rest = min(busy * (1 / st["load"] - 1), 10.0)
        if rest > 0:
            time.sleep(rest)
            st["slept"] += rest

    model.add_callback("on_train_batch_start", on_train_batch_start)
    model.add_callback("on_train_batch_end", on_train_batch_end)
    if fixed_load:
        print(f"thermal limiter: GPU at {fixed_load:.0%} of full speed, safety pause at {max_temp:.0f} C")
    else:
        print(f"thermal limiter: speed adapts to hold the GPU near {target_temp:.0f} C, safety pause at {max_temp:.0f} C")


def resolve_dataset(ds_file: Path) -> tuple[dict, Path]:
    """Read a dataset file from datasets/, make its root absolute and check it against the built dataset."""
    ds = load_yaml(ds_file)
    root = repo_path(ds["path"])
    names = ds["names"]
    names = [names[i] for i in sorted(names)] if isinstance(names, dict) else list(names)
    if not root.is_dir():
        sys.exit(
            f"dataset not found: {root} (referenced by {ds_file.name})\n"
            "  build it with src/data-prep/build_dataset.py first; see src/train/README.md"
        )
    for split in ("train", "val"):
        if not (root / ds[split]).is_dir():
            sys.exit(f"dataset {root} has no '{ds[split]}' folder")
    # The built dataset carries its own class list (from data-prep/classes.py): it must match.
    labels = root / "labels.txt"
    if labels.exists():
        built = [line.strip() for line in labels.read_text().splitlines() if line.strip()]
        if built != names:
            sys.exit(
                f"class mismatch between {ds_file.name} and {labels}:\n  config : {names}\n  dataset: {built}\n"
                "Both training stages must share the same 6 classes in the same order, otherwise the "
                "detection head is re-initialised at fine-tuning."
            )
    resolved = {"path": root.as_posix(), "train": ds["train"], "val": ds["val"],
                "names": dict(enumerate(names))}
    if ds.get("test") and (root / ds["test"]).is_dir():
        resolved["test"] = ds["test"]
    return resolved, root


def resolve_init_weights(cfg: dict, arch: str, imgsz: int, override: str | None) -> Path | str:
    """COCO checkpoint for a first stage, previous stage's best.pt for a later stage, or --weights."""
    if override:
        p = repo_path(override)
        if not p.exists():
            sys.exit(f"--weights not found: {p}")
        return p
    init = cfg["init"]
    if init == "coco":
        WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
        return WEIGHTS_DIR / f"{arch}.pt"  # downloaded on first use by Ultralytics
    if isinstance(init, dict) and "from_stage" in init:
        p = RUNS_DIR / init["from_stage"] / f"{arch}_{imgsz}" / "weights" / "best.pt"
        if not p.exists():
            sys.exit(
                f"initial weights not found: {p}\n"
                f"  run the '{init['from_stage']}' stage first with the same --arch and --imgsz, "
                "or pass --weights"
            )
        return p
    sys.exit(f"unknown init {init!r} in config (expected 'coco' or {{from_stage: <stage>}})")


def build_blur(spec: dict | None) -> list:
    """Albumentations blur from the config's `blur:` section (replaces Ultralytics' default 1 % blur/gray/CLAHE)."""
    if not spec or not spec.get("p"):
        return []
    try:
        import albumentations as A
    except ImportError:
        sys.exit("the config asks for blur but albumentations is not installed: pip install albumentations")
    return [A.OneOf([A.MotionBlur(blur_limit=tuple(spec.get("motion_limit", (3, 9))), p=1.0),
                     A.GaussianBlur(blur_limit=tuple(spec.get("gaussian_limit", (3, 7))), p=1.0)],
                    p=float(spec["p"]))]


def thermal(model, args) -> None:
    if args.gpu_load is not None and not 0 < args.gpu_load <= 1:
        sys.exit("--gpu-load must be in (0, 1]")
    if not args.no_thermal and args.gpu_load != 1:
        add_thermal_guard(model, args.target_temp, args.max_temp, args.gpu_load)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True, help="stage config, e.g. src/train/configs/pretrain_mtsd.yaml")
    ap.add_argument("--arch", choices=ARCHS, default=None, help="default: the config's arch (yolo11n)")
    ap.add_argument("--imgsz", type=int, default=None, help="default: the config's imgsz (320); 640 for the variant")
    ap.add_argument("--weights", help="initial weights, overrides the config's init")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--batch", type=int, help="default: per-imgsz value from the config")
    ap.add_argument("--device", help="e.g. 0, cpu (default: Ultralytics picks the GPU if any)")
    ap.add_argument("--fraction", type=float, help="use only this fraction of the train set")
    ap.add_argument("--tag", help="suffix for the run folder name")
    ap.add_argument("--smoke", action="store_true", help="1 epoch on 5%% of the data, tagged 'smoke'")
    ap.add_argument("--exist-ok", action="store_true", help="overwrite an existing run folder")
    ap.add_argument("--target-temp", type=float, default=75,
                    help="slow training down just enough to hold the GPU near this temperature (C)")
    ap.add_argument("--gpu-load", type=float,
                    help="fixed share of full speed instead, e.g. 0.6 (1 = no limit)")
    ap.add_argument("--max-temp", type=float, default=85,
                    help="safety: full pause if the GPU still reaches this temperature (C); 0 = off")
    ap.add_argument("--no-thermal", action="store_true", help="no speed limit at all")
    ap.add_argument("--resume", action="store_true",
                    help="continue the interrupted run with the same --config/--arch/--imgsz/--tag from last.pt")
    ap.add_argument("--dry-run", action="store_true", help="print the resolved settings and stop")
    args = ap.parse_args()

    cfg_file = repo_path(args.config)
    cfg = load_yaml(cfg_file)
    stage = cfg["stage"]
    arch = args.arch or cfg.get("arch", "yolo11n")
    imgsz = args.imgsz or cfg.get("imgsz", 320)

    data, ds_root = resolve_dataset(repo_path(TRAIN_DIR / cfg["data"]))

    tag = args.tag or ("smoke" if args.smoke else None)
    run_name = f"{arch}_{imgsz}" + (f"_{tag}" if tag else "")
    run_dir = RUNS_DIR / stage / run_name
    if args.resume:
        last = run_dir / "weights" / "last.pt"
        if not last.exists():
            sys.exit(f"nothing to resume: {last} not found")
        # Ultralytics restores every setting from last.pt but accepts these overrides on resume
        # (e.g. a smaller batch after running out of GPU memory, or another device).
        overrides = {k: getattr(args, k) for k in ("batch", "device") if getattr(args, k) is not None}
        print(f"resume  {last}\nrun     {run_dir}\nargs    " + json.dumps(overrides))
        if args.dry_run:
            return
        from ultralytics import YOLO

        os.chdir(WEIGHTS_DIR if WEIGHTS_DIR.exists() else REPO_ROOT)
        model = YOLO(str(last))
        thermal(model, args)
        model.train(resume=True, **overrides)
        best = run_dir / "weights" / "best.pt"
        if best.exists() and "test" in data:
            YOLO(str(best)).val(data=str(run_dir / "dataset.yaml"), split="test", imgsz=imgsz,
                                project=str(run_dir), name="test", exist_ok=True)
        print(f"done: {best}")
        return
    if (run_dir / "weights").exists() and not args.exist_ok:
        sys.exit(f"{run_dir} already holds a run: use --tag, or --exist-ok to overwrite it")
    init = resolve_init_weights(cfg, arch, imgsz, args.weights)  # a fresh run only: resume needs just last.pt

    batch_cfg = cfg.get("batch", 16)
    batch = batch_cfg.get(imgsz, batch_cfg.get(str(imgsz), 16)) if isinstance(batch_cfg, dict) else batch_cfg
    train_args = {
        **cfg.get("train_args", {}),
        "epochs": cfg.get("epochs", 100),
        "imgsz": imgsz,
        "batch": batch,
    }
    if args.smoke:
        train_args.update(SMOKE)
    for k in ("epochs", "batch", "device", "fraction"):
        if getattr(args, k) is not None:
            train_args[k] = getattr(args, k)
    train_args.update(project=str(run_dir.parent), name=run_name, exist_ok=True)

    print(f"stage   {stage}\nconfig  {cfg_file}\ndataset {ds_root}\ninit    {init}\nrun     {run_dir}")
    print("args    " + json.dumps(train_args, default=str))
    if cfg.get("blur"):
        print("blur    " + json.dumps(cfg["blur"]))
    if args.dry_run:
        return

    run_dir.mkdir(parents=True, exist_ok=True)
    data_file = run_dir / "dataset.yaml"
    data_file.write_text(yaml.safe_dump(data, sort_keys=False))

    import torch
    import ultralytics
    from ultralytics import YOLO

    manifest = ds_root / "manifest.json"
    provenance = {
        "stage": stage,
        "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "argv": sys.argv,
        "config_file": cfg_file.relative_to(REPO_ROOT).as_posix() if cfg_file.is_relative_to(REPO_ROOT) else str(cfg_file),
        "config": cfg,
        "arch": arch,
        "imgsz": imgsz,
        "init_weights": str(init),
        "init_weights_sha256": sha256(Path(init)) if Path(init).exists() else "downloaded at start",
        "dataset": data,
        "dataset_manifest_sha256": sha256(manifest) if manifest.exists() else None,
        "train_args": train_args,
        "thermal": {"target_temp_c": args.target_temp, "gpu_load": args.gpu_load, "max_temp_c": args.max_temp, "off": args.no_thermal},
        "git_commit": git_commit(),
        "versions": {
            "python": platform.python_version(),
            "ultralytics": ultralytics.__version__,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "os": platform.platform(),
        },
    }
    (run_dir / "provenance.json").write_text(json.dumps(provenance, indent=1, default=str))

    # Ultralytics drops helper downloads (AMP check model, fonts...) in the current directory.
    os.chdir(WEIGHTS_DIR if WEIGHTS_DIR.exists() else REPO_ROOT)
    model = YOLO(str(init))
    thermal(model, args)
    blur = build_blur(cfg.get("blur"))
    model.train(data=str(data_file), **train_args, **({"augmentations": blur} if blur else {}))

    best = run_dir / "weights" / "best.pt"
    if best.exists() and "test" in data and not args.smoke:
        # Final numbers on the held-out split of this stage's dataset (the real-photo test set comes later).
        YOLO(str(best)).val(data=str(data_file), split="test", imgsz=imgsz, batch=batch,
                            project=str(run_dir), name="test", exist_ok=True)
    print(f"done: {best}")


if __name__ == "__main__":  # required on Windows: Ultralytics dataloader workers re-import this module
    main()
