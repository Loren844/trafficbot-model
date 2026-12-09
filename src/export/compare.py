#!/usr/bin/env python3
"""Check that the exported files of a release behave like the PyTorch model they come from.

model.pt and every exported file of models/<release>/ (or the files given with --files) are run on the same
letterboxed images, through Ultralytics' AutoBackend (same pre- and post-processing for every format), and each
file is compared with model.pt on two levels:

  raw outputs   max / mean absolute difference of the class scores, mean box difference (pixels),
                cosine similarity of the whole output tensor
  detections    after the same NMS: share of model.pt detections found again (same class, IoU >= --match-iou),
                extra detections, mean IoU and mean |confidence difference| of the matched pairs

A file passes when its detection agreement reaches the threshold of its precision (fp32/fp16: 0.99,
int8: 0.90 by default). The report goes to the console and to models/<release>/alignment.json.
Files this machine cannot run (.hef everywhere but the Pi, .tflite without a TFLite runtime) are skipped.

Examples (from the repo root):
  python src/export/compare.py v1_yolo11n_320
  python src/export/compare.py v1_yolo11n_320 --images data/processed/gazebo_v2_lights/images/test --n 100
  python src/export/compare.py models/v1_yolo11n_320 --files int8.onnx int8.tflite
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = REPO_ROOT / "models"
EXPORTED = (".onnx", ".tflite", ".hef")
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")
DEFAULT_IMAGES = "data/processed/gazebo_v2_lights/images/test"
THRESHOLDS = {"fp32": 0.99, "fp16": 0.99, "int8": 0.90}


def repo_path(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else (REPO_ROOT / p).resolve()


def resolve_release(spec: str) -> Path:
    for cand in (Path(spec), MODELS_DIR / spec, repo_path(spec)):
        if cand.is_dir() and (cand / "model.pt").exists():
            return cand
    sys.exit(f"release not found (a folder with model.pt): {spec}; releases: "
             + ", ".join(p.name for p in MODELS_DIR.iterdir() if (p / "model.pt").exists()))


def list_images(spec: str, n: int, seed: int) -> list[Path]:
    src = repo_path(spec)
    if src.is_dir():
        imgs = sorted(p for p in src.rglob("*") if p.suffix.lower() in IMG_EXT)
    elif src.is_file():
        imgs = [(src.parent / line.strip()).resolve() for line in src.read_text(encoding="utf-8").splitlines()
                if line.strip() and not line.startswith("#")]
    else:
        sys.exit(f"images not found: {src}")
    if not imgs:
        sys.exit(f"no images in {src}")
    if n and len(imgs) > n:  # fixed random subset: spread over the whole set, same images on every machine
        idx = np.random.default_rng(seed).choice(len(imgs), n, replace=False)
        imgs = [imgs[i] for i in sorted(idx)]
    return imgs


def preprocess(path: Path, imgsz: int):
    """Square letterbox (the exported input), BGR -> RGB, [0, 1], NCHW float32 tensor."""
    import cv2
    import torch
    from ultralytics.data.augment import LetterBox

    im = cv2.imread(str(path))
    if im is None:
        raise ValueError(f"cannot read {path}")
    im = LetterBox(new_shape=(imgsz, imgsz), auto=False)(image=im)
    im = np.ascontiguousarray(im[..., ::-1].transpose(2, 0, 1), dtype=np.float32) / 255.0
    return torch.from_numpy(im)[None]


def can_run(path: Path) -> str | None:
    """None if this machine can run the file, else the reason."""
    if path.suffix == ".hef":
        return "a .hef runs on the Hailo-8L only (compare on the Pi 5)"
    if path.suffix == ".tflite":
        for mod in ("ai_edge_litert", "tflite_runtime", "tensorflow"):
            try:
                __import__(mod)
                return None
            except ImportError:
                pass
        return "no TFLite runtime installed (pip install ai-edge-litert)"
    return None


def load(path: Path):
    from ultralytics.nn.autobackend import AutoBackend

    return AutoBackend(str(path), device="cpu", verbose=False)


def raw_output(backend, x):
    import torch

    y = backend(x)
    while isinstance(y, (list, tuple)):
        y = y[0]
    if isinstance(y, np.ndarray):
        y = torch.from_numpy(y)
    return y.float()


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU matrix between xyxy boxes a (n, 4) and b (m, 4)."""
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(br - tl, 0, None), axis=2)
    area = lambda z: np.prod(z[:, 2:] - z[:, :2], axis=1)  # noqa: E731
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def match(ref: np.ndarray, det: np.ndarray, min_iou: float) -> tuple[int, list[float], list[float]]:
    """Greedy one-to-one matching of detections (x1, y1, x2, y2, conf, cls) by class and IoU."""
    if len(ref) == 0 or len(det) == 0:
        return 0, [], []
    iou = box_iou(ref[:, :4], det[:, :4])
    iou[ref[:, 5][:, None] != det[:, 5][None, :]] = 0
    ious, dconf, used = [], [], set()
    for i in np.argsort(-ref[:, 4]):
        order = [j for j in np.argsort(-iou[i]) if j not in used and iou[i, j] >= min_iou]
        if order:
            j = order[0]
            used.add(j)
            ious.append(float(iou[i, j]))
            dconf.append(abs(float(ref[i, 4] - det[j, 4])))
    return len(ious), ious, dconf


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("release", help="release name in models/ (e.g. v1_yolo11n_320) or its folder")
    ap.add_argument("--files", nargs="+", help="exported files to check (default: every .onnx/.tflite/.hef)")
    ap.add_argument("--images", default=DEFAULT_IMAGES, help=f"image folder or list file (default {DEFAULT_IMAGES})")
    ap.add_argument("--n", type=int, default=200, help="number of images (fixed random subset, 0 = all)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--conf", type=float, default=0.25, help="NMS confidence threshold (as in the demo)")
    ap.add_argument("--iou", type=float, default=0.7, help="NMS IoU threshold")
    ap.add_argument("--match-iou", type=float, default=0.5, help="IoU for a detection to count as the same one")
    ap.add_argument("--min-agreement", type=float, help="pass threshold for every file (default per precision: "
                    + ", ".join(f"{k} {v}" for k, v in THRESHOLDS.items()) + ")")
    ap.add_argument("--no-save", action="store_true", help="do not write alignment.json")
    args = ap.parse_args()

    import torch
    from ultralytics.utils.nms import non_max_suppression

    release = resolve_release(args.release)
    meta = json.loads((release / "metrics.json").read_text(encoding="utf-8")) if (release / "metrics.json").exists() else {}
    imgsz = int(meta.get("imgsz", 320))
    files = [release / f for f in args.files] if args.files else sorted(p for p in release.iterdir() if p.suffix in EXPORTED)
    for f in files:
        if not f.exists():
            sys.exit(f"not found: {f}")
    if not files:
        sys.exit(f"no exported files in {release}")
    imgs = list_images(args.images, args.n, args.seed)
    print(f"release {release.name}, imgsz {imgsz}, {len(imgs)} images from {args.images}")

    ref_model = load(release / "model.pt")
    xs = [preprocess(p, imgsz) for p in imgs]
    with torch.no_grad():
        ref_raw = [raw_output(ref_model, x) for x in xs]
    nms = lambda y: non_max_suppression(y, args.conf, args.iou)[0].cpu().numpy()  # noqa: E731
    ref_det = [nms(y) for y in ref_raw]
    n_ref = sum(len(d) for d in ref_det)
    nc = ref_raw[0].shape[1] - 4

    report = {}
    for f in files:
        reason = can_run(f)
        if reason:
            report[f.name] = {"skipped": reason}
            continue
        print(f"\n=== {f.name} ===")
        try:
            backend = load(f)
            score_max, score_mean, box_mean, cos = 0.0, [], [], []
            found, extra, ious, dconfs, n_det = 0, 0, [], [], 0
            with torch.no_grad():
                for x, yr, dr in zip(xs, ref_raw, ref_det):
                    y = raw_output(backend, x)
                    if y.shape != yr.shape:
                        raise ValueError(f"output shape {tuple(y.shape)} != model.pt {tuple(yr.shape)}")
                    ds = (y[:, 4:] - yr[:, 4:]).abs()
                    score_max = max(score_max, float(ds.max()))
                    score_mean.append(float(ds.mean()))
                    # box error only where model.pt sees something, background anchors carry no information
                    keep = yr[0, 4:].amax(0) >= args.conf
                    if keep.any():
                        box_mean.append(float((y[0, :4, keep] - yr[0, :4, keep]).abs().mean()))
                    cos.append(float(torch.nn.functional.cosine_similarity(y.flatten(), yr.flatten(), dim=0)))
                    d = nms(y)
                    k, i, c = match(dr, d, args.match_iou)
                    found, extra, n_det = found + k, extra + len(d) - k, n_det + len(d)
                    ious += i
                    dconfs += c
            prec = f.stem.split("_")[0]
            threshold = args.min_agreement or THRESHOLDS.get(prec, 0.9)
            agreement = found / n_ref if n_ref else 1.0
            report[f.name] = {
                "score_abs_diff_max": round(score_max, 5),
                "score_abs_diff_mean": round(float(np.mean(score_mean)), 6),
                "box_abs_diff_px_mean": round(float(np.mean(box_mean)), 3) if box_mean else None,
                "cosine_similarity_min": round(float(np.min(cos)), 6),
                "detections_ref": n_ref,
                "detections": n_det,
                "agreement": round(agreement, 4),
                "extra_detections": extra,
                "matched_iou_mean": round(float(np.mean(ious)), 4) if ious else None,
                "matched_conf_diff_mean": round(float(np.mean(dconfs)), 4) if dconfs else None,
                "threshold": threshold,
                "pass": agreement >= threshold,
            }
        except Exception as e:
            report[f.name] = {"error": f"{type(e).__name__}: {e}", "pass": False}

    print(f"\nreference model.pt: {n_ref} detections on {len(imgs)} images ({nc} classes, conf {args.conf})")
    print(f"{'file':14s} {'agree':>7s} {'extra':>6s} {'IoU':>6s} {'dconf':>6s} {'dscore max':>10s} "
          f"{'dbox px':>8s} {'cos min':>9s}  verdict")
    for name, r in report.items():
        if "skipped" in r or "error" in r:
            print(f"{name:14s} {'skipped: ' + r['skipped'] if 'skipped' in r else 'ERROR: ' + r['error']}")
            continue
        fmt = lambda v, s: f"{v:{s}}" if v is not None else "-"  # noqa: E731
        print(f"{name:14s} {r['agreement']:7.3f} {r['extra_detections']:6d} {fmt(r['matched_iou_mean'], '6.3f')} "
              f"{fmt(r['matched_conf_diff_mean'], '6.3f')} {r['score_abs_diff_max']:10.4f} "
              f"{fmt(r['box_abs_diff_px_mean'], '8.3f')} {r['cosine_similarity_min']:9.5f}  "
              f"{'PASS' if r['pass'] else 'FAIL'} (>= {r['threshold']})")

    if not args.no_save:
        prev = release / "alignment.json"  # keep results of files not checked this time (e.g. .hef from the Pi)
        old = json.loads(prev.read_text(encoding="utf-8")).get("files", {}) if prev.exists() else {}
        report = {**old, **report}
        out = {"release": release.name, "imgsz": imgsz, "images": args.images, "n_images": len(imgs),
               "seed": args.seed, "conf": args.conf, "iou": args.iou, "match_iou": args.match_iou,
               "date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "files": report}
        (release / "alignment.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
        print(f"\nwritten: {release / 'alignment.json'}")
    if any(r.get("pass") is False for r in report.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
