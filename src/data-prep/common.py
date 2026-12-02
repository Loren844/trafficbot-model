"""Shared helpers for the data-prep scripts (standard library + Pillow)."""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"


def yolo_line(cls_id: int, x0: float, y0: float, x1: float, y1: float, w: float, h: float) -> str | None:
    """Pixel box -> normalized YOLO line. Returns None for boxes smaller than 1 px after clamping."""
    x0, x1 = sorted((min(max(x0, 0.0), w), min(max(x1, 0.0), w)))
    y0, y1 = sorted((min(max(y0, 0.0), h), min(max(y1, 0.0), h)))
    if x1 - x0 < 1.0 or y1 - y0 < 1.0:
        return None
    cx, cy = (x0 + x1) / 2 / w, (y0 + y1) / 2 / h
    bw, bh = (x1 - x0) / w, (y1 - y0) / h
    return f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"


def image_size(path: Path) -> tuple[int, int]:
    from PIL import Image

    with Image.open(path) as im:
        return im.size


def save_image(src: Path, dst: Path, max_side: int = 0, quality: int = 92) -> None:
    """Copy a JPEG as is, or re-encode (non-JPEG source, or longest side above max_side)."""
    from PIL import Image

    dst.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src) as im:
        w, h = im.size
        too_big = bool(max_side) and max(w, h) > max_side
        if src.suffix.lower() == ".jpg" and not too_big:
            shutil.copyfile(src, dst)
            return
        im = im.convert("RGB")
        if too_big:
            s = max_side / max(w, h)
            im = im.resize((round(w * s), round(h * s)), Image.LANCZOS)
        im.save(dst, "JPEG", quality=quality)


def write_sample(out_dir: Path, stem: str, src_img: Path, lines: list[str], max_side: int) -> None:
    save_image(src_img, out_dir / "images" / f"{stem}.jpg", max_side)
    (out_dir / "labels").mkdir(parents=True, exist_ok=True)
    (out_dir / "labels" / f"{stem}.txt").write_text("".join(line + "\n" for line in lines))


def write_index(out_dir: Path, records: list[dict]) -> None:
    """index.jsonl: one record per sample (stem, group, source, counts). The build step trusts only this file."""
    with (out_dir / "index.jsonl").open("w") as f:
        for r in records:
            f.write(json.dumps(r, sort_keys=True) + "\n")


def read_index(src_dir: Path) -> list[dict]:
    idx = src_dir / "index.jsonl"
    if idx.exists():
        return [json.loads(line) for line in idx.read_text().splitlines() if line.strip()]
    # Hand-made source (e.g. own captures): every image is its own group.
    return [
        {"stem": p.stem, "group": p.stem, "source": src_dir.name, "counts": {}}
        for p in sorted((src_dir / "images").glob("*.jpg"))
    ]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
