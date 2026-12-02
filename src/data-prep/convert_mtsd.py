#!/usr/bin/env python3
"""Convert the Mapillary Traffic Sign Dataset (MTSD) to YOLO labels for the sign classes.

Expected input: a folder (searched recursively) with one <id>.json next to each <id>.jpg, as in the
MTSD downloads: {"width", "height", "ispano", "objects": [{"label", "bbox": {xmin,ymin,xmax,ymax}, "properties"}]}.
Sub-folders named "partial" hold partially annotated neighbour images and are skipped by default
(their missing labels would be learned as background).

Output (default data/interim/mtsd): images/, labels/, index.jsonl, variants.json
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

import common
from classes import CLASSES, MTSD_RULES, class_id

RULES = [(re.compile(p), c) for p, c in MTSD_RULES]


def classify(label: str) -> str | None:
    for pat, cls in RULES:
        if pat.match(label):
            return cls
    return None


def scan(src: Path, include_partial: bool):
    by_stem: dict[str, Path] | None = None
    for jf in sorted(src.rglob("*.json")):
        parts = jf.relative_to(src).parts
        partial = "partial" in parts[:-1]
        if partial and not include_partial:
            continue
        try:
            d = json.loads(jf.read_text())
        except (OSError, ValueError):
            print(f"warning: unreadable {jf}", file=sys.stderr)
            continue
        if not isinstance(d, dict) or "objects" not in d:
            continue
        img = next((jf.with_suffix(e) for e in (".jpg", ".jpeg") if jf.with_suffix(e).exists()), None)
        if img is None:
            # Annotations and images may live in separate folders (e.g. annotations/ and images.*/):
            # fall back to a lookup by file name under --src.
            if by_stem is None:
                by_stem = {p.stem: p for pat in ("*.jpg", "*.jpeg") for p in src.rglob(pat)}
            img = by_stem.get(jf.stem)
        if img is None:
            continue
        # Partial images belong to the group of the fully annotated image they sit under.
        group = parts[-2] if partial else jf.stem
        yield jf, img, d, partial, group


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, default=common.DATA_DIR / "raw" / "mtsd")
    ap.add_argument("--out", type=Path, default=common.DATA_DIR / "interim" / "mtsd")
    ap.add_argument("--include-partial", action="store_true", help="also use partially annotated images (not recommended)")
    ap.add_argument("--negatives-ratio", type=float, default=0.1,
                    help="background images kept, as a fraction of the positive images (default 0.1)")
    ap.add_argument("--max-side", type=int, default=1280, help="downscale images above this size, 0 = keep (default 1280)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=0, help="process at most N images (quick test)")
    args = ap.parse_args()

    if not args.src.is_dir():
        sys.exit(f"source folder not found: {args.src}")

    stats: Counter = Counter()
    positives, negatives = [], []
    for jf, img, d, partial, group in scan(args.src, args.include_partial):
        stats["json_seen"] += 1
        w, h = d.get("width"), d.get("height")
        if d.get("ispano") or not w or not h:
            stats["skipped_pano_or_no_size"] += 1
            continue
        boxes, ambiguous = [], False
        for o in d["objects"]:
            cls = classify(o.get("label", ""))
            if cls is None:
                continue
            props = o.get("properties", {})
            if props.get("dummy"):
                continue
            if props.get("ambiguous"):
                ambiguous = True  # an unsure target box: drop the image rather than risk a hidden positive
                continue
            b = o["bbox"]
            line = common.yolo_line(class_id(cls), b["xmin"], b["ymin"], b["xmax"], b["ymax"], w, h)
            if line:
                boxes.append((cls, o["label"], line))
        if ambiguous:
            stats["dropped_ambiguous"] += 1
            continue
        item = {"jf": jf, "img": img, "w": w, "h": h, "group": group, "boxes": boxes}
        if boxes:
            positives.append(item)
        elif not partial:  # a partial image with no target box proves nothing
            negatives.append(item)

    rng = random.Random(args.seed)
    n_neg = min(len(negatives), int(args.negatives_ratio * len(positives)))
    items = positives + rng.sample(negatives, n_neg)
    rng.shuffle(items)
    if args.limit:
        items = items[: args.limit]

    records, variants, seen = [], Counter(), set()
    (args.out / "images").mkdir(parents=True, exist_ok=True)
    for it in items:
        stem = it["jf"].stem
        if stem in seen:
            stats["skipped_duplicate_id"] += 1
            continue
        iw, ih = common.image_size(it["img"])
        if abs(iw / ih - it["w"] / it["h"]) > 0.01 * (it["w"] / it["h"]):
            stats["skipped_size_mismatch"] += 1
            continue
        seen.add(stem)
        common.write_sample(args.out, stem, it["img"], [b[2] for b in it["boxes"]], args.max_side)
        counts = Counter(b[0] for b in it["boxes"])
        variants.update(b[1] for b in it["boxes"])
        records.append({"stem": stem, "group": it["group"], "source": "mtsd", "counts": dict(counts)})
        stats["written_positive" if it["boxes"] else "written_negative"] += 1

    common.write_index(args.out, records)
    (args.out / "variants.json").write_text(json.dumps(dict(sorted(variants.items())), indent=2))

    print(f"MTSD -> {args.out}")
    for k, v in sorted(stats.items()):
        print(f"  {k:28s} {v}")
    total = Counter()
    for r in records:
        total.update(r["counts"])
    for c in CLASSES[:4]:
        print(f"  boxes {c:20s} {total.get(c, 0)}")
    print("  design variants kept (see variants.json):")
    for k, v in sorted(variants.items()):
        print(f"    {v:6d}  {k}")


if __name__ == "__main__":
    main()
