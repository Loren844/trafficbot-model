#!/usr/bin/env python3
"""Convert the Bosch Small Traffic Lights Dataset (BSTLD) to YOLO labels (red_light, green_light).

NOTE: written from the format of the Bosch reference scripts (a YAML list of
{path, boxes: [{label, x_min, y_min, x_max, y_max, occluded}]}, paths relative to the YAML file).
It has only been tested on a synthetic file in that format. It stops with a clear message if the real
files differ, instead of guessing.

Frames are 15 fps video, so most are near-duplicates: --every keeps one frame in N per sequence. The
training set has only a handful of sequences (7 in dataset_train_rgb), so splitting by whole sequence
would leave some splits without lights: each sequence is cut into blocks of --block-frames consecutive
frames and the block is the split group. Frames on either side of a block boundary are still similar,
so a few near-duplicates can straddle two splits; keep blocks long (the default is about 20 s).

Output (default data/interim/bstld): images/, labels/, index.jsonl
"""
from __future__ import annotations

import argparse
import random
import sys
from collections import Counter
from pathlib import Path

import yaml

import common
from classes import BSTLD_IGNORE, BSTLD_MAP, CLASSES, class_id


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, default=common.DATA_DIR / "raw" / "bstld",
                    help="folder with the unzipped dataset (searched recursively for *.yaml)")
    ap.add_argument("--yaml", type=Path, nargs="*", help="annotation files to use instead of searching --src")
    ap.add_argument("--out", type=Path, default=common.DATA_DIR / "interim" / "bstld")
    ap.add_argument("--every", type=int, default=5, help="keep one frame in N per sequence (default 5)")
    ap.add_argument("--block-frames", type=int, default=300,
                    help="cut each sequence into blocks of N consecutive frames (original numbering) "
                         "used as split groups; 0 = one group per whole sequence (default 300, about 20 s)")
    ap.add_argument("--negatives-ratio", type=float, default=0.1)
    ap.add_argument("--max-side", type=int, default=1280)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    yamls = args.yaml or sorted(args.src.rglob("*.yaml"))
    if not yamls:
        sys.exit(f"no .yaml annotation file found under {args.src}")

    stats: Counter = Counter()
    positives, negatives = [], []
    sequences: dict[str, list] = {}
    for yf in yamls:
        data = yaml.safe_load(yf.read_text())
        if not isinstance(data, list):
            sys.exit(f"{yf}: expected a YAML list of frames, got {type(data).__name__}")
        for e in data:
            if not isinstance(e, dict) or "path" not in e or "boxes" not in e:
                sys.exit(f"{yf}: unexpected frame entry (need 'path' and 'boxes'): {str(e)[:200]}")
            stats["frames_seen"] += 1
            img = (yf.parent / e["path"]).resolve()
            sequences.setdefault(f"{yf.stem}_{img.parent.name}", []).append((img, e))
    print(f"{len(sequences)} sequence(s) in the annotation files")

    for seq, frames in sorted(sequences.items()):
        # chronological order (frame files are numbered), then 1 frame in `every`
        frames.sort(key=lambda t: (int(t[0].stem) if t[0].stem.isdigit() else 0, t[0].name))
        for pos, (img, e) in enumerate(frames):
            if pos % args.every:
                continue
            if not img.exists():
                stats["missing_image"] += 1
                continue
            labels = [b["label"] for b in e["boxes"]]
            if any(l not in BSTLD_MAP and l not in BSTLD_IGNORE for l in labels):
                stats["dropped_unsupported_label"] += 1  # arrow lights etc.
                continue
            # A sequence is cut into blocks of consecutive frames; each block is one split group.
            group = f"{seq}_b{pos // args.block_frames:03d}" if args.block_frames else seq
            item = {"img": img, "group": group, "boxes": [b for b in e["boxes"] if b["label"] in BSTLD_MAP]}
            (positives if item["boxes"] else negatives).append(item)

    if stats["frames_seen"] and stats["missing_image"] > 0.5 * (len(positives) + len(negatives) + stats["missing_image"]):
        sys.exit("more than half of the images referenced by the YAML are missing: check the unzipped layout "
                 "and that the YAML sits next to the image folders it points to")

    rng = random.Random(args.seed)
    n_neg = min(len(negatives), int(args.negatives_ratio * len(positives)))
    items = positives + rng.sample(negatives, n_neg)
    rng.shuffle(items)
    if args.limit:
        items = items[: args.limit]

    records, seen = [], set()
    (args.out / "images").mkdir(parents=True, exist_ok=True)
    for it in items:
        w, h = common.image_size(it["img"])
        lines, counts = [], Counter()
        for b in it["boxes"]:
            cls = BSTLD_MAP[b["label"]]
            line = common.yolo_line(class_id(cls), b["x_min"], b["y_min"], b["x_max"], b["y_max"], w, h)
            if line:
                lines.append(line)
                counts[cls] += 1
        stem = f"bstld_{it['group']}_{it['img'].stem}".replace(" ", "_")
        if stem in seen:
            stats["skipped_duplicate_id"] += 1
            continue
        seen.add(stem)
        common.write_sample(args.out, stem, it["img"], lines, args.max_side)
        records.append({"stem": stem, "group": it["group"], "source": "bstld", "counts": dict(counts)})
        stats["written_positive" if lines else "written_negative"] += 1

    common.write_index(args.out, records)
    print(f"BSTLD -> {args.out}")
    for k, v in sorted(stats.items()):
        print(f"  {k:28s} {v}")
    total = Counter()
    for r in records:
        total.update(r["counts"])
    for c in CLASSES[4:]:
        print(f"  boxes {c:20s} {total.get(c, 0)}")


if __name__ == "__main__":
    main()
