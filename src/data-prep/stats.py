#!/usr/bin/env python3
"""Print per-split class counts and how small the boxes get once the image is fed to the model.

Usage: python stats.py data/processed/v0 [--sizes 320 640]
A box smaller than ~8 px after resizing is very hard for a nano detector to learn; the share of such
boxes per class tells you whether the dataset needs 640 input or crops.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import common
from classes import CLASSES

SPLITS = ["train", "val", "test"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", type=Path)
    ap.add_argument("--sizes", type=int, nargs="+", default=[320, 640])
    args = ap.parse_args()

    small = {sz: defaultdict(lambda: [0, 0, 0]) for sz in args.sizes}  # per class: [<8px, <16px, total]
    for s in SPLITS:
        lab_dir = args.dataset / "labels" / s
        if not lab_dir.is_dir():
            continue
        inst, empty, n = Counter(), 0, 0
        for lf in sorted(lab_dir.glob("*.txt")):
            n += 1
            lines = [l.split() for l in lf.read_text().splitlines() if l.strip()]
            empty += not lines
            if not lines:
                continue
            w, h = common.image_size(args.dataset / "images" / s / f"{lf.stem}.jpg")
            for cid, _cx, _cy, bw, bh in lines:
                cls = CLASSES[int(cid)]
                inst[cls] += 1
                for sz in args.sizes:
                    scale = sz / max(w, h)
                    px = min(float(bw) * w, float(bh) * h) * scale
                    c = small[sz][cls]
                    c[0] += px < 8
                    c[1] += px < 16
                    c[2] += 1
        print(f"{s}: {n} images ({empty} without target), instances: " + ", ".join(f"{c}={inst.get(c, 0)}" for c in CLASSES))

    for sz in args.sizes:
        print(f"\nBoxes smaller than 8 px / 16 px (shorter side) with the long image side resized to {sz}:")
        for c in CLASSES:
            lt8, lt16, tot = small[sz].get(c, [0, 0, 0])
            if tot:
                print(f"  {c:18s} {lt8 / tot:6.1%} < 8 px   {lt16 / tot:6.1%} < 16 px   (n={tot})")


if __name__ == "__main__":
    main()
