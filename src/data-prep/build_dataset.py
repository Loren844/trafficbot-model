#!/usr/bin/env python3
"""Merge the interim sources into one frozen, versioned YOLO dataset.

- Splits train/val/test with a fixed seed, per source, by GROUP (a whole sequence or image id goes to one
  split), so near-duplicate frames never end up on both sides of the train/test line. A group shared by
  several sources (e.g. an MTSD photo in `mtsd` and its crops in `mtsd_crops`) keeps the split it got from
  the first source, so a photo and its crops are never split apart.
- Writes data/processed/<name>/{images,labels}/{train,val,test}, data.yaml, labels.txt,
  calibration.txt (a subset of train, disjoint from test, for INT8 calibration) and manifest.json
  (seed, class counts per split, sha256 of every file).
- Refuses to overwrite an existing version: use a new --name instead.

Own captures can be added as another source: a folder with images/*.jpg and labels/*.txt (YOLO format,
class ids as in classes.py); without an index.jsonl every image is its own group.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import common
from classes import CLASSES

SPLITS = ["train", "val", "test"]


def assign_splits(records: list[dict], ratios: list[float], rng: random.Random, fixed: dict[str, str]) -> None:
    """Split one source by group. `fixed` maps groups already placed by an earlier source to their split:
    those keep it (and count towards the targets), the new groups are placed and added to `fixed`."""
    groups: dict[str, list[dict]] = {}
    for r in records:
        groups.setdefault(r["group"], []).append(r)
    n = len(records)
    target = {s: ratio * n for s, ratio in zip(SPLITS, ratios)}
    cur = dict.fromkeys(SPLITS, 0)
    for g in sorted(groups.keys() & fixed.keys()):
        for r in groups[g]:
            r["split"] = fixed[g]
        cur[fixed[g]] += len(groups[g])
    keys = sorted(groups.keys() - fixed.keys())
    rng.shuffle(keys)
    for g in keys:
        s = max(SPLITS, key=lambda s: target[s] - cur[s])
        for r in groups[g]:
            r["split"] = s
        cur[s] += len(groups[g])
        fixed[g] = s


def place(src: Path, dst: Path, link: bool) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if link:
        try:
            os.link(src, dst)
            return
        except OSError:
            pass
    shutil.copyfile(src, dst)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sources", type=Path, nargs="+",
                    default=[common.DATA_DIR / "interim" / "mtsd", common.DATA_DIR / "interim" / "bstld"])
    ap.add_argument("--out-root", type=Path, default=common.DATA_DIR / "processed")
    ap.add_argument("--name", default="v0")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ratios", type=float, nargs=3, default=[0.8, 0.1, 0.1], metavar=("TRAIN", "VAL", "TEST"))
    ap.add_argument("--source-ratios", nargs=4, action="append", default=[], metavar=("SOURCE", "TRAIN", "VAL", "TEST"),
                    help="ratios for one source (folder name), overriding --ratios; repeatable. "
                         "E.g. --source-ratios gazebo_v3 0 0.5 0.5 keeps a whole source out of train")
    ap.add_argument("--calib-size", type=int, default=200)
    ap.add_argument("--link", action="store_true", help="hard-link instead of copying (same disk only)")
    args = ap.parse_args()

    out = args.out_root / args.name
    if out.exists():
        sys.exit(f"{out} already exists: dataset versions are frozen, pick a new --name")
    if abs(sum(args.ratios) - 1) > 1e-6:
        sys.exit("--ratios must sum to 1")

    source_ratios = {name: [float(x) for x in r] for name, *r in args.source_ratios}
    if any(abs(sum(r) - 1) > 1e-6 for r in source_ratios.values()):
        sys.exit("--source-ratios must sum to 1")
    rng = random.Random(args.seed)
    records = []
    group_split: dict[str, str] = {}  # shared across sources: one group, one split
    for sdir in args.sources:
        if not sdir.is_dir():
            sys.exit(f"source not found: {sdir} (run its converter first)")
        recs = common.read_index(sdir)
        if not recs:
            sys.exit(f"source is empty: {sdir}")
        for r in recs:
            r["_dir"] = sdir
            r["source"] = r.get("source") or sdir.name
        assign_splits(recs, args.ratios, rng)
        records += recs

    stems = [r["stem"] for r in records]
    if len(set(stems)) != len(stems):
        sys.exit("duplicate sample names across sources")

    files = {}
    for r in records:
        for kind, ext in (("images", ".jpg"), ("labels", ".txt")):
            src = r["_dir"] / kind / f"{r['stem']}{ext}"
            if not src.exists():
                sys.exit(f"missing file listed in the index: {src}")
            dst = out / kind / r["split"] / f"{r['stem']}{ext}"
            place(src, dst, args.link)
            files[dst.relative_to(out).as_posix()] = common.sha256_file(dst)

    split_info = {}
    for s in SPLITS:
        inst: Counter = Counter()
        rs = [r for r in records if r["split"] == s]
        for r in rs:
            for line in (out / "labels" / s / f"{r['stem']}.txt").read_text().splitlines():
                inst[CLASSES[int(line.split()[0])]] += 1
        split_info[s] = {"images": len(rs), "instances": {c: inst.get(c, 0) for c in CLASSES}}
        if not rs:
            print(f"warning: split '{s}' is empty (too few groups)", file=sys.stderr)
    # The split is by group and not stratified: a rare class can miss a split entirely.
    for s in ("val", "test"):
        missing = [c for c in CLASSES if split_info[s]["instances"][c] == 0]
        if split_info[s]["images"] and missing:
            print(f"warning: no '{s}' example for {missing}: metrics for these classes will be meaningless; "
                  f"try another --seed or add data", file=sys.stderr)

    train = sorted(r["stem"] for r in records if r["split"] == "train")
    calib = sorted(rng.sample(train, min(args.calib_size, len(train))))
    (out / "calibration.txt").write_text("".join(f"images/train/{s}.jpg\n" for s in calib))
    (out / "labels.txt").write_text("".join(c + "\n" for c in CLASSES))
    names = "".join(f"  {i}: {c}\n" for i, c in enumerate(CLASSES))
    (out / "data.yaml").write_text(
        "# Ultralytics-style dataset file; paths are relative to this file\n"
        "train: images/train\nval: images/val\ntest: images/test\nnames:\n" + names
    )
    manifest = {
        "name": args.name,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": args.seed,
        "ratios": dict(zip(SPLITS, args.ratios)),
        "source_ratios": {k: dict(zip(SPLITS, v)) for k, v in source_ratios.items()},
        "classes": CLASSES,
        "sources": dict(Counter(r["source"] for r in records)),
        "splits": split_info,
        "calibration_images": len(calib),
        "files": dict(sorted(files.items())),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))

    print(f"dataset {args.name} -> {out}  ({len(records)} images, seed {args.seed})")
    for s in SPLITS:
        print(f"  {s:5s} {split_info[s]['images']:6d} images  {split_info[s]['instances']}")


if __name__ == "__main__":
    main()
