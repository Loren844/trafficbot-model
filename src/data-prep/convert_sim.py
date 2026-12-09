#!/usr/bin/env python3
"""Gazebo auto-labelled frames (trafficBot dataset.launch.py) -> one interim source for build_dataset.py.

Input: --src holds one folder per recording (e.g. sim_v1/, sim_v2/, sim_v3_murs/), each with images/*.png,
labels/*.txt (YOLO), data.yaml (class names) and meta.csv (one row per box, with the robot pose).

- Class ids are remapped BY NAME (classes.SIM_MAP): the simulator's id order is not ours.
- PNG frames are re-encoded as JPEG (build_dataset.py expects .jpg).
- Group = robot pose on a coarse grid (--cell metres, --yaw-step degrees), shared by all recordings:
  frames taken from nearly the same viewpoint, in any recording, land in the same split. Recordings made
  with the same seed revisit the same viewpoints, so a per-recording or per-image split would leak.
  Frames without any box have no pose in meta.csv and are their own group.

Output (default data/interim/gazebo): images/, labels/, index.jsonl
Then: python build_dataset.py --sources ../../data/interim/gazebo --name gazebo_v1
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

import yaml
from PIL import Image

import common
from classes import CLASSES, SIM_MAP, class_id


def pose_group(row: dict, cell: float, yaw_step: float) -> str:
    gx = round(float(row["robot_x"]) / cell)
    gy = round(float(row["robot_y"]) / cell)
    gyaw = round(float(row["robot_yaw_deg"]) / yaw_step) % round(360 / yaw_step)
    return f"pose_{gx}_{gy}_{gyaw}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, default=common.DATA_DIR / "raw" / "gazebo")
    ap.add_argument("--out", type=Path, default=common.DATA_DIR / "interim" / "gazebo")
    ap.add_argument("--recordings", nargs="*", help="folder names under --src (default: every folder with a data.yaml)")
    ap.add_argument("--cell", type=float, default=0.15, help="pose grid size in metres for grouping")
    ap.add_argument("--yaw-step", type=float, default=15, help="heading bucket in degrees for grouping")
    ap.add_argument("--group-prefix", default="",
                    help="prefix for every group id, so this output never shares groups with another source")
    ap.add_argument("--quality", type=int, default=95, help="JPEG quality")
    args = ap.parse_args()

    if args.out.exists() and any(args.out.iterdir()):
        sys.exit(f"{args.out} is not empty: delete it or pick another --out")
    recs = args.recordings or sorted(p.name for p in args.src.iterdir() if (p / "data.yaml").exists())
    if not recs:
        sys.exit(f"no recording folder (with data.yaml) under {args.src}")
    (args.out / "images").mkdir(parents=True, exist_ok=True)
    (args.out / "labels").mkdir(parents=True, exist_ok=True)

    records, stats = [], Counter()
    for rec in recs:
        d = args.src / rec
        names = yaml.safe_load((d / "data.yaml").read_text(encoding="utf-8"))["names"]
        names = [names[k] for k in sorted(names)] if isinstance(names, dict) else list(names)
        unknown = [n for n in names if n not in SIM_MAP]
        if unknown:
            sys.exit(f"{rec}: class names not in classes.SIM_MAP: {unknown}")
        remap = {i: class_id(SIM_MAP[n]) for i, n in enumerate(names)}

        groups: dict[str, str] = {}
        with (d / "meta.csv").open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                groups.setdefault(row["image"], pose_group(row, args.cell, args.yaw_step))

        for img in sorted((d / "images").glob("*.png")):
            src_lab = d / "labels" / f"{img.stem}.txt"
            if not src_lab.exists():
                stats["skipped_no_label_file"] += 1
                continue
            lines, counts = [], Counter()
            for line in src_lab.read_text().splitlines():
                parts = line.split()
                if not parts:
                    continue
                cid = remap[int(parts[0])]
                lines.append(" ".join([str(cid)] + parts[1:5]))
                counts[CLASSES[cid]] += 1
            if lines and img.stem not in groups:
                stats["boxes_without_meta_row"] += 1
            stem = f"{rec}_{img.stem}"
            with Image.open(img) as im:
                im.convert("RGB").save(args.out / "images" / f"{stem}.jpg", "JPEG", quality=args.quality)
            (args.out / "labels" / f"{stem}.txt").write_text("".join(l + "\n" for l in lines))
            records.append({"stem": stem, "group": args.group_prefix + groups.get(img.stem, f"nobox_{stem}"),
                            "source": args.out.name,
                            "recording": rec, "counts": dict(counts)})
            stats[f"images_{rec}"] += 1
            stats["boxes"] += sum(counts.values())
            stats["empty_frames"] += not lines

    common.write_index(args.out, records)
    total = Counter()
    for r in records:
        total.update(r["counts"])
    print(f"Gazebo -> {args.out}  ({len(records)} frames, {len({r['group'] for r in records})} groups)")
    for k, v in sorted(stats.items()):
        print(f"  {k:28s} {v}")
    for c in CLASSES:
        print(f"  boxes {c:20s} {total.get(c, 0)}")


if __name__ == "__main__":
    main()
