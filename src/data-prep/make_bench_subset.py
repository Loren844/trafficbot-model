#!/usr/bin/env python3
"""Build a small, frozen, committable benchmark set with about N instances per class.

Temporary: it draws from a Gazebo dataset (own renders, no licence issue) until the real photo test set
exists. Images come from the test split first; classes that the test split cannot fill are topped up
from the val split, restricted to the same sources as the test split (val is only used for early
stopping, never trained on). Every image keeps its original split in manifest.json.

Writes data/bench/<name>/{images,labels}, data.yaml, labels.txt and manifest.json (sha256 of every file).
data/bench/ is excluded from the data/* ignore rule, so the folder can be committed.
Refuses to overwrite an existing folder.

Example (from src/data-prep):
    python make_bench_subset.py --dataset ../../data/processed/gazebo_v2_lights --name gazebo_100 \
        --per-class 100 --negatives 50 --seed 0
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def read_names(dataset: Path) -> list[str]:
    return [l.strip() for l in (dataset / "labels.txt").read_text().splitlines() if l.strip()]


def boxes(label: Path) -> list[int]:
    return [int(l.split()[0]) for l in label.read_text().splitlines() if l.strip()]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_of(stem: str) -> str:
    return stem.rsplit("_", 1)[0]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dataset", type=Path, required=True, help="data/processed/<version> folder")
    p.add_argument("--name", required=True, help="output folder name under data/bench/")
    p.add_argument("--per-class", type=int, default=100, help="target instances (boxes) per class")
    p.add_argument("--negatives", type=int, default=50, help="images without any box to add")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    out = ROOT / "data" / "bench" / a.name
    if out.exists():
        raise SystemExit(f"{out} exists: use a new --name")
    names = read_names(a.dataset)
    rng = random.Random(a.seed)

    def pool(split: str, sources: set[str] | None = None) -> list[tuple[str, Path, list[int]]]:
        items = []
        for lab in sorted((a.dataset / "labels" / split).glob("*.txt")):
            if sources is None or source_of(lab.stem) in sources:
                items.append((split, lab, boxes(lab)))
        rng.shuffle(items)
        return items

    test = pool("test")
    test_sources = {source_of(lab.stem) for _, lab, _ in test}
    val = pool("val", test_sources)

    counts: Counter[int] = Counter()
    chosen: list[tuple[str, Path, list[int]]] = []

    # Greedy: always add the image that pushes the fewest boxes past the target, then the one that fills
    # the most missing boxes, test split before val. Signs that the sim always shows together (no_entry
    # with no_turn_right, stop with no_turn_left) are thus taken as pairs before single-sign frames.
    rest = [it for it in test + val if it[2]]
    while True:
        def score(it):
            over = sum(1 for c in it[2] if counts[c] >= a.per_class)
            fill = sum(1 for c in it[2] if counts[c] < a.per_class)
            return (over, -fill, it[0] != "test")
        useful = [it for it in rest if any(counts[c] < a.per_class for c in it[2])]
        if not useful:
            break
        best = min(useful, key=score)
        rest.remove(best)
        chosen.append(best)
        counts.update(best[2])

    negatives = [it for it in test if not it[2]][: a.negatives]
    chosen += negatives

    (out / "images").mkdir(parents=True)
    (out / "labels").mkdir()
    files = {}
    for split, lab, bx in sorted(chosen, key=lambda it: it[1].stem):
        img = a.dataset / "images" / split / f"{lab.stem}.jpg"
        for src, dst in ((img, out / "images" / img.name), (lab, out / "labels" / lab.name)):
            shutil.copy2(src, dst)
        files[img.name] = {"split": split, "classes": dict(Counter(names[c] for c in bx)),
                           "sha256_image": sha256(out / "images" / img.name),
                           "sha256_label": sha256(out / "labels" / lab.name)}

    (out / "labels.txt").write_text("\n".join(names) + "\n")
    yaml_names = "\n".join(f"  {i}: {n}" for i, n in enumerate(names))
    (out / "data.yaml").write_text(
        "# Benchmark subset, see manifest.json. Paths are relative to this file.\n"
        f"path: .\nval: images\ntest: images\nnames:\n{yaml_names}\n")
    manifest = {
        "name": a.name,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_dataset": a.dataset.resolve().name,
        "seed": a.seed,
        "per_class_target": a.per_class,
        "images": len(chosen),
        "negatives": len(negatives),
        "instances": {names[c]: counts[c] for c in range(len(names))},
        "images_per_split": dict(Counter(s for s, _, _ in chosen)),
        "files": files,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(json.dumps({k: v for k, v in manifest.items() if k != "files"}, indent=1))


if __name__ == "__main__":
    main()
