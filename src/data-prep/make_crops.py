#!/usr/bin/env python3
"""Cut zoomed square crops around the MTSD sign boxes, for detector pretraining at 320 px input.

Why: in full MTSD street images most target signs end up under 8 px once the image is resized to 320
(see stats.py). The robot sees its signs from 40 cm, where they fill a large part of the frame. Each crop
here is a square window chosen so that the anchor sign's longer side fills --fill-min..--fill-max of the
window (default 15-50 %), with a random position, cut from the full-resolution original.

Rules:
- Labels: every target sign (classes.py MTSD_RULES) visible in the window. A window that cuts a target
  sign with less than --min-visible of its area inside is rejected (a half sign would be neither a
  clean positive nor a clean background); above that, the box is clipped to the window.
- A window touching a target box marked "ambiguous", or of an excluded design variant, is rejected
  (unsure label, or a sign that must be neither a positive nor a background). By default the Japanese
  inverted-triangle stop sign (regulatory--stop--g2) is excluded: nothing like the octagon on the circuit.
- Anchors: non-ambiguous, non-dummy target boxes whose shorter side is >= --min-box px. The window
  is never smaller than --min-window px, so a crop is upscaled at most 320/min-window at 320 input.
- Class balance: by default each anchor gets ceil(--target-per-class / boxes of its class) crops
  (between 1 and --max-crops-per-box), at different scales and positions.
- Hard negatives: crops of the same scale centred on other (non-target) signs, with no target sign
  in the window, --negatives-ratio x the number of positive crops. They teach "a sign, but not ours".
- Crops are saved at their native size, downscaled to --out-size if larger (no upscaling).
- Group = source image id, so build_dataset.py keeps every crop of one photo in a single split.

Output (default data/interim/mtsd_crops): images/, labels/, index.jsonl, variants.json, crops.json
Then: python build_dataset.py --sources ../../data/interim/mtsd_crops --name v3
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path

import common
from classes import CLASSES, class_id
from convert_mtsd import classify, scan

SIGN_CLASSES = CLASSES[:4]


def inter(a, b):
    """Intersection area of two (x0, y0, x1, y1) boxes."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return max(w, 0.0) * max(h, 0.0)


def area(b):
    return (b[2] - b[0]) * (b[3] - b[1])


def sample_window(anchor, W, H, args, rng):
    """Random square window containing the anchor box, with the box filling fill_min..fill_max of it."""
    bw, bh = anchor[2] - anchor[0], anchor[3] - anchor[1]
    long_side = max(bw, bh)
    s_max = min(W, H, long_side / args.fill_min)
    s_min = max(long_side / args.fill_max, args.min_window, long_side)
    if s_min > s_max:
        # Sign too large for the image at fill_max (very close-up photos): take the largest square.
        if long_side > min(W, H):
            return None
        s_min = s_max
    # Log-uniform side: as many close-ups as distant views.
    S = math.exp(rng.uniform(math.log(s_min), math.log(s_max)))
    x_lo, x_hi = max(0.0, anchor[2] - S), min(anchor[0], W - S)
    y_lo, y_hi = max(0.0, anchor[3] - S), min(anchor[1], H - S)
    if x_lo > x_hi or y_lo > y_hi:
        return None
    x0, y0 = rng.uniform(x_lo, x_hi), rng.uniform(y_lo, y_hi)
    return (x0, y0, x0 + S, y0 + S)


def window_labels(win, targets, ambiguous, min_visible):
    """YOLO lines for the window, or None if the window cuts a target sign badly or touches an unsure one."""
    if any(inter(win, a) > 0 for a in ambiguous):
        return None
    S = win[2] - win[0]
    lines, kept = [], []
    for cls, label, b in targets:
        a = inter(win, b)
        if a <= 0:
            continue
        if a / area(b) < min_visible:
            return None
        line = common.yolo_line(class_id(cls), b[0] - win[0], b[1] - win[1], b[2] - win[0], b[3] - win[1], S, S)
        if line:
            lines.append(line)
            kept.append((cls, label))
    return lines, kept


def load(jf: Path, img: Path, d: dict, excluded: set[str]):
    """Boxes scaled to the real image size: (targets, ambiguous, other_signs, W, H) or None."""
    from PIL import Image

    with Image.open(img) as im:
        W, H = im.size
    aw, ah = d["width"], d["height"]
    if abs(W / H - aw / ah) > 0.01 * (aw / ah):
        return None
    sx, sy = W / aw, H / ah
    targets, ambiguous, others = [], [], []
    for o in d["objects"]:
        bb = o["bbox"]
        b = (bb["xmin"] * sx, bb["ymin"] * sy, bb["xmax"] * sx, bb["ymax"] * sy)
        if b[2] - b[0] < 1 or b[3] - b[1] < 1:
            continue
        props = o.get("properties", {})
        cls = classify(o.get("label", ""))
        if cls is None:
            others.append(b)
        elif props.get("ambiguous") or o["label"] in excluded:
            ambiguous.append(b)
        elif not props.get("dummy"):
            targets.append((cls, o["label"], b))
    return targets, ambiguous, others, W, H


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, default=common.DATA_DIR / "raw" / "mtsd")
    ap.add_argument("--out", type=Path, default=common.DATA_DIR / "interim" / "mtsd_crops")
    ap.add_argument("--fill-min", type=float, default=0.15, help="min share of the window taken by the anchor sign")
    ap.add_argument("--fill-max", type=float, default=0.50, help="max share of the window taken by the anchor sign")
    ap.add_argument("--min-box", type=float, default=24, help="min shorter side (px, original image) of an anchor sign")
    ap.add_argument("--min-window", type=float, default=160, help="min window side in original pixels")
    ap.add_argument("--min-visible", type=float, default=0.6, help="min visible area share for a cut target sign")
    ap.add_argument("--target-per-class", type=int, default=1200, help="positive crops aimed at per class")
    ap.add_argument("--crops-per-box", type=int, default=0, help="fixed crops per anchor (0 = balance per class)")
    ap.add_argument("--max-crops-per-box", type=int, default=6)
    ap.add_argument("--negatives-ratio", type=float, default=0.2, help="hard-negative crops / positive crops")
    ap.add_argument("--out-size", type=int, default=640, help="downscale crops above this side (no upscaling)")
    ap.add_argument("--exclude-variants", nargs="*", default=["regulatory--stop--g2"],
                    help="MTSD target labels kept out of the crops entirely (default: the Japanese triangle stop)")
    ap.add_argument("--tries", type=int, default=20, help="window draws per crop before giving up")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=0, help="use at most N source images (quick test)")
    args = ap.parse_args()

    if not args.src.is_dir():
        sys.exit(f"source folder not found: {args.src}")
    if not 0 < args.fill_min < args.fill_max <= 1:
        sys.exit("need 0 < --fill-min < --fill-max <= 1")
    if args.out.exists() and any(args.out.iterdir()):
        sys.exit(f"{args.out} is not empty: delete it or pick another --out")

    from PIL import Image

    rng = random.Random(args.seed)
    stats: Counter = Counter()
    sources = []  # (stem, img, targets, ambiguous, others, W, H)
    for jf, img, d, partial, group in scan(args.src, include_partial=False):
        stats["json_seen"] += 1
        if d.get("ispano") or not d.get("width") or not d.get("height"):
            stats["skipped_pano_or_no_size"] += 1
            continue
        if not any(classify(o.get("label", "")) for o in d["objects"]) and rng.random() > 0.25:
            # Hard negatives only need a sample of the sign-only images (speed).
            stats["skipped_neg_pool_sampling"] += 1
            continue
        loaded = load(jf, img, d, set(args.exclude_variants))
        if loaded is None:
            stats["skipped_size_mismatch"] += 1
            continue
        sources.append((jf.stem, img, *loaded))
        if args.limit and len(sources) >= args.limit:
            break
    sources.sort(key=lambda s: s[0])

    # Anchors and crops per anchor (class balance).
    anchors = []
    for si, (stem, _img, targets, _amb, _oth, _W, _H) in enumerate(sources):
        for cls, label, b in targets:
            if min(b[2] - b[0], b[3] - b[1]) < args.min_box:
                stats["anchor_too_small"] += 1
            else:
                anchors.append((si, cls, label, b))
    per_class = Counter(a[1] for a in anchors)
    if args.crops_per_box:
        n_crops = dict.fromkeys(SIGN_CLASSES, args.crops_per_box)
    else:
        n_crops = {c: max(1, min(args.max_crops_per_box, math.ceil(args.target_per_class / per_class[c])))
                   if per_class[c] else 0 for c in SIGN_CLASSES}

    jobs: dict[int, list] = {}  # source index -> [("pos"|"neg", anchor box)]
    for si, cls, _label, b in anchors:
        jobs.setdefault(si, []).extend(("pos", b) for _ in range(n_crops[cls]))
    n_pos_planned = sum(len(v) for v in jobs.values())
    neg_pool = [(si, b) for si, s in enumerate(sources) for b in s[4]
                if min(b[2] - b[0], b[3] - b[1]) >= args.min_box]
    for si, b in rng.sample(neg_pool, min(len(neg_pool), int(args.negatives_ratio * n_pos_planned))):
        jobs.setdefault(si, []).append(("neg", b))

    for sub in ("images", "labels"):
        (args.out / sub).mkdir(parents=True, exist_ok=True)
    records, variants, fills = [], Counter(), []
    for si in sorted(jobs):
        stem, img_path, targets, ambiguous, _others, W, H = sources[si]
        with Image.open(img_path) as im:
            im = im.convert("RGB")
            k = 0
            for kind, anchor in jobs[si]:
                for _ in range(args.tries):
                    win = sample_window(anchor, W, H, args, rng)
                    if win is None:
                        continue
                    res = window_labels(win, targets, ambiguous, args.min_visible)
                    if res is None or (kind == "neg" and res[0]):
                        continue
                    break
                else:
                    stats[f"failed_{kind}"] += 1
                    continue
                lines, kept = res
                box = tuple(round(v) for v in win)
                crop = im.crop(box)
                if crop.width > args.out_size:
                    crop = crop.resize((args.out_size, args.out_size), Image.LANCZOS)
                name = f"{stem}_c{k:02d}"
                k += 1
                crop.save(args.out / "images" / f"{name}.jpg", "JPEG", quality=92)
                (args.out / "labels" / f"{name}.txt").write_text("".join(line + "\n" for line in lines))
                variants.update(label for _cls, label in kept)
                counts = Counter(cls for cls, _label in kept)
                records.append({"stem": name, "group": stem, "source": "mtsd_crops", "counts": dict(counts),
                                "kind": kind, "window": list(box)})
                stats[f"written_{kind}"] += 1
                fills.append(max(anchor[2] - anchor[0], anchor[3] - anchor[1]) / (win[2] - win[0]))

    common.write_index(args.out, records)
    (args.out / "variants.json").write_text(json.dumps(dict(sorted(variants.items())), indent=2))
    params = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    (args.out / "crops.json").write_text(json.dumps(
        {"params": params, "anchors_per_class": dict(per_class), "crops_per_anchor": n_crops,
         "stats": dict(stats)}, indent=2))

    print(f"MTSD crops -> {args.out}  ({len(records)} crops from {len(jobs)} images)")
    for key, v in sorted(stats.items()):
        print(f"  {key:28s} {v}")
    print("  anchors / crops per anchor: " + ", ".join(f"{c}={per_class[c]}x{n_crops[c]}" for c in SIGN_CLASSES))
    total = Counter()
    for r in records:
        total.update(r["counts"])
    for c in SIGN_CLASSES:
        print(f"  boxes {c:20s} {total.get(c, 0)}")
    if fills:
        fills.sort()
        print(f"  anchor fill of window: p5 {fills[len(fills) // 20]:.2f}  median {fills[len(fills) // 2]:.2f}"
              f"  p95 {fills[len(fills) * 19 // 20]:.2f}")


if __name__ == "__main__":
    main()
