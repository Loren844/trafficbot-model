#!/usr/bin/env python3
"""Synthetic training images: the printed paper traffic lights pasted onto MTSD street crops.

Why: the detector finds lights but mixes up red and green on the printed lights; the Gazebo data has a single
simulated light. Here each image is a random crop of an MTSD photo with 1-2 printed lights pasted in.

- Lights are drawn like the print files in data/signs/: black box, yellow border, one lit lamp and one dark one.
  Careful, the file names say which lamp is OFF: feu_vert_eteint_1.svg is the RED light (top lamp lit),
  feu_rouge_eteint_1.svg the GREEN light (bottom lamp lit). Labels follow the lit lamp.
- Paper look: optional white sheet margin, duller ink, paper grain, tinted lighting, shadow gradient,
  glare, blur, random size, tilt and perspective.
- Backgrounds: MTSD crops chosen with make_crops.py rules (a crop that cuts one of our 4 signs too much or
  touches an "ambiguous" one is rejected), so the signs inside keep their labels. MTSD does not label traffic
  lights, so a crop where the COCO model sees a traffic light is rejected: a real, unlabelled light would
  otherwise be taught as background.
- Group = MTSD image id, so build_dataset.py keeps all crops of one photo in one split.

Output (default data/interim/light_paste): images/, labels/, index.jsonl, paste.json
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

import common
from classes import CLASSES, class_id
from convert_mtsd import scan
from make_crops import load, window_labels

RED, GREEN = class_id("red_light"), class_id("green_light")
# Print colours (data/signs/*.svg): box, border, lit / off lamp per colour.
BOX, BORDER = (27, 27, 27), (245, 201, 25)
LAMP = {"red": {"on": (237, 36, 21), "off": (74, 27, 23)}, "green": {"on": (115, 209, 34), "off": (38, 59, 25)}}


def jitter(rgb, rng, amount=18):
    return tuple(int(min(255, max(0, c + rng.uniform(-amount, amount)))) for c in rgb)


def draw_light(lit: str, rng: random.Random) -> tuple[np.ndarray, np.ndarray]:
    """RGBA print of one light (optionally on a white sheet) and the 4 corners of the light box in it."""
    w, h = 200, 312
    margin = int(rng.uniform(0.05, 0.35) * w) if rng.random() < 0.6 else 0
    W, H = w + 2 * margin, h + 2 * margin
    paper = jitter((240, 238, 232), rng, 10)
    img = np.zeros((H, W, 4), np.uint8)
    img[..., :3] = paper
    img[..., 3] = 255
    x0, y0 = margin, margin
    cv2.rectangle(img, (x0, y0), (x0 + w - 1, y0 + h - 1), (*jitter(BOX, rng), 255), -1)
    cv2.rectangle(img, (x0 + 3, y0 + 3), (x0 + w - 4, y0 + h - 4), (*jitter(BORDER, rng), 255), 4)
    for colour, cy in (("red", 101), ("green", 210)):
        state = "on" if colour == lit else "off"
        cv2.circle(img, (x0 + 100, y0 + cy), 45, (*jitter(LAMP[colour][state], rng), 255), -1, cv2.LINE_AA)
    # Matte paper: duller ink, grain.
    rgb = img[..., :3].astype(np.float32)
    grey = rgb.mean(axis=2, keepdims=True)
    rgb = grey + (rgb - grey) * rng.uniform(0.65, 1.0)
    rgb += np.random.default_rng(rng.randrange(1 << 30)).normal(0, rng.uniform(1, 6), rgb.shape)
    img[..., :3] = np.clip(rgb, 0, 255).astype(np.uint8)
    corners = np.float32([[x0, y0], [x0 + w, y0], [x0 + w, y0 + h], [x0, y0 + h]])
    return img, corners


def place_light(canvas: np.ndarray, lit: str, avoid: list, rng: random.Random, args) -> list | None:
    """Warp a printed light into the canvas (RGB uint8, in place). Returns its pixel box or None."""
    H, W = canvas.shape[:2]
    sheet, light = draw_light(lit, rng)
    sh, sw = sheet.shape[:2]
    for _ in range(args.tries):
        box_h = rng.uniform(args.size_min, args.size_max) * H  # height of the light box in the canvas
        s = box_h / 312
        cx, cy = rng.uniform(0.1, 0.9) * W, rng.uniform(0.1, 0.9) * H
        ang = math.radians(rng.uniform(-args.max_tilt, args.max_tilt))
        src = np.float32([[0, 0], [sw, 0], [sw, sh], [0, sh]])
        dst = []
        for x, y in src:
            x, y = (x - sw / 2) * s, (y - sh / 2) * s
            x, y = x * math.cos(ang) - y * math.sin(ang), x * math.sin(ang) + y * math.cos(ang)
            j = args.perspective * box_h
            dst.append([cx + x + rng.uniform(-j, j), cy + y + rng.uniform(-j, j)])
        M = cv2.getPerspectiveTransform(src, np.float32(dst))
        pts = cv2.perspectiveTransform(light[None], M)[0]
        bx0, by0 = pts.min(0)
        bx1, by1 = pts.max(0)
        if bx0 < 1 or by0 < 1 or bx1 > W - 1 or by1 > H - 1 or min(bx1 - bx0, by1 - by0) < args.min_px:
            continue
        pad = 0.1 * (bx1 - bx0)
        if any(not (bx1 + pad < a[0] or a[2] < bx0 - pad or by1 + pad < a[1] or a[3] < by0 - pad) for a in avoid):
            continue
        warped = cv2.warpPerspective(sheet, M, (W, H), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0))
        rgb = warped[..., :3].astype(np.float32)
        alpha = warped[..., 3:4].astype(np.float32) / 255
        # Room lighting on the paper: brightness, tint, a shadow gradient, sometimes glare.
        rgb *= rng.uniform(0.45, 1.15) * np.float32([rng.uniform(0.85, 1.15) for _ in range(3)])
        gx, gy = np.meshgrid(np.linspace(-1, 1, W), np.linspace(-1, 1, H))
        a = rng.uniform(0, 2 * math.pi)
        rgb *= (1 - rng.uniform(0, 0.4) * (0.5 + 0.5 * (np.cos(a) * gx + np.sin(a) * gy)))[..., None]
        if rng.random() < 0.3:
            gcx, gcy = rng.uniform(bx0, bx1), rng.uniform(by0, by1)
            r = rng.uniform(0.2, 0.6) * (bx1 - bx0)
            glare = np.exp(-(((np.arange(W) - gcx) ** 2)[None] + ((np.arange(H) - gcy) ** 2)[:, None]) / (2 * r * r))
            rgb += (rng.uniform(40, 120) * glare)[..., None]
        if rng.random() < 0.5:
            k = rng.choice([3, 5])
            rgb = cv2.GaussianBlur(rgb, (k, k), 0)
            alpha = cv2.GaussianBlur(alpha, (k, k), 0)[..., None]
        out = canvas.astype(np.float32) * (1 - alpha) + np.clip(rgb, 0, 255) * alpha
        canvas[:] = np.clip(out, 0, 255).astype(np.uint8)
        return [float(bx0), float(by0), float(bx1), float(by1)]
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, default=common.DATA_DIR / "raw" / "mtsd")
    ap.add_argument("--out", type=Path, default=common.DATA_DIR / "interim" / "light_paste")
    ap.add_argument("--count", type=int, default=2000, help="images to write")
    ap.add_argument("--sign-share", type=float, default=0.5,
                    help="share of crops centred on one of our signs when the photo has one (it keeps its label)")
    ap.add_argument("--two-lights", type=float, default=0.4, help="share of images with 2 lights")
    ap.add_argument("--min-window", type=float, default=300, help="min crop side in original pixels")
    ap.add_argument("--out-size", type=int, default=640, help="downscale crops above this side")
    ap.add_argument("--size-min", type=float, default=0.12, help="min light-box height / image height")
    ap.add_argument("--size-max", type=float, default=0.6, help="max light-box height / image height")
    ap.add_argument("--max-tilt", type=float, default=12, help="max in-plane rotation (deg)")
    ap.add_argument("--perspective", type=float, default=0.12, help="corner jitter / light height")
    ap.add_argument("--min-px", type=float, default=12, help="min light-box side in output pixels")
    ap.add_argument("--min-visible", type=float, default=0.6)
    ap.add_argument("--exclude-variants", nargs="*", default=["regulatory--stop--g2"],
                    help="MTSD sign variants treated like ambiguous boxes (as in make_crops.py)")
    ap.add_argument("--coco-model", default=str(common.REPO_ROOT / "weights" / "yolo11n.pt"),
                    help="COCO detector used to reject crops with a real traffic light")
    ap.add_argument("--coco-conf", type=float, default=0.2)
    ap.add_argument("--tries", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if args.out.exists() and any(args.out.iterdir()):
        sys.exit(f"{args.out} is not empty: delete it or pick another --out")
    from ultralytics import YOLO

    coco = YOLO(args.coco_model)
    rng = random.Random(args.seed)
    np.random.seed(args.seed)

    pool = []
    for jf, img, d, _partial, _group in scan(args.src, include_partial=False):
        if not d.get("ispano") and d.get("width") and d.get("height"):
            pool.append((jf, img, d))
    rng.shuffle(pool)
    print(f"{len(pool)} MTSD photos available as backgrounds", flush=True)

    for sub in ("images", "labels"):
        (args.out / sub).mkdir(parents=True, exist_ok=True)
    stats, lights, signs, records, used = Counter(), Counter(), Counter(), [], set()
    k = 0
    while len(records) < args.count and k < len(pool):
        # Candidates in batches, filtered by the COCO model for real traffic lights.
        batch = []
        while len(batch) < 32 and k < len(pool):
            jf, img_path, d = pool[k]
            k += 1
            loaded = load(jf, img_path, d, set(args.exclude_variants))
            if loaded is None:
                stats["skipped_size_mismatch"] += 1
                continue
            targets, ambiguous, _others, W, H = loaded
            if min(W, H) < args.min_window:
                continue
            anchor = rng.choice(targets)[2] if targets and rng.random() < args.sign_share else None
            for _ in range(args.tries):
                S = math.exp(rng.uniform(math.log(args.min_window), math.log(min(W, H))))
                if anchor is not None:  # keep one of our signs fully in the crop
                    S = min(max(S, 2.5 * max(anchor[2] - anchor[0], anchor[3] - anchor[1])), min(W, H))
                    x0 = rng.uniform(max(0, anchor[2] - S), max(0, min(anchor[0], W - S)))
                    y0 = rng.uniform(max(0, anchor[3] - S), max(0, min(anchor[1], H - S)))
                else:
                    x0, y0 = rng.uniform(0, W - S), rng.uniform(0, H - S)
                win = (x0, y0, x0 + S, y0 + S)
                res = window_labels(win, targets, ambiguous, args.min_visible)
                if res is not None:
                    break
            else:
                stats["no_clean_window"] += 1
                continue
            with Image.open(img_path) as im:
                crop = im.convert("RGB").crop(tuple(round(v) for v in win))
            side = min(crop.width, args.out_size)
            crop = crop.resize((side, side), Image.LANCZOS)
            batch.append((jf.stem, np.asarray(crop).copy(), res[0]))
        if not batch:
            break
        preds = coco.predict([b[1][..., ::-1] for b in batch], classes=[9], conf=args.coco_conf, imgsz=640,
                             verbose=False)
        for (stem, canvas, lines), p in zip(batch, preds):
            if len(p.boxes):
                stats["rejected_real_traffic_light"] += 1
                continue
            if len(records) >= args.count:
                break
            S = canvas.shape[0]
            avoid = []
            for line in lines:
                _, cx, cy, bw, bh = map(float, line.split())
                avoid.append([(cx - bw / 2) * S, (cy - bh / 2) * S, (cx + bw / 2) * S, (cy + bh / 2) * S])
            out_lines = list(lines)
            n = 2 if rng.random() < args.two_lights else 1
            for _ in range(n):
                lit = "red" if lights["red_light"] <= lights["green_light"] else "green"
                box = place_light(canvas, lit, avoid, rng, args)
                if box is None:
                    stats["failed_placement"] += 1
                    continue
                avoid.append(box)
                name = f"{lit}_light"
                lights[name] += 1
                out_lines.append(common.yolo_line(class_id(name), *box, S, S))
            if len(out_lines) == len(lines):
                continue
            for line in lines:
                signs[CLASSES[int(line.split()[0])]] += 1
            name = f"paste_{len(records):05d}"
            Image.fromarray(canvas).save(args.out / "images" / f"{name}.jpg", "JPEG", quality=92)
            (args.out / "labels" / f"{name}.txt").write_text("".join(l + "\n" for l in out_lines if l))
            counts = Counter(CLASSES[int(l.split()[0])] for l in out_lines if l)
            records.append({"stem": name, "group": stem, "source": args.out.name, "counts": dict(counts)})
            used.add(stem)
        print(f"  {len(records)}/{args.count} images", flush=True)

    common.write_index(args.out, records)
    params = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    (args.out / "paste.json").write_text(json.dumps(
        {"params": params, "stats": dict(stats), "lights": dict(lights), "signs_kept": dict(signs),
         "mtsd_photos_used": len(used)}, indent=2))
    print(f"light paste -> {args.out}  ({len(records)} images from {len(used)} MTSD photos)")
    for key, v in sorted({**stats, **lights}.items()):
        print(f"  {key:28s} {v}")
    print("  signs kept with their labels: " + ", ".join(f"{c}={signs[c]}" for c in CLASSES[:4]))


if __name__ == "__main__":
    main()
