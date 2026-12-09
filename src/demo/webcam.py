"""Live webcam demo of the detector: boxes, class, confidence, FPS and latency.

Preprocessing is the one the exported model will see on the robot: letterbox the frame to a
square imgsz x imgsz (aspect kept, gray 114 padding), BGR -> RGB, scale to [0, 1], NCHW float32.
Ultralytics' own predict() pads a .pt model to a rectangle (e.g. 320x256 for a 4:3 frame) instead,
so the letterbox is done here and the tensor is fed directly to the model.

Run from the repo root:
    python src/demo/webcam.py                          # asks which model to use, camera 0
    python src/demo/webcam.py --list-models            # local runs + Colab runs (Google Drive)
    python src/demo/webcam.py --model colab            # number, name or unique part of a name
    python src/demo/webcam.py --imgsz 640              # local 640 run
    python src/demo/webcam.py --weights path/to/best.pt --conf 0.4 --device 0
    python src/demo/webcam.py --source pi              # Pi camera of the bench Pi, streamed over SSH
    python src/demo/webcam.py --source picam           # Pi camera, when the script runs on the Pi
Models are found in runs/train/<stage>/<run>/weights/best.pt (local) and in the Colab runs folder synced by
Google Drive (default G:\\My Drive\\trafficbot\\runs, or --colab-dir / TRAFFICBOT_COLAB_RUNS), plus any .onnx.
The input size of each model is read from its run's args.yaml.
Camera effects (shake, brightness, contrast, saturation, blur, noise...) are set with the sliders of the
"Camera effects" window, or from the command line: --fx "shake=8,brightness=-40" (see camera_fx.py).
They are applied to the frame before preprocessing, so the model sees the degraded image.
Keys: q / Esc quit, s save a screenshot, + / - change the confidence threshold,
r reset the effects, p print the current effects as an --fx string,
m switch to the next model, 1-9 switch to that model of the list, l rescan the model folders
(new runs, e.g. a Colab run that just synced, appear without restarting).
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

import camera_fx
import models
import picam

REPO = Path(__file__).resolve().parents[2]

# BGR colors: red-ish for prohibitions and the red light, blue for turn bans, green for the green light.
CLASS_COLORS = {
    "stop": (40, 40, 220),
    "no_entry": (60, 60, 255),
    "no_turn_right": (220, 120, 30),
    "no_turn_left": (240, 170, 60),
    "red_light": (0, 0, 255),
    "green_light": (60, 200, 60),
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=None,
                   help="model to start with: its number in --list-models, its name, or a unique part of it "
                        "(e.g. 'colab', 'yolo11n_640'). Without it, a menu asks (or local 320 if not interactive)")
    p.add_argument("--list-models", action="store_true", help="list the models found and exit")
    p.add_argument("--colab-dir", type=Path, default=None,
                   help=f"Colab runs folder synced by Google Drive (default {models.COLAB_RUNS})")
    p.add_argument("--weights", type=Path, default=None, help="any weights file (.pt or .onnx), instead of --model")
    p.add_argument("--imgsz", type=int, default=None,
                   help="force the square input size. Default: the size the model was trained at (320 if unknown). "
                        "Without --model/--weights, picks the local run trained at this size")
    p.add_argument("--conf", type=float, default=0.25, help="confidence threshold (default 0.25)")
    p.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold (default 0.45)")
    p.add_argument("--device", default="cpu", help="'cpu' (default, like the robot) or a CUDA index such as 0")
    p.add_argument("--source", default="0",
                   help="camera index, a video/image file, 'pi' (bench Pi camera over SSH, "
                        f"{picam.DEFAULT_PI}), 'ssh://user@host' (another Pi), or 'picam' (Pi camera, "
                        "when running on the Pi). Default 0")
    p.add_argument("--width", type=int, default=640, help="requested camera width (default 640)")
    p.add_argument("--height", type=int, default=480, help="requested camera height (default 480)")
    p.add_argument("--fx", default="", help="initial camera effects, e.g. 'shake=8,brightness=-40,noise=10'. "
                   "Names: " + ", ".join(f"{s.name} [{s.lo}..{s.hi}]" for s in camera_fx.SETTINGS))
    p.add_argument("--no-fx-panel", action="store_true", help="do not open the effects sliders window")
    p.add_argument("--no-show",action="store_true", help="no window (headless check); prints stats instead")
    p.add_argument("--max-frames", type=int, default=0, help="stop after N frames (0 = run until quit)")
    return p.parse_args()


def letterbox(frame: np.ndarray, size: int) -> tuple[np.ndarray, float, int, int]:
    """Resize keeping aspect so the long side is `size`, pad to size x size. Returns image, scale, pad x, pad y."""
    h, w = frame.shape[:2]
    r = min(size / h, size / w)
    nw, nh = round(w * r), round(h * r)
    resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR) if (nw, nh) != (w, h) else frame
    px, py = (size - nw) // 2, (size - nh) // 2
    out = np.full((size, size, 3), 114, dtype=np.uint8)
    out[py:py + nh, px:px + nw] = resized
    return out, r, px, py


def to_tensor(img_bgr: np.ndarray) -> torch.Tensor:
    rgb = np.ascontiguousarray(img_bgr[:, :, ::-1].transpose(2, 0, 1))  # BGR HWC -> RGB CHW
    return torch.from_numpy(rgb).float().div_(255.0).unsqueeze(0)


def open_source(src: str, width: int, height: int):
    if picam.is_pi_source(src):
        return picam.open_pi_source(src, width, height)
    if src.isdigit():
        idx = int(src)
        # DirectShow opens much faster than MSMF on Windows.
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW) if sys.platform == "win32" else cv2.VideoCapture(idx)
    else:
        return cv2.VideoCapture(src)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap


def draw(frame, boxes, names, conf_thr, stats_line):
    for x1, y1, x2, y2, conf, cls in boxes:
        if conf < conf_thr:
            continue
        name = names[int(cls)]
        color = CLASS_COLORS.get(name, (255, 255, 255))
        p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
        cv2.rectangle(frame, p1, p2, color, 2)
        label = f"{name} {conf:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        ty = p1[1] - 4 if p1[1] - th - 6 > 0 else p1[1] + th + 4
        cv2.rectangle(frame, (p1[0], ty - th - 4), (p1[0] + tw + 4, ty + 3), color, -1)
        cv2.putText(frame, label, (p1[0] + 2, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    for i, line in enumerate(stats_line):
        y = 20 + i * 20
        cv2.putText(frame, line, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(frame, line, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)


class Detector:
    """A loaded model with the input size it runs at."""

    def __init__(self, entry: models.ModelEntry, imgsz: int | None, device: str, iou: float):
        self.entry = entry
        self.model = YOLO(str(entry.path), task="detect")
        ckpt = getattr(self.model, "ckpt", None) or {}
        trained = ckpt.get("train_args", {}).get("imgsz") or entry.imgsz
        self.imgsz = imgsz or trained or 320
        if trained and trained != self.imgsz:
            print(f"warning: {entry.name} was trained at imgsz {trained}, running at {self.imgsz}", file=sys.stderr)
        self.names = self.model.names
        self.kw = dict(imgsz=self.imgsz, iou=iou, device=device, verbose=False)
        dummy = torch.zeros(1, 3, self.imgsz, self.imgsz)
        for _ in range(3):  # warm-up so the first frames do not skew the latency numbers
            self.model.predict(dummy, conf=0.25, **self.kw)

    def __call__(self, x: torch.Tensor, conf: float):
        return self.model.predict(x, conf=conf, **self.kw)[0]  # includes NMS


def pick_start_model(args, entries: list[models.ModelEntry]) -> models.ModelEntry:
    if args.model:
        return models.resolve(args.model, entries)
    if args.imgsz:
        same = [e for e in entries if e.source == "local" and e.imgsz == args.imgsz]
        if same:
            return same[0]
    if sys.stdin.isatty() and not args.no_show and len(entries) > 1:
        print("Models found:")
        models.print_list(entries)
        cv2.destroyAllWindows()  # the window opened by the OpenCV check would show "not responding" while we wait
        while True:
            choice = input(f"Model to use [1-{len(entries)}, Enter = 1]: ").strip() or "1"
            try:
                return models.resolve(choice, entries)
            except ValueError as e:
                print(e)
    return entries[0]


def main() -> int:
    args = parse_args()
    if args.imgsz and args.imgsz % 32:
        print("--imgsz must be a multiple of 32", file=sys.stderr)
        return 1

    if not args.no_show and not args.list_models:
        try:
            cv2.namedWindow("TrafficBot detector")
        except cv2.error:
            # Happens when opencv-python-headless (pulled in by albumentations) overwrites opencv-python.
            print("OpenCV has no window support (opencv-python-headless installed over opencv-python). Fix:\n"
                  "  python -m pip install --force-reinstall --no-deps opencv-python", file=sys.stderr)
            return 1

    entries = models.discover(args.colab_dir)
    if args.weights:
        if not args.weights.exists():
            print(f"weights not found: {args.weights}", file=sys.stderr)
            return 1
        w = args.weights.resolve()
        entries.insert(0, models.ModelEntry(f"file:{w.name}", w, "file", models._run_imgsz(w.parent.parent),
                                            w.stat().st_mtime))
    if args.list_models:
        colab = args.colab_dir or models.COLAB_RUNS
        print(f"local: {models.LOCAL_RUNS}\ncolab: {colab}{'' if colab.is_dir() else '  (not found)'}")
        models.print_list(entries)
        return 0
    if not entries:
        print(f"no model found in {models.LOCAL_RUNS} or {args.colab_dir or models.COLAB_RUNS}", file=sys.stderr)
        return 1
    try:
        entry = entries[0] if args.weights else pick_start_model(args, entries)
        det = Detector(entry, args.imgsz, args.device, args.iou)
    except Exception as e:  # unknown name, or a Drive file still syncing
        print(f"cannot load model: {e}", file=sys.stderr)
        return 1

    cap = open_source(args.source, args.width, args.height)
    if not cap.isOpened():
        print(f"cannot open source {args.source}", file=sys.stderr)
        return 1

    try:
        fx_values = camera_fx.parse(args.fx)
    except ValueError as e:
        print(e, file=sys.stderr)
        return 1
    fx = camera_fx.CameraFX()
    panel = None
    if not args.no_show and not args.no_fx_panel:
        panel = camera_fx.FXPanel("Camera effects", fx_values)

    conf_thr = args.conf
    lat_fx, lat_pre, lat_inf = deque(maxlen=100), deque(maxlen=100), deque(maxlen=100)
    frame_times = deque(maxlen=30)
    n = 0
    win = "TrafficBot detector"
    shot_dir = REPO / "runs" / "demo"

    def announce():
        print(f"model {det.entry.name}\n  {det.entry.path}\n  imgsz {det.imgsz}, device {args.device}, conf {conf_thr:.2f}")

    def switch(target: models.ModelEntry):
        nonlocal det
        if target.path == det.entry.path:
            return
        print(f"loading {target.name} ...")
        try:
            det = Detector(target, args.imgsz, args.device, args.iou)
        except Exception as e:
            print(f"cannot load {target.name}: {e}", file=sys.stderr)
            return
        for d in (lat_fx, lat_pre, lat_inf, frame_times):
            d.clear()
        announce()

    def pos() -> int:
        """Index of the current model in the list (matched by file, so a rescan keeps it)."""
        return next((i for i, e in enumerate(entries) if e.path == det.entry.path), 0)

    def rescan():
        """Pick up runs added since start (e.g. a Colab run that just synced)."""
        nonlocal entries
        fresh = models.discover(args.colab_dir)
        extra = [e for e in entries if e.source == "file"]
        if not any(e.path == det.entry.path for e in extra + fresh):
            extra.append(det.entry)
        entries = extra + fresh
        print("Models found:")
        models.print_list(entries)

    announce()
    print("Press q to quit, m / 1-9 to switch model, l to rescan the model folders.")

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if panel:
            fx_values = panel.read()
        tf = time.perf_counter()
        frame = fx(frame, fx_values)
        t0 = time.perf_counter()
        lat_fx.append((t0 - tf) * 1000)
        img, r, px, py = letterbox(frame, det.imgsz)
        x = to_tensor(img)
        t1 = time.perf_counter()
        res = det(x, conf_thr)
        t2 = time.perf_counter()

        boxes = res.boxes.data.cpu().numpy() if len(res.boxes) else np.zeros((0, 6))
        if len(boxes):  # letterbox coords -> frame coords
            boxes[:, [0, 2]] = ((boxes[:, [0, 2]] - px) / r).clip(0, frame.shape[1])
            boxes[:, [1, 3]] = ((boxes[:, [1, 3]] - py) / r).clip(0, frame.shape[0])

        lat_pre.append((t1 - t0) * 1000)
        lat_inf.append((t2 - t1) * 1000)
        frame_times.append(time.perf_counter())
        fps = (len(frame_times) - 1) / (frame_times[-1] - frame_times[0]) if len(frame_times) > 1 else 0.0
        inf = np.array(lat_inf)
        stats = [
            f"FPS {fps:5.1f}   input {det.imgsz}x{det.imgsz}   {args.device}   conf {conf_thr:.2f}",
            f"pre {np.mean(lat_pre):4.1f} ms   infer+nms {inf.mean():5.1f} ms (p50 {np.percentile(inf, 50):.1f}, p95 {np.percentile(inf, 95):.1f})",
        ]
        active = camera_fx.describe(fx_values)
        if active:
            stats.append(f"fx ({np.mean(lat_fx):.1f} ms, not in latency): {active.replace(',', ', ')}")
        n += 1

        if args.no_show:
            if n % 10 == 0:
                kept = int((boxes[:, 4] >= conf_thr).sum()) if len(boxes) else 0
                print(f"frame {n}: {kept} det | {stats[0]} | {stats[1]}")
        else:
            idx = pos() + 1
            draw(frame, boxes, det.names, conf_thr, [f"model {idx}/{len(entries)}: {det.entry.name} ({det.entry.path.name})"] + stats)
            cv2.imshow(win, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27) or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord("s"):
                shot_dir.mkdir(parents=True, exist_ok=True)
                path = shot_dir / time.strftime("webcam_%Y%m%d_%H%M%S.jpg")
                cv2.imwrite(str(path), frame)
                print(f"saved {path}")
            elif key in (ord("+"), ord("=")):
                conf_thr = min(conf_thr + 0.05, 0.95)
            elif key == ord("-"):
                conf_thr = max(conf_thr - 0.05, 0.05)
            elif key == ord("r"):
                fx_values = camera_fx.neutral()
                if panel:
                    panel.set(fx_values)
            elif key == ord("p"):
                print(f'--fx "{camera_fx.describe(fx_values)}"')
            elif key == ord("m"):
                switch(entries[(pos() + 1) % len(entries)])
            elif key == ord("l"):
                rescan()
            elif ord("1") <= key <= ord("9") and key - ord("0") <= len(entries):
                switch(entries[key - ord("1")])
        if args.max_frames and n >= args.max_frames:
            break

    cap.release()
    if not args.no_show:
        cv2.destroyAllWindows()
    if lat_inf:
        print(f"{n} frames. last: {stats[1]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
