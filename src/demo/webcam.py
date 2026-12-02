"""Live webcam demo of the detector: boxes, class, confidence, FPS and latency.

Preprocessing is the one the exported model will see on the robot: letterbox the frame to a
square imgsz x imgsz (aspect kept, gray 114 padding), BGR -> RGB, scale to [0, 1], NCHW float32.
Ultralytics' own predict() pads a .pt model to a rectangle (e.g. 320x256 for a 4:3 frame) instead,
so the letterbox is done here and the tensor is fed directly to the model.

Run from the repo root:
    python src/demo/webcam.py                          # 320 weights, camera 0
    python src/demo/webcam.py --imgsz 640              # 640 variant
    python src/demo/webcam.py --weights path/to/best.pt --conf 0.4 --device 0
Camera effects (shake, brightness, contrast, saturation, blur, noise...) are set with the sliders of the
"Camera effects" window, or from the command line: --fx "shake=8,brightness=-40" (see camera_fx.py).
They are applied to the frame before preprocessing, so the model sees the degraded image.
Keys: q / Esc quit, s save a screenshot, + / - change the confidence threshold,
r reset the effects, p print the current effects as an --fx string.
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

REPO = Path(__file__).resolve().parents[2]
DEFAULT_RUN = REPO / "runs" / "train" / "pretrain_mtsd"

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
    p.add_argument("--weights", type=Path, default=None,
                   help="model weights (.pt or .onnx). Default: runs/train/pretrain_mtsd/yolo11n_<imgsz>/weights/best.pt")
    p.add_argument("--imgsz", type=int, default=320, help="square network input size (default 320, the robot's)")
    p.add_argument("--conf", type=float, default=0.25, help="confidence threshold (default 0.25)")
    p.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold (default 0.45)")
    p.add_argument("--device", default="cpu", help="'cpu' (default, like the robot) or a CUDA index such as 0")
    p.add_argument("--source", default="0", help="camera index or a video/image file (default 0)")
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


def open_source(src: str) -> cv2.VideoCapture:
    if src.isdigit():
        idx = int(src)
        # DirectShow opens much faster than MSMF on Windows.
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW) if sys.platform == "win32" else cv2.VideoCapture(idx)
    else:
        cap = cv2.VideoCapture(src)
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


def main() -> int:
    args = parse_args()
    weights = args.weights or DEFAULT_RUN / f"yolo11n_{args.imgsz}" / "weights" / "best.pt"
    if not Path(weights).exists():
        print(f"weights not found: {weights}", file=sys.stderr)
        return 1
    if args.imgsz % 32:
        print("--imgsz must be a multiple of 32", file=sys.stderr)
        return 1

    model = YOLO(str(weights), task="detect")
    trained = getattr(model, "ckpt", None) and model.ckpt.get("train_args", {}).get("imgsz")
    if trained and trained != args.imgsz:
        print(f"warning: weights trained at imgsz {trained}, running at {args.imgsz}", file=sys.stderr)

    cap = open_source(args.source)
    if args.source.isdigit():
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    if not cap.isOpened():
        print(f"cannot open source {args.source}", file=sys.stderr)
        return 1

    predict_kw = dict(imgsz=args.imgsz, conf=0.01, iou=args.iou, device=args.device, verbose=False)
    # Warm-up so the first frames do not skew the latency numbers.
    dummy = torch.zeros(1, 3, args.imgsz, args.imgsz)
    for _ in range(3):
        model.predict(dummy, **predict_kw)
    names = model.names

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
    print(f"weights {weights}\nimgsz {args.imgsz}, device {args.device}, conf {conf_thr}. Press q to quit.")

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
        img, r, px, py = letterbox(frame, args.imgsz)
        x = to_tensor(img)
        t1 = time.perf_counter()
        res = model.predict(x, **{**predict_kw, "conf": conf_thr})[0]  # includes NMS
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
            f"FPS {fps:5.1f}   input {args.imgsz}x{args.imgsz}   {args.device}   conf {conf_thr:.2f}",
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
            draw(frame, boxes, names, conf_thr, stats)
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
        if args.max_frames and n >= args.max_frames:
            break

    cap.release()
    cv2.destroyAllWindows()
    if lat_inf:
        print(f"{n} frames. last: {stats[1]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
