#!/usr/bin/env python3
"""Benchmark d'un modèle exporté (.onnx, .tflite ou .hef) sur un dossier d'images.

Un seul point d'entrée pour toutes les machines du protocole (docs/BENCHMARK.md). Le runtime se déduit de
l'extension du fichier :

  .onnx    ONNX Runtime   (--provider cpu | cuda | tensorrt | coreml | openvino)
  .tflite  LiteRT         (ai-edge-litert, sinon tflite_runtime ; XNNPACK par défaut)
  .hef     HailoRT        (Pi 5 + Hailo-8L, paquet hailo_platform)

Le prétraitement (letterbox, RGB, [0, 1]) et le post-traitement (seuil de confiance, NMS par classe, retour aux
coordonnées de l'image) sont écrits une seule fois en numpy + OpenCV et servent à tous les runtimes. Seule la mise
au format d'entrée du runtime change (NCHW ou NHWC, float32 ou uint8), et elle est comptée dans le prétraitement.
Exception : le .hef sort de HailoRT déjà filtré par son NMS (fait par HailoRT sur le CPU, donc compté dans
l'inférence) ; le même NMS numpy est appliqué ensuite pour que le post-traitement reste identique. La colonne
`nms_in_runtime` le signale.

Pour chaque image, quatre étages sont chronométrés avec time.perf_counter_ns() :
  decode  lecture JPEG/PNG depuis la mémoire (remplace la capture, hors latence pipeline)
  pre     letterbox + normalisation + format d'entrée du runtime
  infer   appel au runtime -> sorties en mémoire hôte
  post    seuil + NMS + mise à l'échelle des boîtes
La latence pipeline est pre + infer + post.

Sorties (dossier --out, results/ par défaut) :
  bench_summary.csv          une ligne par run (configuration x répétition), ajoutée à la fin du fichier
  runs/<run_id>.csv          une ligne par image mesurée (temps par étage, nombre de détections)
  runs/<run_id>_dets.jsonl   les détections, avec --save-dets (pour calculer la mAP plus tard)

Mode durée : --duration 60 tourne au moins 60 s en bouclant sur les images (mesure d'énergie au TC66C). Les
horodatages de début et de fin sont affichés et écrits dans le CSV pour les aligner sur la trace du wattmètre.
Cadence : --fps 5 impose 5 images/s (0 = débit maximal) ; les images en retard sont comptées dans `late_frames`.

Exemples (depuis la racine du dépôt) :
  python bench/bench.py models/v1_yolo11n_320/fp32.onnx --machine dell
  python bench/bench.py models/v1_yolo11n_320/int8.tflite --machine pi5 --threads 4 --repeat 5
  python bench/bench.py models/v1_yolo11n_320/int8.hef --machine pi5-hailo --duration 60 --fps 5 --runs 0
  python bench/bench.py models/v1_yolo11n_320/fp16.onnx --machine mac --provider coreml
  python bench/bench.py models/v1_yolo11n_320/int8.onnx --machine dell --provider openvino
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import platform
import socket
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_IMAGES = "data/processed/gazebo_v2_lights/images/test"
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")
PAD_VALUE = 114  # gris du letterbox Ultralytics
MAX_WH = 7680  # décalage par classe du NMS (comme Ultralytics)


# ------------------------------------------------------------------------------------------ images

def repo_path(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else (REPO_ROOT / p).resolve()


def list_images(spec: str, n: int, seed: int) -> list[Path]:
    """Un dossier (parcouru récursivement) ou un fichier liste (un chemin par ligne)."""
    src = Path(spec) if Path(spec).exists() else repo_path(spec)
    if src.is_dir():
        imgs = sorted(p for p in src.rglob("*") if p.suffix.lower() in IMG_EXT)
    elif src.is_file():
        imgs = [(src.parent / line.strip()).resolve() for line in src.read_text(encoding="utf-8").splitlines()
                if line.strip() and not line.startswith("#")]
    else:
        sys.exit(f"images introuvables : {spec}")
    if not imgs:
        sys.exit(f"aucune image dans {src}")
    if n and len(imgs) > n:  # sous-ensemble fixe, le même sur toutes les machines (même graine que compare.py)
        idx = np.random.default_rng(seed).choice(len(imgs), n, replace=False)
        imgs = [imgs[i] for i in sorted(idx)]
    return imgs


# ------------------------------------------------------------------------- pré- et post-traitement communs

def letterbox(im: np.ndarray, size: int) -> tuple[np.ndarray, float, tuple[float, float]]:
    """Letterbox carré identique à Ultralytics LetterBox(auto=False) : retourne l'image, le gain et le padding."""
    h, w = im.shape[:2]
    r = min(size / h, size / w)
    nw, nh = round(w * r), round(h * r)
    dw, dh = (size - nw) / 2, (size - nh) / 2
    if (w, h) != (nw, nh):
        im = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, bottom = round(dh - 0.1), round(dh + 0.1)
    left, right = round(dw - 0.1), round(dw + 0.1)
    im = cv2.copyMakeBorder(im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(PAD_VALUE,) * 3)
    return im, r, (dw, dh)


def preprocess(bgr: np.ndarray, size: int) -> tuple[np.ndarray, float, tuple[float, float]]:
    """BGR -> image RGB letterboxée uint8 HWC. La mise au format du runtime suit (Backend.to_input)."""
    im, r, pad = letterbox(bgr, size)
    return np.ascontiguousarray(im[..., ::-1]), r, pad


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thres: float) -> np.ndarray:
    """NMS glouton (xyxy), indices gardés par score décroissant."""
    x1, y1, x2, y2 = boxes.T
    areas = (x2 - x1).clip(0) * (y2 - y1).clip(0)
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        rest = order[1:]
        w = (np.minimum(x2[i], x2[rest]) - np.maximum(x1[i], x1[rest])).clip(0)
        h = (np.minimum(y2[i], y2[rest]) - np.maximum(y1[i], y1[rest])).clip(0)
        inter = w * h
        iou = inter / (areas[i] + areas[rest] - inter + 1e-9)
        order = rest[iou <= iou_thres]
    return np.asarray(keep, dtype=np.int64)


def postprocess(pred: np.ndarray, conf: float, iou: float, max_det: int, gain: float, pad: tuple[float, float],
                shape: tuple[int, int], boxes_are_xyxy: bool = False) -> np.ndarray:
    """Sortie dense (4 + nc, N) en pixels du letterbox -> détections (x1, y1, x2, y2, conf, cls) dans l'image.

    Avec boxes_are_xyxy, pred est déjà une liste (M, 6) xyxy/conf/cls (sortie NMS du Hailo).
    """
    if boxes_are_xyxy:
        det = pred[pred[:, 4] > conf]
        boxes, scores, cls = det[:, :4].copy(), det[:, 4], det[:, 5]
    else:
        p = pred.T  # (N, 4 + nc)
        cls_scores = p[:, 4:]
        cls = cls_scores.argmax(1)
        scores = cls_scores[np.arange(len(p)), cls]
        m = scores > conf
        p, scores, cls = p[m], scores[m], cls[m].astype(np.float32)
        boxes = np.empty((len(p), 4), dtype=np.float32)
        boxes[:, 0] = p[:, 0] - p[:, 2] / 2
        boxes[:, 1] = p[:, 1] - p[:, 3] / 2
        boxes[:, 2] = p[:, 0] + p[:, 2] / 2
        boxes[:, 3] = p[:, 1] + p[:, 3] / 2
    if len(boxes) == 0:
        return np.zeros((0, 6), dtype=np.float32)
    if len(boxes) > 30000:  # comme Ultralytics : on ne garde que les 30 000 meilleures candidates
        top = scores.argsort()[::-1][:30000]
        boxes, scores, cls = boxes[top], scores[top], cls[top]
    keep = nms(boxes + cls[:, None] * MAX_WH, scores, iou)[:max_det]
    boxes, scores, cls = boxes[keep], scores[keep], cls[keep]
    boxes[:, [0, 2]] -= pad[0]
    boxes[:, [1, 3]] -= pad[1]
    boxes /= gain
    h, w = shape
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h)
    return np.concatenate([boxes, scores[:, None], cls[:, None]], 1).astype(np.float32)


# ------------------------------------------------------------------------------------------ runtimes

class Backend:
    """Interface commune : imgsz, to_input(rgb_uint8_hwc) -> tenseur, infer(tenseur) -> sortie, decode(sortie)."""

    runtime = ""
    runtime_version = ""
    provider = ""
    threads: int | str = "default"
    nms_in_runtime = False
    imgsz = 0
    input_dtype = ""

    def to_input(self, rgb: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def infer(self, x: np.ndarray):
        raise NotImplementedError

    def decode(self, out) -> tuple[np.ndarray, bool]:
        """Sortie brute du runtime -> (prédictions, boxes_are_xyxy) en pixels du letterbox. Compté dans post."""
        return out, False


def nchw_float(rgb: np.ndarray) -> np.ndarray:
    return (rgb.transpose(2, 0, 1)[None].astype(np.float32)) * (1 / 255.0)


class OnnxBackend(Backend):
    PROVIDERS = {
        "cpu": ["CPUExecutionProvider"],
        "cuda": ["CUDAExecutionProvider", "CPUExecutionProvider"],
        "tensorrt": ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"],
        "coreml": ["CoreMLExecutionProvider", "CPUExecutionProvider"],
        "openvino": ["OpenVINOExecutionProvider", "CPUExecutionProvider"],  # paquet onnxruntime-openvino
    }

    def __init__(self, path: Path, provider: str, threads: int, ov_device: str = "CPU"):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        if threads > 0:
            opts.intra_op_num_threads = threads
        wanted = self.PROVIDERS[provider]
        missing = [p for p in wanted[:1] if p not in ort.get_available_providers()]
        if missing:
            sys.exit(f"{missing[0]} absent de cette installation d'ONNX Runtime "
                     f"(disponibles : {', '.join(ort.get_available_providers())})")
        options = None
        if provider == "openvino":  # CPU Intel par défaut, GPU = iGPU Intel, NPU sur les Core Ultra
            options = [{"device_type": ov_device}, {}]
        self.session = ort.InferenceSession(str(path), sess_options=opts, providers=wanted, provider_options=options)
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        self.imgsz = int(inp.shape[2])
        self.input_dtype = inp.type
        self.fp16_input = "float16" in inp.type
        self.runtime, self.runtime_version = "onnxruntime", ort.__version__
        self.provider = self.session.get_providers()[0]
        if provider == "openvino":
            self.provider += f":{ov_device}"
        self.threads = threads or "default"

    def to_input(self, rgb):
        x = nchw_float(rgb)
        return x.astype(np.float16) if self.fp16_input else x

    def infer(self, x):
        return self.session.run(None, {self.input_name: x})

    def decode(self, out):
        return out[0][0].astype(np.float32, copy=False), False


class TFLiteBackend(Backend):
    def __init__(self, path: Path, threads: int, delegate: str):
        try:
            import ai_edge_litert as rt
            from ai_edge_litert.interpreter import Interpreter
            self.runtime = "litert"
        except ImportError:
            try:
                import tflite_runtime as rt
                from tflite_runtime.interpreter import Interpreter
                self.runtime = "tflite_runtime"
            except ImportError:
                sys.exit("aucun runtime TFLite : pip install ai-edge-litert")
        self.runtime_version = getattr(rt, "__version__", "?")
        kw = {"num_threads": threads} if threads > 0 else {}
        if delegate == "none":  # interpréteur de référence, sans XNNPACK (pour mesurer le gain du délégué)
            from ai_edge_litert.interpreter import OpResolverType
            kw["experimental_op_resolver_type"] = OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES
        self.interp = Interpreter(model_path=str(path), **kw)
        self.interp.allocate_tensors()
        self.inp = self.interp.get_input_details()[0]
        self.outs = self.interp.get_output_details()
        shape = self.inp["shape"]
        self.nhwc = shape[-1] == 3  # exports litert-torch : NCHW ; anciens exports onnx2tf : NHWC
        self.imgsz = int(shape[1] if self.nhwc else shape[2])
        self.input_dtype = np.dtype(self.inp["dtype"]).name
        self.provider = "xnnpack" if delegate == "xnnpack" else "builtin"
        self.threads = threads or "default"

    def to_input(self, rgb):
        x = rgb[None].astype(np.float32) * (1 / 255.0) if self.nhwc else nchw_float(rgb)
        dtype = self.inp["dtype"]
        if dtype in (np.int8, np.uint8, np.int16):  # entrée quantifiée (export full-integer)
            scale, zero = self.inp["quantization"]
            x = np.clip(np.round(x / scale + zero), np.iinfo(dtype).min, np.iinfo(dtype).max)
        return x.astype(dtype, copy=False)

    def infer(self, x):
        self.interp.set_tensor(self.inp["index"], x)
        self.interp.invoke()
        return [self.interp.get_tensor(o["index"]) for o in self.outs]

    def decode(self, out):
        y, o = out[0], self.outs[0]
        if o["dtype"] in (np.int8, np.uint8, np.int16):
            scale, zero = o["quantization"]
            y = (y.astype(np.float32) - zero) * scale
        y = y[0].astype(np.float32, copy=True)
        if y.shape[0] > y.shape[1]:  # (N, 4 + nc) -> (4 + nc, N)
            y = y.T.copy()
        # Les exports TFLite d'Ultralytics sortent des boîtes normalisées dans [0, 1] (meilleure résolution en
        # INT8) ; on repasse en pixels du letterbox, comme le backend LiteRT d'Ultralytics.
        y[:4] *= self.imgsz
        return y, False


class HailoBackend(Backend):
    """HEF produit par l'export Hailo d'Ultralytics : entrée uint8 NHWC (normalisation dans le HEF), sortie après
    le NMS de HailoRT (par classe, boîtes yxyx normalisées). Non testé hors du Pi 5."""

    nms_in_runtime = True

    def __init__(self, path: Path):
        try:
            from contextlib import ExitStack

            import hailo_platform
            from hailo_platform import (
                HEF,
                ConfigureParams,
                FormatType,
                HailoStreamInterface,
                InferVStreams,
                InputVStreamParams,
                OutputVStreamParams,
                VDevice,
            )
        except ImportError:
            sys.exit("HailoRT absent : sudo apt install hailo-all (Pi 5 + Hailo-8L)")
        self.runtime, self.runtime_version = "hailort", getattr(hailo_platform, "__version__", "?")
        self.hef = HEF(str(path))
        self.input_info = self.hef.get_input_vstream_infos()[0]
        self.output_infos = self.hef.get_output_vstream_infos()
        self.imgsz = int(self.input_info.shape[0])
        self.input_dtype = "uint8"
        self.provider = "hailo8l"
        self.threads = "n/a"
        self._stack = ExitStack()
        target = self._stack.enter_context(VDevice())
        params = ConfigureParams.create_from_hef(self.hef, interface=HailoStreamInterface.PCIe)
        group = target.configure(self.hef, params)[0]
        self._stack.enter_context(group.activate(group.create_params()))
        in_params = InputVStreamParams.make(group, format_type=FormatType.UINT8)
        out_params = OutputVStreamParams.make(group, format_type=FormatType.FLOAT32)
        self.pipe = self._stack.enter_context(InferVStreams(group, in_params, out_params))

    def __del__(self):
        if getattr(self, "_stack", None):
            self._stack.close()

    def to_input(self, rgb):
        return np.ascontiguousarray(rgb[None])  # uint8 NHWC, pas de /255 : le HEF normalise lui-même

    def infer(self, x):
        res = self.pipe.infer({self.input_info.name: x})
        return [res[o.name] for o in self.output_infos]

    def decode(self, out):
        per_class = out[0][0]  # image 0 : une liste par classe de (k, 5) [y1, x1, y2, x2, score] normalisés
        rows = []
        for c, d in enumerate(per_class):
            d = np.asarray(d, dtype=np.float32).reshape(-1, 5)
            if len(d):
                xyxy = d[:, [1, 0, 3, 2]] * self.imgsz
                rows.append(np.concatenate([xyxy, d[:, 4:5], np.full((len(d), 1), c, np.float32)], 1))
        return (np.concatenate(rows) if rows else np.zeros((0, 6), np.float32)), True


def load_backend(path: Path, args) -> Backend:
    ext = path.suffix.lower()
    if ext == ".onnx":
        return OnnxBackend(path, args.provider, args.threads, args.ov_device)
    if ext == ".tflite":
        return TFLiteBackend(path, args.threads, args.delegate)
    if ext == ".hef":
        return HailoBackend(path)
    sys.exit(f"extension non prise en charge : {ext} (.onnx, .tflite, .hef)")


# ------------------------------------------------------------------------------------- relevés machine

def _read(path: str) -> str | None:
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def _run(cmd: list[str]) -> str | None:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=2).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def cpu_model() -> str:
    if sys.platform == "darwin":
        return _run(["sysctl", "-n", "machdep.cpu.brand_string"]) or platform.machine()
    info = _read("/proc/cpuinfo") or ""
    for key in ("model name", "Model"):
        for line in info.splitlines():
            if line.startswith(key):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def thermal() -> dict:
    """Température SoC (°C), fréquence du cpu0 (MHz) et drapeaux de throttling (Pi) quand ils existent."""
    t = _read("/sys/class/thermal/thermal_zone0/temp")
    f = _read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq")
    thr = _run(["vcgencmd", "get_throttled"])
    return {"temp_c": round(int(t) / 1000, 1) if t else "",
            "cpu_mhz": int(f) // 1000 if f else "",
            "throttled": thr.split("=")[-1] if thr else ""}


def rss_mb() -> float | str:
    """RSS courant en Mo (Linux), sinon vide."""
    status = _read("/proc/self/status") or ""
    for line in status.splitlines():
        if line.startswith("VmRSS:"):
            return round(int(line.split()[1]) / 1024, 1)
    return ""


def peak_rss_mb() -> float:
    import resource

    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(r / 1024 / 1024 if sys.platform == "darwin" else r / 1024, 1)  # octets sur macOS, Ko sur Linux


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def now_iso() -> str:
    return dt.datetime.now().astimezone().isoformat(timespec="milliseconds")


# --------------------------------------------------------------------------------------------- mesure

def run_once(backend: Backend, encoded: list[bytes], args, rep: int) -> tuple[list[dict], list, dict]:
    """Une répétition : warm-up puis frames mesurées. Retourne les lignes par image, les détections et le résumé."""
    n_img = len(encoded)
    ns = time.perf_counter_ns

    def frame(i: int):
        t0 = ns()
        bgr = cv2.imdecode(np.frombuffer(encoded[i % n_img], np.uint8), cv2.IMREAD_COLOR)
        t1 = ns()
        rgb, gain, pad = preprocess(bgr, backend.imgsz)
        x = backend.to_input(rgb)
        t2 = ns()
        out = backend.infer(x)
        t3 = ns()
        pred, xyxy = backend.decode(out)
        det = postprocess(pred, args.conf, args.iou, args.max_det, gain, pad, bgr.shape[:2], xyxy)
        t4 = ns()
        return (t1 - t0, t2 - t1, t3 - t2, t4 - t3), det

    for i in range(args.warmup):
        frame(i)

    rows, dets = [], []
    period = 1.0 / args.fps if args.fps > 0 else 0.0
    late = 0
    th0 = thermal()
    t_start_iso, t_start = now_iso(), time.perf_counter()
    k = 0
    while k < args.runs or (time.perf_counter() - t_start) < args.duration:
        if period:
            due = t_start + k * period
            wait = due - time.perf_counter()
            if wait > 0:
                time.sleep(wait)
            elif wait < -period:  # plus d'une période de retard : l'image aurait été perdue en caméra live
                late += 1
        (dec, pre, inf, post), det = frame(k)
        rows.append({"rep": rep, "frame": k, "image": k % n_img, "decode_ms": dec / 1e6, "pre_ms": pre / 1e6,
                     "infer_ms": inf / 1e6, "post_ms": post / 1e6, "pipeline_ms": (pre + inf + post) / 1e6,
                     "n_det": len(det)})
        if args.save_dets and k < n_img:  # une passe sur les images suffit pour la mAP
            dets.append((k, det))
        k += 1
    elapsed = time.perf_counter() - t_start
    t_end_iso = now_iso()
    th1 = thermal()

    lat = np.array([r["pipeline_ms"] for r in rows])
    stage = lambda key: np.array([r[key] for r in rows])  # noqa: E731
    p50, p95, p99 = np.percentile(lat, [50, 95, 99])
    summary = {
        "rep": rep, "frames": len(rows), "duration_s": round(elapsed, 3), "fps": round(len(rows) / elapsed, 2),
        "late_frames": late,
        "pipeline_p50_ms": round(p50, 3), "pipeline_p95_ms": round(p95, 3), "pipeline_p99_ms": round(p99, 3),
        "pipeline_mean_ms": round(lat.mean(), 3), "pipeline_std_ms": round(lat.std(), 3),
        **{f"{s}_p50_ms": round(float(np.median(stage(f'{s}_ms'))), 3) for s in ("decode", "pre", "infer", "post")},
        "infer_p95_ms": round(float(np.percentile(stage("infer_ms"), 95)), 3),
        "infer_p99_ms": round(float(np.percentile(stage("infer_ms"), 99)), 3),
        "dets_per_image": round(float(np.mean([r["n_det"] for r in rows])), 3),
        "rss_mb": rss_mb(), "peak_rss_mb": peak_rss_mb(),
        "temp_start_c": th0["temp_c"], "temp_end_c": th1["temp_c"], "cpu_mhz_end": th1["cpu_mhz"],
        "throttled_end": th1["throttled"],
        "t_start": t_start_iso, "t_end": t_end_iso,
    }
    return rows, dets, summary


def append_csv(path: Path, row: dict) -> None:
    new = not path.exists()
    if not new:  # colonnes différentes (ancienne version du script) : on n'écrase rien, on écrit à côté
        with open(path, newline="") as f:
            header = next(csv.reader(f), [])
        if header != list(row):
            path = path.with_name(path.stem + "_v2.csv")
            new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model", help="fichier .onnx, .tflite ou .hef (par exemple models/v1_yolo11n_320/int8.onnx)")
    p.add_argument("--images", default=DEFAULT_IMAGES, help=f"dossier ou fichier liste (défaut {DEFAULT_IMAGES})")
    p.add_argument("--n", type=int, default=0, help="nombre d'images (sous-ensemble fixe, 0 = toutes)")
    p.add_argument("--seed", type=int, default=0, help="graine du sous-ensemble d'images")
    p.add_argument("--machine", default=socket.gethostname(), help="nom de la machine (dell, mac, pi4, pi5...)")
    p.add_argument("--tag", default="", help="étiquette libre recopiée dans le CSV (ex. phaseA, cam-off)")
    p.add_argument("--warmup", type=int, default=50, help="images de chauffe non comptées (défaut 50)")
    p.add_argument("--runs", type=int, default=1000, help="images mesurées au minimum (défaut 1000)")
    p.add_argument("--duration", type=float, default=0, help="secondes de mesure au minimum (0 = pas de minimum)")
    p.add_argument("--repeat", type=int, default=1, help="répétitions indépendantes, une ligne CSV chacune")
    p.add_argument("--fps", type=float, default=0, help="cadence imposée en images/s (0 = débit maximal)")
    p.add_argument("--threads", type=int, default=0, help="threads du runtime CPU (0 = défaut du runtime)")
    p.add_argument("--provider", default="cpu", choices=list(OnnxBackend.PROVIDERS), help="ONNX Runtime seulement")
    p.add_argument("--ov-device", default="CPU", choices=["CPU", "GPU", "NPU"],
                   help="périphérique OpenVINO, avec --provider openvino")
    p.add_argument("--delegate", default="xnnpack", choices=["xnnpack", "none"], help="TFLite seulement")
    p.add_argument("--conf", type=float, default=0.25, help="seuil de confiance (comme la démo et compare.py)")
    p.add_argument("--iou", type=float, default=0.7, help="seuil IoU du NMS")
    p.add_argument("--max-det", type=int, default=300)
    p.add_argument("--save-dets", action="store_true", help="écrire les détections (jsonl) pour la mAP")
    p.add_argument("--out", default="results", help="dossier de sortie (défaut results/)")
    args = p.parse_args()
    if args.runs <= 0 and args.duration <= 0:
        p.error("--runs ou --duration doit être positif")
    return args


def main():
    args = parse_args()
    model = Path(args.model) if Path(args.model).exists() else repo_path(args.model)
    if not model.exists():
        sys.exit(f"modèle introuvable : {args.model}")
    images = list_images(args.images, args.n, args.seed)
    encoded = [p.read_bytes() for p in images]  # en mémoire : le disque n'entre pas dans la mesure

    rss0 = rss_mb()
    t0 = time.perf_counter()
    backend = load_backend(model, args)
    bgr = cv2.imdecode(np.frombuffer(encoded[0], np.uint8), cv2.IMREAD_COLOR)
    backend.infer(backend.to_input(preprocess(bgr, backend.imgsz)[0]))
    load_s = time.perf_counter() - t0  # fichier modèle -> 1re inférence

    stem = model.stem
    precision = stem.split("_")[0] if stem.split("_")[0] in ("fp32", "fp16", "int8") else backend.input_dtype
    meta = {
        "date": now_iso(), "machine": args.machine, "hostname": socket.gethostname(), "tag": args.tag,
        "cpu": cpu_model(), "arch": platform.machine(), "os": platform.platform(), "python": platform.python_version(),
        "runtime": backend.runtime, "runtime_version": backend.runtime_version, "provider": backend.provider,
        "threads": backend.threads, "release": model.parent.name, "model": model.name,
        "model_sha256": sha256(model)[:16], "precision": precision, "input_dtype": backend.input_dtype,
        "imgsz": backend.imgsz, "nms_in_runtime": int(backend.nms_in_runtime), "images": args.images,
        "n_images": len(images), "warmup": args.warmup, "fps_target": args.fps or "max",
        "conf": args.conf, "iou": args.iou, "load_s": round(load_s, 4), "rss_before_model_mb": rss0,
    }
    run_id = (f"{args.machine}_{backend.runtime}-{backend.provider}_{model.parent.name}_{stem}_{backend.imgsz}"
              f"_{dt.datetime.now():%Y%m%d-%H%M%S}").replace("/", "-").replace(":", "-")
    out = repo_path(args.out) if not Path(args.out).is_absolute() else Path(args.out)
    (out / "runs").mkdir(parents=True, exist_ok=True)
    print(f"{model.name} ({meta['release']}) sur {args.machine} : {backend.runtime} {backend.runtime_version}, "
          f"{backend.provider}, entrée {backend.imgsz} {backend.input_dtype}, {len(images)} images, "
          f"chargement {load_s:.2f} s")

    all_rows = []
    for rep in range(args.repeat):
        rows, dets, s = run_once(backend, encoded, args, rep)
        all_rows += rows
        append_csv(out / "bench_summary.csv", {**meta, "run_id": run_id, **s})
        print(f"  rep {rep}: {s['frames']} images en {s['duration_s']:.1f} s ({s['t_start']} -> {s['t_end']}), "
              f"{s['fps']:.1f} FPS | pipeline p50 {s['pipeline_p50_ms']:.2f} p95 {s['pipeline_p95_ms']:.2f} "
              f"p99 {s['pipeline_p99_ms']:.2f} ms | pre {s['pre_p50_ms']:.2f} infer {s['infer_p50_ms']:.2f} "
              f"post {s['post_p50_ms']:.2f} ms | {s['dets_per_image']:.2f} dét./image, RSS max {s['peak_rss_mb']} Mo"
              + (f", {s['late_frames']} images en retard" if args.fps else ""))
        if args.save_dets and rep == 0:
            with open(out / "runs" / f"{run_id}_dets.jsonl", "w", encoding="utf-8") as f:
                for i, d in dets:
                    f.write(json.dumps({"image": str(images[i]), "dets": np.round(d, 3).tolist()}) + "\n")

    with open(out / "runs" / f"{run_id}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0]))
        w.writeheader()
        w.writerows({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in all_rows)
    print(f"écrit : {out / 'bench_summary.csv'} et {out / 'runs' / (run_id + '.csv')}")


if __name__ == "__main__":
    main()
