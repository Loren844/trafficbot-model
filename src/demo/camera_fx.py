"""Camera degradations for the webcam demo, to mimic what the robot's Pi Camera sees.

Each effect is an integer setting (OpenCV trackbars only take integers). The neutral value of every
setting leaves the frame untouched, and an effect is skipped entirely when it is neutral.
Order follows the physical pipeline: camera motion, optics, sensor resolution, colour/exposure
(ISP), lens vignetting, sensor noise, then compression.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class Setting:
    name: str
    lo: int
    hi: int
    neutral: int
    help: str


SETTINGS = [
    Setting("shake", 0, 30, 0, "camera vibration amplitude, px (robot driving on a rough floor)"),
    Setting("motion_blur", 0, 40, 0, "horizontal motion blur length, px (robot moving or turning)"),
    Setting("defocus", 0, 15, 0, "out-of-focus blur radius, px"),
    Setting("resolution", 10, 100, 100, "sensor resolution, % of the frame size (downscale then upscale)"),
    Setting("brightness", -120, 120, 0, "added to every pixel (exposure offset)"),
    Setting("contrast", 0, 300, 100, "contrast, % (100 = unchanged)"),
    Setting("gamma", 20, 300, 100, "exposure curve, gamma x100 (<100 darker mid-tones, >100 brighter)"),
    Setting("saturation", 0, 300, 100, "colour saturation, % (0 = grey)"),
    Setting("hue", -30, 30, 0, "hue shift, degrees"),
    Setting("temperature", -100, 100, 0, "white balance: <0 cool/blue light, >0 warm/orange light"),
    Setting("vignette", 0, 100, 0, "darkening of the corners, %"),
    Setting("noise", 0, 60, 0, "sensor noise, standard deviation in grey levels (dim light / high ISO)"),
    Setting("jpeg", 5, 100, 100, "JPEG quality (100 = no compression artefacts)"),
]
BY_NAME = {s.name: s for s in SETTINGS}


def neutral() -> dict[str, int]:
    return {s.name: s.neutral for s in SETTINGS}


def parse(spec: str) -> dict[str, int]:
    """'shake=8,brightness=-40' -> full settings dict (others neutral)."""
    values = neutral()
    for item in filter(None, (x.strip() for x in spec.split(","))):
        key, _, val = item.partition("=")
        key = key.strip()
        if key not in BY_NAME:
            raise ValueError(f"unknown effect '{key}', choose from: {', '.join(BY_NAME)}")
        s = BY_NAME[key]
        values[key] = int(np.clip(int(val), s.lo, s.hi))
    return values


def describe(values: dict[str, int]) -> str:
    """Only the non-neutral settings, in --fx syntax."""
    return ",".join(f"{s.name}={values[s.name]}" for s in SETTINGS if values[s.name] != s.neutral)


def _line_kernel(length: float, angle_deg: float) -> np.ndarray:
    n = max(int(round(length)), 1) | 1  # odd size
    k = np.zeros((n, n), np.float32)
    c = n // 2
    dx, dy = np.cos(np.radians(angle_deg)) * c, np.sin(np.radians(angle_deg)) * c
    cv2.line(k, (int(round(c - dx)), int(round(c - dy))), (int(round(c + dx)), int(round(c + dy))), 1.0, 1)
    return k / k.sum()


class CameraFX:
    def __init__(self, seed: int | None = None):
        self.rng = np.random.default_rng(seed)
        self.pos = np.zeros(3)  # dx, dy (px), angle (deg) of the shake
        self._lut_key = None
        self._lut = None
        self._vignette_key = None
        self._vignette = None

    def _color_lut(self, v: dict[str, int]) -> np.ndarray:
        key = (v["brightness"], v["contrast"], v["gamma"], v["temperature"])
        if key != self._lut_key:
            x = np.arange(256, dtype=np.float32)
            t = v["temperature"] / 100.0
            gains = (1 - 0.35 * t, 1.0 - 0.05 * abs(t), 1 + 0.35 * t)  # B, G, R
            g = v["gamma"] / 100.0
            luts = []
            for gain in gains:
                y = x * gain
                y = (y - 128) * (v["contrast"] / 100.0) + 128 + v["brightness"]
                y = 255 * (np.clip(y, 0, 255) / 255) ** (1 / g)
                luts.append(np.clip(y, 0, 255))
            self._lut = np.stack(luts, axis=-1).astype(np.uint8).reshape(1, 256, 3)
            self._lut_key = key
        return self._lut

    def _vignette_mask(self, h: int, w: int, strength: int) -> np.ndarray:
        key = (h, w, strength)
        if key != self._vignette_key:
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            r2 = ((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2  # 0 centre, 2 corners
            mask = 1 - (strength / 100.0) * np.clip(r2 / 2, 0, 1) ** 1.5
            self._vignette = mask[..., None]
            self._vignette_key = key
        return self._vignette

    def __call__(self, frame: np.ndarray, v: dict[str, int]) -> np.ndarray:
        out = frame
        h, w = out.shape[:2]

        # Camera shake: low-pass filtered random jitter in x, y and roll; its frame-to-frame motion
        # also smears the image, like a real exposure does.
        shake_blur, shake_angle = 0.0, 0.0
        if v["shake"] > 0:
            amp = v["shake"]
            target = self.rng.normal(0, 1, 3) * (amp, amp, amp * 0.1)
            new = 0.5 * self.pos + 0.5 * target
            d = new - self.pos
            self.pos = new
            shake_blur = float(np.hypot(d[0], d[1])) * 0.5
            shake_angle = float(np.degrees(np.arctan2(d[1], d[0])))
            m = cv2.getRotationMatrix2D((w / 2, h / 2), self.pos[2], 1.0 + amp / max(w, h) * 2.5)
            m[:, 2] += self.pos[:2]
            out = cv2.warpAffine(out, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        else:
            self.pos[:] = 0

        if v["motion_blur"] > 1:
            out = cv2.filter2D(out, -1, _line_kernel(v["motion_blur"], 0))
        if shake_blur > 1:
            out = cv2.filter2D(out, -1, _line_kernel(shake_blur, shake_angle))
        if v["defocus"] > 0:
            out = cv2.GaussianBlur(out, (0, 0), v["defocus"] / 2)

        if v["resolution"] < 100:
            s = v["resolution"] / 100
            small = cv2.resize(out, (max(int(w * s), 8), max(int(h * s), 8)), interpolation=cv2.INTER_AREA)
            out = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)

        if (v["brightness"], v["contrast"], v["gamma"], v["temperature"]) != (0, 100, 100, 0):
            out = cv2.LUT(out, self._color_lut(v))
        if v["saturation"] != 100 or v["hue"] != 0:
            hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV)
            if v["hue"]:
                hsv[..., 0] = ((hsv[..., 0].astype(np.int16) + v["hue"] // 2) % 180).astype(np.uint8)  # OpenCV hue is 0-179
            if v["saturation"] != 100:
                hsv[..., 1] = np.clip(hsv[..., 1] * (v["saturation"] / 100.0), 0, 255).astype(np.uint8)
            out = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

        if v["vignette"] > 0:
            out = (out * self._vignette_mask(h, w, v["vignette"])).astype(np.uint8)
        if v["noise"] > 0:
            noise = self.rng.normal(0, v["noise"], out.shape).astype(np.float32)
            out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        if v["jpeg"] < 100:
            ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, v["jpeg"]])
            if ok:
                out = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        return out


class FXPanel:
    """OpenCV window with one trackbar per setting; trackbar positions are the real values."""

    def __init__(self, window: str, initial: dict[str, int]):
        self.window = window
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window, 460, 42 * len(SETTINGS))
        for s in SETTINGS:
            cv2.createTrackbar(s.name, window, max(s.lo, 0), s.hi, lambda _: None)
            cv2.setTrackbarMin(s.name, window, s.lo)
            cv2.setTrackbarPos(s.name, window, initial[s.name])

    def read(self) -> dict[str, int]:
        return {s.name: cv2.getTrackbarPos(s.name, self.window) for s in SETTINGS}

    def set(self, values: dict[str, int]) -> None:
        for s in SETTINGS:
            cv2.setTrackbarPos(s.name, self.window, values[s.name])
