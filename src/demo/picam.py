"""Raspberry Pi camera as a frame source, with the same read() / isOpened() / release() as cv2.VideoCapture.

Two ways to reach it:
- "picam": the script runs on the Pi itself, frames come from Picamera2 (libcamera). OpenCV cannot read the
  Pi camera through /dev/video*, so this is the only way on the Pi.
- "pi" or "ssh://user@host": the script runs on the PC, the Pi streams MJPEG over SSH with rpicam-vid
  (key login needed: ssh user@host must work without a password). "pi" is the bench Pi, admin@pi5-bench.local,
  or the TRAFFICBOT_PI environment variable.
Over SSH the frames are JPEG-compressed by the Pi (quality --quality, default 90), so the model sees a slightly
different image than on the robot; the network adds latency that is not in the latency numbers.
"""

from __future__ import annotations

import os
import subprocess
import threading
from collections import deque

import cv2
import numpy as np

DEFAULT_PI = os.environ.get("TRAFFICBOT_PI", "admin@pi5-bench.local")


def is_pi_source(src: str) -> bool:
    return src == "picam" or src == "pi" or src.startswith("ssh://")


def open_pi_source(src: str, width: int, height: int, fps: int = 30, quality: int = 90):
    if src == "picam":
        return Picamera2Capture(width, height, fps)
    target = DEFAULT_PI if src == "pi" else src[len("ssh://"):]
    return SSHCameraCapture(target, width, height, fps, quality)


class Picamera2Capture:
    """Local Pi camera through Picamera2 (run on the Pi)."""

    def __init__(self, width: int, height: int, fps: int):
        self.cam = None
        try:
            from picamera2 import Picamera2
        except ImportError:
            print("picamera2 not found: sudo apt install python3-picamera2 (and create the venv with "
                  "--system-site-packages so it is visible)")
            return
        cam = Picamera2()
        # RGB888 is B, G, R in memory: already OpenCV's BGR order.
        cfg = cam.create_video_configuration(main={"size": (width, height), "format": "RGB888"},
                                             controls={"FrameRate": fps})
        cam.configure(cfg)
        cam.start()
        self.cam = cam

    def isOpened(self) -> bool:
        return self.cam is not None

    def read(self):
        if self.cam is None:
            return False, None
        return True, self.cam.capture_array("main")

    def release(self):
        if self.cam is not None:
            self.cam.stop()
            self.cam.close()
            self.cam = None


class SSHCameraCapture:
    """Pi camera streamed as MJPEG over SSH (run on the PC). Keeps only the newest frame, so a slow model
    does not fall behind the camera."""

    def __init__(self, target: str, width: int, height: int, fps: int, quality: int):
        cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", target,
               f"rpicam-vid -t 0 -n --codec mjpeg --quality {quality} --width {width} --height {height} "
               f"--framerate {fps} -o -"]
        self.target = target
        self.proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                     bufsize=0)
        self.errors: deque[str] = deque(maxlen=15)
        self.frame: bytes | None = None
        self.seq = 0  # number of the newest frame
        self.done = False
        self.cond = threading.Condition()
        self.last = 0  # number of the frame read() returned last
        threading.Thread(target=self._read_stdout, daemon=True).start()
        threading.Thread(target=self._read_stderr, daemon=True).start()
        with self.cond:  # wait for the first frame (SSH login + camera start take a few seconds)
            self.cond.wait_for(lambda: self.seq or self.done, timeout=20)
        if not self.seq:
            self._report()

    def _read_stdout(self):
        buf = bytearray()
        out = self.proc.stdout
        while True:
            chunk = out.read(65536)
            if not chunk:
                break
            buf += chunk
            # Each frame is a whole JPEG: FFD8 ... FFD9. Keep the newest complete one.
            newest = None
            while True:
                start = buf.find(b"\xff\xd8")
                if start < 0:
                    buf.clear()
                    break
                end = buf.find(b"\xff\xd9", start + 2)
                if end < 0:
                    del buf[:start]
                    break
                newest = bytes(buf[start:end + 2])
                del buf[:end + 2]
            if newest is not None:
                with self.cond:
                    self.frame = newest
                    self.seq += 1
                    self.cond.notify_all()
        with self.cond:
            self.done = True
            self.cond.notify_all()

    def _read_stderr(self):
        for line in iter(self.proc.stderr.readline, b""):
            self.errors.append(line.decode(errors="replace").rstrip())

    def _report(self):
        print(f"Pi camera stream from ssh {self.target} stopped or did not start. Last messages:")
        for line in self.errors:
            print("  " + line)

    def isOpened(self) -> bool:
        return self.seq > 0

    def read(self):
        with self.cond:
            self.cond.wait_for(lambda: self.seq != self.last or self.done, timeout=5)
            if self.seq == self.last:
                if self.done:
                    self._report()
                return False, None
            self.last, data = self.seq, self.frame
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        return img is not None, img

    def release(self):
        if self.proc.poll() is None:
            self.proc.terminate()  # closes the SSH session; rpicam-vid stops when its output pipe closes
            try:
                self.proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.proc.kill()
