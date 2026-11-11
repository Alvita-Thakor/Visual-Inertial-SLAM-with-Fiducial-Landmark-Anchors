"""
Sensor calibration.

* CameraCalibration  - pinhole intrinsics K = [[fx,0,cx],[0,fy,cy],[0,0,1]] plus
                       distortion D (k1,k2,p1,p2,k3).  K is stored together with
                       the resolution it was estimated at and is rescaled to the
                       actual frame size (phones may stream 640x480 or 480x640).
* CheckerboardCalibrator - collects chessboard views from the live stream and
                       runs cv2.calibrateCamera (Zhang's method).
* ImuBiasCalibrator  - phone held still for ~3 s: gyro bias = mean(gyro),
                       accel bias = mean(acc) - g * mean(acc)/|mean(acc)|.
"""
import json
import time
from pathlib import Path

import cv2
import numpy as np

from .se3 import R_C_I_FRONT, R_C_I_REAR

G = 9.80665


class CameraCalibration:
    def __init__(self):
        self.ref_w = None  # resolution K was estimated at (None -> FOV default)
        self.ref_h = None
        self.fx = self.fy = self.cx = self.cy = None
        self.dist = np.zeros(5)
        self.marker_size = 0.15  # metres, black square edge
        self.default_focal_ratio = 0.78  # fx = ratio * max(w,h)  (~65 deg FOV on long side)
        self.rms = None
        self.source = "default"
        self.camera = "rear"  # rear / front (camera-IMU extrinsics)
        self.step_length = 0.65  # m, pedestrian dead-reckoning

    # ---- intrinsics -------------------------------------------------------
    def K_for(self, w, h):
        if self.ref_w is None or self.fx is None:
            f = self.default_focal_ratio * max(w, h)
            return np.array([[f, 0, w / 2.0], [0, f, h / 2.0], [0, 0, 1.0]])
        fx, fy, cx, cy, rw, rh = self.fx, self.fy, self.cx, self.cy, self.ref_w, self.ref_h
        if (w > h) != (rw > rh):  # portrait/landscape swap
            fx, fy, cx, cy, rw, rh = fy, fx, cy, cx, rh, rw
        sx, sy = w / rw, h / rh
        return np.array([[fx * sx, 0, cx * sx], [0, fy * sy, cy * sy], [0, 0, 1.0]])

    def D(self):
        return self.dist if self.source != "default" else np.zeros(5)

    @property
    def R_C_I(self):
        return R_C_I_FRONT if self.camera == "front" else R_C_I_REAR

    def set_manual(self, w, h, fx, fy, cx, cy, dist=None):
        self.ref_w, self.ref_h = int(w), int(h)
        self.fx, self.fy, self.cx, self.cy = float(fx), float(fy), float(cx), float(cy)
        if dist is not None:
            self.dist = np.asarray(dist, float).reshape(-1)[:5]
        self.source = "manual"

    def to_dict(self, w=640, h=480):
        K = self.K_for(w, h)
        return {
            "ref_w": self.ref_w, "ref_h": self.ref_h,
            "fx": self.fx, "fy": self.fy, "cx": self.cx, "cy": self.cy,
            "dist": self.dist.tolist(), "marker_size": self.marker_size,
            "rms": self.rms, "source": self.source, "camera": self.camera,
            "default_focal_ratio": self.default_focal_ratio, "step_length": self.step_length,
            "K_at": {"w": w, "h": h, "K": K.round(2).tolist()},
        }

    def from_dict(self, d):
        self.ref_w, self.ref_h = d.get("ref_w"), d.get("ref_h")
        self.fx, self.fy, self.cx, self.cy = d.get("fx"), d.get("fy"), d.get("cx"), d.get("cy")
        self.dist = np.asarray(d.get("dist", [0] * 5), float)
        self.marker_size = float(d.get("marker_size", 0.15))
        self.rms = d.get("rms")
        self.source = d.get("source", "default")
        self.camera = d.get("camera", "rear")
        self.default_focal_ratio = float(d.get("default_focal_ratio", 0.78))
        self.step_length = float(d.get("step_length", 0.65))
        return self

    def save(self, path):
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    def load(self, path):
        p = Path(path)
        if p.exists():
            self.from_dict(json.loads(p.read_text()))
        return self


class CheckerboardCalibrator:
    """Collects chessboard detections (inner corners `pattern`) and calibrates."""

    def __init__(self, pattern=(9, 6), square=0.025, min_interval=0.8, max_views=25):
        self.pattern = tuple(pattern)
        self.square = float(square)
        self.min_interval = min_interval
        self.max_views = max_views
        self.reset()

    def reset(self):
        self.active = False
        self.img_points = []
        self.size = None
        self._last = 0.0

    def try_add(self, gray):
        """Returns detected corners (for drawing) or None."""
        if not self.active or len(self.img_points) >= self.max_views:
            return None
        now = time.time()
        if now - self._last < self.min_interval:
            return None
        flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK
        ok, corners = cv2.findChessboardCorners(gray, self.pattern, flags)
        if not ok:
            return None
        crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), crit)
        self.img_points.append(corners)
        self.size = (gray.shape[1], gray.shape[0])
        self._last = now
        return corners

    def compute(self, calib: CameraCalibration):
        if len(self.img_points) < 6:
            raise ValueError(f"need >= 6 chessboard views, have {len(self.img_points)}")
        objp = np.zeros((self.pattern[0] * self.pattern[1], 3), np.float32)
        objp[:, :2] = np.mgrid[0:self.pattern[0], 0:self.pattern[1]].T.reshape(-1, 2) * self.square
        obj = [objp] * len(self.img_points)
        rms, K, D, _, _ = cv2.calibrateCamera(obj, self.img_points, self.size, None, None)
        w, h = self.size
        calib.set_manual(w, h, K[0, 0], K[1, 1], K[0, 2], K[1, 2], D.reshape(-1))
        calib.rms = float(rms)
        calib.source = "checkerboard"
        self.active = False
        return {"rms_px": float(rms), "views": len(self.img_points), "K": K.tolist(), "D": D.reshape(-1).tolist()}

    def status(self):
        return {"active": self.active, "views": len(self.img_points), "pattern": self.pattern, "square": self.square}


class ImuBiasCalibrator:
    def __init__(self):
        self.gyro_bias = np.zeros(3)
        self.accel_bias = np.zeros(3)
        self.gyro_std = None
        self.accel_std = None
        self.calibrated = False
        self._collect = None
        self._t_end = 0.0
        self.duration = 3.0

    def start(self, duration=3.0):
        self.duration = duration
        self._collect = []
        self._t_end = time.time() + duration

    @property
    def collecting(self):
        return self._collect is not None

    def feed(self, acc, gyro):
        if self._collect is None:
            return None
        self._collect.append((np.asarray(acc, float), np.asarray(gyro, float)))
        if time.time() >= self._t_end:
            return self.finish()
        return None

    def finish(self):
        data = self._collect or []
        self._collect = None
        if len(data) < 20:
            return {"ok": False, "error": f"only {len(data)} IMU samples received"}
        acc = np.array([d[0] for d in data])
        gyr = np.array([d[1] for d in data])
        a_mean = acc.mean(0)
        self.gyro_bias = gyr.mean(0)
        self.accel_bias = a_mean - G * a_mean / np.linalg.norm(a_mean)
        self.gyro_std = gyr.std(0)
        self.accel_std = acc.std(0)
        self.calibrated = True
        return {"ok": True, **self.to_dict(), "samples": len(data)}

    def to_dict(self):
        return {
            "calibrated": self.calibrated,
            "gyro_bias": self.gyro_bias.round(5).tolist(),
            "accel_bias": self.accel_bias.round(4).tolist(),
            "gyro_std": None if self.gyro_std is None else self.gyro_std.round(5).tolist(),
            "accel_std": None if self.accel_std is None else self.accel_std.round(4).tolist(),
        }
