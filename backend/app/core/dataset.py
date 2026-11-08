"""
Dataset recording and replay (separates acquisition from estimation, as the
handout recommends, so the same run can be re-processed while tuning).

Layout of storage/datasets/<name>/
    meta.json        calibration, device, marker size, notes
    frames.csv       idx, t_ms (phone clock), file
    frames/000000.jpg
    imu.csv          t_ms, ax, ay, az [m/s^2], gx, gy, gz [rad/s]   (phone body frame)
    waypoints.csv    frame_idx, t_ms, x, y, z   (surveyed ground-truth floor marks)
"""
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np


class DatasetRecorder:
    def __init__(self, root):
        self.root = Path(root)
        self.active = False
        self.dir = None

    def start(self, meta):
        name = time.strftime("run_%Y%m%d_%H%M%S")
        self.dir = self.root / name
        (self.dir / "frames").mkdir(parents=True, exist_ok=True)
        (self.dir / "meta.json").write_text(json.dumps({**meta, "created": time.strftime("%Y-%m-%d %H:%M:%S")},
                                                       indent=2))
        self._f = open(self.dir / "frames.csv", "w", newline="")
        self._i = open(self.dir / "imu.csv", "w", newline="")
        self._w = open(self.dir / "waypoints.csv", "w", newline="")
        self.fw, self.iw, self.ww = csv.writer(self._f), csv.writer(self._i), csv.writer(self._w)
        self.fw.writerow(["idx", "t_ms", "file"])
        self.iw.writerow(["t_ms", "ax", "ay", "az", "gx", "gy", "gz"])
        self.ww.writerow(["frame_idx", "t_ms", "x", "y", "z"])
        self.n_frames = 0
        self.n_imu = 0
        self.active = True
        return name

    def add_frame(self, t_ms, jpeg_bytes):
        if not self.active:
            return
        fn = f"{self.n_frames:06d}.jpg"
        (self.dir / "frames" / fn).write_bytes(jpeg_bytes)
        self.fw.writerow([self.n_frames, f"{t_ms:.3f}", fn])
        self.n_frames += 1

    def add_imu(self, t_ms, acc, gyro):
        if not self.active:
            return
        self.iw.writerow([f"{t_ms:.3f}", *[f"{v:.5f}" for v in acc], *[f"{v:.6f}" for v in gyro]])
        self.n_imu += 1

    def add_waypoint(self, t_ms, point):
        if not self.active:
            return
        p = point if point is not None else ["", "", ""]
        self.ww.writerow([self.n_frames, f"{t_ms:.3f}", *p])

    def stop(self):
        if not self.active:
            return None
        for f in (self._f, self._i, self._w):
            f.close()
        self.active = False
        return {"name": self.dir.name, "frames": self.n_frames, "imu": self.n_imu}

    def status(self):
        return {"active": self.active, "name": self.dir.name if self.dir else None,
                "frames": getattr(self, "n_frames", 0), "imu": getattr(self, "n_imu", 0)}


def list_datasets(root):
    out = []
    for d in sorted(Path(root).glob("*/meta.json")):
        meta = json.loads(d.read_text())
        n = sum(1 for _ in open(d.parent / "frames.csv")) - 1 if (d.parent / "frames.csv").exists() else 0
        out.append({"name": d.parent.name, "frames": n, "created": meta.get("created"),
                    "device": meta.get("device", "")[:60]})
    return out


class DatasetReader:
    def __init__(self, path):
        self.dir = Path(path)
        self.meta = json.loads((self.dir / "meta.json").read_text())
        with open(self.dir / "frames.csv") as f:
            self.frames = [(int(r["idx"]), float(r["t_ms"]), r["file"]) for r in csv.DictReader(f)]
        with open(self.dir / "imu.csv") as f:
            self.imu = [(float(r["t_ms"]) / 1000.0,
                         np.array([float(r["ax"]), float(r["ay"]), float(r["az"])]),
                         np.array([float(r["gx"]), float(r["gy"]), float(r["gz"])])) for r in csv.DictReader(f)]
        self.waypoints = {}
        wp = self.dir / "waypoints.csv"
        if wp.exists():
            with open(wp) as f:
                for r in csv.DictReader(f):
                    pt = None if r["x"] == "" else [float(r["x"]), float(r["y"]), float(r["z"])]
                    self.waypoints[int(r["frame_idx"])] = pt

    def __len__(self):
        return len(self.frames)

    def iterate(self):
        """Yields (t_s, image_bgr, imu_samples, waypoint_or_None, has_waypoint)."""
        k = 0
        t_prev = -1e18
        for idx, t_ms, fn in self.frames:
            t = t_ms / 1000.0
            samples = []
            while k < len(self.imu) and self.imu[k][0] <= t:
                if self.imu[k][0] > t_prev:
                    samples.append(self.imu[k])
                k += 1
            t_prev = t
            img = cv2.imread(str(self.dir / "frames" / fn))
            if img is None:
                continue
            yield t, img, samples, self.waypoints.get(idx), idx in self.waypoints
