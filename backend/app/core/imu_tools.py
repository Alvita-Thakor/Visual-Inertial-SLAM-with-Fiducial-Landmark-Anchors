"""
Real-phone IMU helpers.

GyroAxisResolver
    Browsers disagree on DeviceMotionEvent.rotationRate: the W3C spec says
    beta = rate about x, gamma = about y, alpha = about z, but Chromium on Android
    reports alpha/beta/gamma about x/y/z.  A wrong order makes the integrated
    orientation meaningless (gravity then leaks into the horizontal acceleration).
    The resolver checks the three cyclic axis orders against the accelerometer:
    between two "quiet" moments (|a| ~ g, low variance) each candidate's integrated
    gyro rotation must carry the first gravity direction onto the second.  The
    candidate with consistently small error is locked in.

StepDetector
    Causal step detector for pedestrian dead-reckoning (PDR): |a| is low-pass
    filtered (two cascaded 1st-order sections, ~3 Hz); a step is a local maximum
    that rises > `thr` above the running mean of |a|, with prominence > `thr` over
    the minimum since the previous step, at least 0.33 s after it.
    Walking speed = step length / step period; it drops to 0 when steps stop, so
    small hand motions do not move the estimate.
"""
from collections import deque

import numpy as np
from scipy.spatial.transform import Rotation

# candidate permutations: corrected = sent[perm]
GYRO_CANDIDATES = {"as_sent": [0, 1, 2], "cyc_fwd": [1, 2, 0], "cyc_back": [2, 0, 1]}


class GyroAxisResolver:
    def __init__(self):
        self.reset()

    def reset(self):
        self.locked = None                 # name of the locked candidate
        self.errors = {k: [] for k in GYRO_CANDIDATES}
        self.R = {k: np.eye(3) for k in GYRO_CANDIDATES}
        self._win = deque(maxlen=24)        # recent |a| for quiet detection
        self._accs = deque(maxlen=24)
        self._g_ref = None
        self._last_t = None
        self.bias = np.zeros(3)
        self._still = []

    @property
    def perm(self):
        return GYRO_CANDIDATES[self.locked or "as_sent"]

    def apply(self, g):
        return np.asarray(g, float)[self.perm]

    def feed(self, t, acc, gyro):
        if self.locked is not None:
            return
        acc, gyro = np.asarray(acc, float), np.asarray(gyro, float)
        dt = 0.0 if self._last_t is None else float(np.clip(t - self._last_t, 0, 0.05))
        self._last_t = t
        self._win.append(np.linalg.norm(acc))
        self._accs.append(acc)
        if np.linalg.norm(gyro) < 0.03:
            self._still.append(gyro)
            self.bias = np.mean(self._still[-200:], axis=0)
        for k, p in GYRO_CANDIDATES.items():
            self.R[k] = self.R[k] @ Rotation.from_rotvec((gyro - self.bias)[p] * dt).as_matrix()
        if len(self._win) < self._win.maxlen:
            return
        w = np.array(self._win)
        if w.std() > 0.12 or abs(w.mean() - 9.81) > 0.5:
            return
        g_now = np.mean(self._accs, axis=0)
        if self._g_ref is None:
            self._reset_ref(g_now)
            return
        rot = np.degrees(np.arccos(np.clip(np.dot(self._unit(self._g_ref), self._unit(g_now)), -1, 1)))
        if rot > 20.0:
            for k in GYRO_CANDIDATES:
                pred = self.R[k].T @ self._g_ref
                self.errors[k].append(np.degrees(np.arccos(np.clip(
                    np.dot(self._unit(pred), self._unit(g_now)), -1, 1))))
            means = {k: np.mean(v) for k, v in self.errors.items()}
            best = min(means, key=means.get)
            others = [v for k, v in means.items() if k != best]
            if len(self.errors[best]) >= 1 and means[best] < 8.0 and min(others) > 3 * means[best] + 5:
                self.locked = best
        if rot > 20.0 or rot < 3.0:
            self._reset_ref(g_now)

    def _reset_ref(self, g):
        self._g_ref = g
        self.R = {k: np.eye(3) for k in GYRO_CANDIDATES}

    @staticmethod
    def _unit(v):
        return v / max(np.linalg.norm(v), 1e-9)

    def status(self):
        return {"locked": self.locked,
                "errors": {k: (round(float(np.mean(v)), 1) if v else None) for k, v in self.errors.items()}}


class StepDetector:
    def __init__(self, step_length=0.65, thr=0.4, min_interval=0.33):
        self.step_length = step_length
        self.thr = thr
        self.min_interval = min_interval
        self.reset()

    def reset(self):
        self.f1 = self.f2 = None
        self.mean = 9.81
        self.prev = deque(maxlen=3)        # (t, filtered)
        self.min_since = 1e9
        self.steps = []
        self.last_t = None

    def feed(self, t, acc):
        a = float(np.linalg.norm(acc))
        dt = 0.016 if self.last_t is None else float(np.clip(t - self.last_t, 1e-3, 0.1))
        self.last_t = t
        tau = 1.0 / (2 * np.pi * 3.0)
        al = dt / (tau + dt)
        self.f1 = a if self.f1 is None else self.f1 + al * (a - self.f1)
        self.f2 = self.f1 if self.f2 is None else self.f2 + al * (self.f1 - self.f2)
        self.mean += (dt / (2.0 + dt)) * (a - self.mean)
        self.prev.append((t, self.f2))
        self.min_since = min(self.min_since, self.f2)
        if len(self.prev) == 3:
            (t0, y0), (t1, y1), (t2, y2) = self.prev
            if y1 > y0 and y1 >= y2 and y1 - self.mean > self.thr and y1 - self.min_since > self.thr:
                if not self.steps or t1 - self.steps[-1] >= self.min_interval:
                    self.steps.append(t1)
                    self.min_since = y1
                    if len(self.steps) > 50:
                        self.steps = self.steps[-50:]

    def speed(self, t):
        """Walking speed (m/s) at time t; 0 if not walking."""
        if len(self.steps) < 2:
            return 0.0
        period = float(np.clip(self.steps[-1] - self.steps[-2], 0.35, 1.6))
        if t - self.steps[-1] > max(1.2, 1.5 * period):
            return 0.0
        return self.step_length / period

    @property
    def count(self):
        return len(self.steps)
