"""
Synthetic room + the five Section-8 experiments.

A 4 m x 5 m x 2.7 m room is rendered with genuine DICT_4X4_50 marker textures on
the walls (plane-induced homographies H = K [R u, R v, R o + t] + cv2.warpPerspective,
with near-plane polygon clipping).  Ground-truth camera motion is a smooth walk;
a 100 Hz IMU (gyro + specific force, with white noise and constant biases) is
synthesised from it.  Every frame goes through the *same* SlamPipeline as the
live phone stream, so the experiments exercise the real estimator.

World frame = frame of marker 0 (centre of the back wall): x right, y up,
z into the room.  Floor at y = -1.3 m (camera ~1.3 m above the floor).

Run headless:   python -m app.core.experiment_simulator closed_loop
"""
import sys

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

from .calibration import CameraCalibration
from .se3 import R_C_I_REAR, inv_T, look_at_R_W_C, make_T, so3_log

G_VEC = np.array([0.0, -9.80665, 0.0])
ROOM = dict(x0=-2.0, x1=2.0, z0=0.0, z1=5.0, floor=-1.3, ceil=1.4)
SIM_W, SIM_H, SIM_F = 640, 480, 500.0
SIM_MARKER = 0.20
CAM_FPS = 15.0
IMU_HZ = 100.0


def _marker_T(p, normal):
    Z = np.asarray(normal, float)
    Y = np.array([0.0, 1.0, 0.0])
    X = np.cross(Y, Z)
    return make_T(np.column_stack([X, Y, Z]), p)


MARKERS = {
    0: _marker_T((0.0, 0.0, 0.0), (0, 0, 1)),
    1: _marker_T((1.3, 0.15, 0.003), (0, 0, 1)),
    2: _marker_T((1.997, 0.0, 1.4), (-1, 0, 0)),
    3: _marker_T((1.997, 0.1, 3.4), (-1, 0, 0)),
    4: _marker_T((1.0, 0.05, 4.997), (0, 0, -1)),
    5: _marker_T((-1.1, 0.1, 4.997), (0, 0, -1)),
    6: _marker_T((-1.997, 0.0, 3.5), (1, 0, 0)),
    7: _marker_T((-1.997, 0.1, 1.5), (1, 0, 0)),
}

#  name: (description, control points (x, z, yaw_deg), speed m/s, hidden markers, effects)
EXPERIMENTS = {
    "simple_path": ("Simple L-shaped path with frontal markers",
                    [(0.0, 3.2, 0), (0.0, 1.6, 0), (0.9, 1.6, 45), (0.9, 3.0, 90)], 0.6, [], None),
    "marker_loss": ("Marker-loss path: front & left markers removed, ~35 % of frames see no marker",
                    [(0.3, 1.8, 0), (0.3, 1.4, 0), (0.0, 2.2, 180), (0.0, 4.0, 180), (-1.0, 3.8, 200),
                     (-1.0, 3.0, 270), (-1.0, 2.0, 330), (-0.2, 1.8, 360)], 0.6, [4, 5, 6], None),
    "closed_loop": ("Closed loop around the room, sparse far side, returns to marker 0",
                    [(0.0, 1.6, 0), (1.1, 1.4, 70), (1.1, 3.8, 150), (-1.1, 3.8, 250), (-1.1, 1.4, 330),
                     (0.0, 1.6, 360)], 0.6, [3, 4, 5], None),
    "repeat_reloc": ("Repeat run: starts at an unknown pose, relocalises against the saved map",
                     [(0.6, 3.2, 180), (0.6, 3.0, 175), (0.8, 2.6, 95), (0.8, 1.8, 60), (0.0, 1.8, 0)],
                     0.5, [4, 5], None),
    "difficult_condition": ("Difficult: oblique views (>60 deg), fast motion, blur, low light, sensor noise",
                            [(0.0, 2.0, 0), (1.5, 1.0, 60), (1.5, 4.0, 145), (-1.5, 4.2, 250),
                             (-1.5, 1.0, 320), (0.0, 2.0, 360)], 1.0, [], "difficult"),
}
MAPPING_PATH = ([(0.0, 1.6, 0), (1.1, 1.4, 70), (1.1, 3.8, 150), (-1.1, 3.8, 250), (-1.1, 1.4, 330),
                 (0.0, 1.6, 360)], 0.6)


def sim_calibration():
    c = CameraCalibration()
    c.set_manual(SIM_W, SIM_H, SIM_F, SIM_F, SIM_W / 2, SIM_H / 2, np.zeros(5))
    c.marker_size = SIM_MARKER
    c.source = "simulator"
    return c


# ----------------------------------------------------------------- rendering
def _texture(w_px, h_px, seed, kind="wall"):
    rng = np.random.default_rng(seed)
    if kind == "floor":
        tex = np.full((h_px, w_px), 120, np.uint8)
        tile = 80
        for y in range(0, h_px, tile):
            for x in range(0, w_px, tile):
                if ((x // tile) + (y // tile)) % 2:
                    tex[y:y + tile, x:x + tile] = 95
    else:
        tex = np.full((h_px, w_px), int(rng.integers(160, 200)), np.uint8)
    for _ in range(int(w_px * h_px / 6000)):
        x, y = int(rng.integers(0, w_px)), int(rng.integers(0, h_px))
        c = int(rng.integers(30, 240))
        if rng.random() < 0.5:
            cv2.rectangle(tex, (x, y), (x + int(rng.integers(8, 70)), y + int(rng.integers(8, 70))), c, -1)
        else:
            cv2.circle(tex, (x, y), int(rng.integers(3, 25)), c, -1)
    noise = gaussian_filter1d(gaussian_filter1d(rng.normal(0, 25, (h_px, w_px)), 1.5, 0), 1.5, 1)
    return np.clip(tex.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def _marker_texture(mid):
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    m = cv2.aruco.generateImageMarker(d, mid, 120)  # 6 cells x 20 px (incl. black border)
    return cv2.copyMakeBorder(m, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)  # white quiet zone


def _clip_near(Pc, near=0.05):
    out = []
    n = len(Pc)
    for i in range(n):
        a, b = Pc[i], Pc[(i + 1) % n]
        ina, inb = a[2] > near, b[2] > near
        if ina:
            out.append(a)
        if ina != inb:
            s = (near - a[2]) / (b[2] - a[2])
            out.append(a + s * (b - a))
    return np.array(out)


class SyntheticRoom:
    def __init__(self, hidden=()):
        r = ROOM
        H = r["ceil"] - r["floor"]
        W = r["x1"] - r["x0"]
        D = r["z1"] - r["z0"]
        ppm = 150
        self.planes = []  # (origin, u, v, w_m, h_m, texture)

        def add(o, u, v, w, h, seed, kind="wall"):
            self.planes.append((np.array(o, float), np.array(u, float), np.array(v, float), w, h,
                                _texture(int(w * ppm), int(h * ppm), seed, kind)))
        add((r["x0"], r["ceil"], r["z0"]), (1, 0, 0), (0, -1, 0), W, H, 1)
        add((r["x1"], r["ceil"], r["z1"]), (-1, 0, 0), (0, -1, 0), W, H, 2)
        add((r["x0"], r["ceil"], r["z1"]), (0, 0, -1), (0, -1, 0), D, H, 3)
        add((r["x1"], r["ceil"], r["z0"]), (0, 0, 1), (0, -1, 0), D, H, 4)
        add((r["x0"], r["floor"], r["z0"]), (1, 0, 0), (0, 0, 1), W, D, 5, "floor")
        add((r["x0"], r["ceil"], r["z1"]), (1, 0, 0), (0, 0, -1), W, D, 6)
        self.markers = []
        for mid, T in MARKERS.items():
            if mid in hidden:
                continue
            tex = _marker_texture(mid)
            S = SIM_MARKER * tex.shape[0] / 120.0
            o = T @ np.array([-S / 2, S / 2, 0.0, 1.0])
            self.markers.append((o[:3], T[:3, 0], -T[:3, 1], S, S, tex))
        self.K = np.array([[SIM_F, 0, SIM_W / 2], [0, SIM_F, SIM_H / 2], [0, 0, 1]])

    def _draw_plane(self, canvas, T_C_W, plane):
        o, u, v, w, h, tex = plane
        R, t = T_C_W[:3, :3], T_C_W[:3, 3]
        corners = np.array([o, o + u * w, o + u * w + v * h, o + v * h])
        Pc = (R @ corners.T).T + t
        poly = _clip_near(Pc)
        if len(poly) < 3:
            return
        th, tw = tex.shape[:2]
        Hm = self.K @ np.column_stack([R @ u * (w / tw), R @ v * (h / th), R @ o + t])
        proj = (self.K @ poly.T).T
        pts = proj[:, :2] / proj[:, 2:3]
        pts = np.clip(pts, -4 * SIM_W, 4 * SIM_W)
        x0, y0 = np.floor(pts.min(0)).astype(int)
        x1, y1 = np.ceil(pts.max(0)).astype(int)
        x0, y0 = max(x0, 0), max(y0, 0)
        x1, y1 = min(x1, SIM_W), min(y1, SIM_H)
        if x1 <= x0 or y1 <= y0:
            return
        shift = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], float)
        warped = cv2.warpPerspective(tex, shift @ Hm, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_REPLICATE)
        mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillPoly(mask, [np.round((pts - [x0, y0]) * 16).astype(np.int32)], 255, cv2.LINE_8, 4)
        roi = canvas[y0:y1, x0:x1]
        np.copyto(roi, warped, where=mask.astype(bool))

    def render(self, T_W_C):
        T_C_W = inv_T(T_W_C)
        canvas = np.zeros((SIM_H, SIM_W), np.uint8)
        for p in self.planes:
            self._draw_plane(canvas, T_C_W, p)
        for m in self.markers:
            self._draw_plane(canvas, T_C_W, m)
        return canvas


# ------------------------------------------------------------ trajectories
def build_trajectory(ctrl, speed, imu_hz=IMU_HZ, t_still=1.5, turn_rate=70.0, seed=0):
    """Dense ground truth (t, W_T_C) at IMU rate from (x, z, yaw) control points."""
    pts, yaws = [], []
    dt = 1.0 / imu_hz

    def hold(n_sec, x, z, yaw):
        n = int(n_sec * imu_hz)
        pts.extend([(x, z)] * n)
        yaws.extend([yaw] * n)
    x, z, yaw = ctrl[0]
    hold(t_still, x, z, yaw)
    for (xa, za, ya), (xb, zb, yb) in zip(ctrl[:-1], ctrl[1:]):
        dist = np.hypot(xb - xa, zb - za)
        T = max(dist / speed, abs(yb - ya) / turn_rate, 0.4)
        n = int(T * imu_hz)
        s = np.linspace(0, 1, n, endpoint=False)
        for si in s:
            pts.append((xa + si * (xb - xa), za + si * (zb - za)))
            yaws.append(ya + si * (yb - ya))
    x, z, yaw = ctrl[-1]
    hold(1.0, x, z, yaw)
    P = np.array(pts, float)
    Y = np.radians(np.array(yaws, float))
    sig = 0.35 * imu_hz
    P = gaussian_filter1d(P, sig, axis=0, mode="nearest")
    Y = gaussian_filter1d(Y, sig, mode="nearest")
    n = len(P)
    t = np.arange(n) * dt
    sp = np.r_[0, np.linalg.norm(np.diff(P, axis=0), axis=1)] / dt
    walking = np.clip(sp / max(speed, 1e-3), 0, 1)
    phase = np.cumsum(walking) * dt * 2 * np.pi * 1.8
    y = 0.012 * np.sin(phase) * walking
    pitch = np.radians(-3.0 + 1.0 * np.sin(phase * 0.5) * walking)
    Ts = []
    for i in range(n):
        f = np.array([np.sin(Y[i]) * np.cos(pitch[i]), np.sin(pitch[i]), -np.cos(Y[i]) * np.cos(pitch[i])])
        Ts.append(make_T(look_at_R_W_C(f), (P[i, 0], y[i], P[i, 1])))
    return t, Ts


def synth_imu(t, Ts, rng, acc_bias, gyro_bias, acc_noise=0.06, gyro_noise=0.004, R_C_I=R_C_I_REAR):
    dt = t[1] - t[0]
    p = np.array([T[:3, 3] for T in Ts])
    v = np.gradient(p, dt, axis=0)
    a = np.gradient(v, dt, axis=0)
    a = gaussian_filter1d(a, 2, axis=0, mode="nearest")
    out = []
    for i in range(len(t)):
        R_WI = Ts[i][:3, :3] @ R_C_I
        j = min(i + 1, len(t) - 1)
        R_WI_n = Ts[j][:3, :3] @ R_C_I
        w = so3_log(R_WI.T @ R_WI_n) / dt if j != i else np.zeros(3)
        f = R_WI.T @ (a[i] - G_VEC)
        out.append((t[i], f + acc_bias + rng.normal(0, acc_noise, 3),
                    w + gyro_bias + rng.normal(0, gyro_noise, 3)))
    return out


def degrade(img, rng, yaw_rate):
    """Low light, sensor noise, motion blur (Experiment 5)."""
    f = img.astype(np.float32) * 0.35 + 6
    L = int(np.clip(abs(yaw_rate) * 9 + 3, 3, 15))
    k = np.zeros((L, L), np.float32)
    k[L // 2, :] = 1.0 / L
    f = cv2.filter2D(f, -1, k)
    f += rng.normal(0, 5, f.shape)
    return np.clip(f, 0, 255).astype(np.uint8)


class Experiment:
    def __init__(self, name, seed=7):
        if name == "mapping":
            ctrl, speed = MAPPING_PATH
            self.desc, hidden, self.effects = "Mapping pass (all markers)", [], None
        else:
            self.desc, ctrl, speed, hidden, self.effects = EXPERIMENTS[name]
        self.name = name
        self.rng = np.random.default_rng(seed)
        self.room = SyntheticRoom(hidden)
        self.t, self.Ts = build_trajectory(ctrl, speed)
        diff = self.effects == "difficult"
        self.imu = synth_imu(self.t, self.Ts, self.rng,
                             acc_bias=np.array([0.04, -0.03, 0.05]) * (1.5 if diff else 1.0),
                             gyro_bias=np.array([0.003, -0.004, 0.0025]) * (1.5 if diff else 1.0),
                             acc_noise=0.09 if diff else 0.06, gyro_noise=0.006 if diff else 0.004)
        self.visible_ids = [m for m in MARKERS if m not in hidden]
        self.gt_landmarks = {m: MARKERS[m] for m in self.visible_ids}
        self.duration = float(self.t[-1])
        self.n_frames = int(self.duration * CAM_FPS)

    def frames(self):
        """Yields (t, image_bgr, imu_samples_since_last_frame, gt_T_W_C)."""
        k_imu = 0
        n = len(self.t)
        prev_yaw = None
        for k in range(self.n_frames):
            tc = k / CAM_FPS
            samples = []
            while k_imu < n and self.t[k_imu] <= tc:
                samples.append(self.imu[k_imu])
                k_imu += 1
            i = min(int(round(tc * IMU_HZ)), n - 1)
            T = self.Ts[i]
            img = self.room.render(T)
            if self.effects == "difficult":
                fwd = T[:3, 2]
                yaw = np.arctan2(fwd[0], -fwd[2])
                rate = 0.0 if prev_yaw is None else (yaw - prev_yaw + np.pi) % (2 * np.pi) - np.pi
                prev_yaw = yaw
                img = degrade(img, self.rng, rate * CAM_FPS)
            else:
                img = np.clip(img.astype(np.int16) + self.rng.normal(0, 2, img.shape), 0, 255).astype(np.uint8)
            yield tc, cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), samples, T


def run_headless(name, pipeline=None, map_dict=None, verbose=True):
    from .pipeline import SlamPipeline
    exp = Experiment(name)
    pipe = pipeline or SlamPipeline(sim_calibration(), source=f"sim:{name}", speed_source="imu")
    pipe.gt_landmarks = exp.gt_landmarks
    if map_dict is not None:
        pipe.load_map(map_dict, reloc=True)
    for t, img, imu, gt in exp.frames():
        pipe.process(t, img, imu, gt=gt, annotate=False)
    from .metrics import compute_metrics
    m = compute_metrics(pipe.slam, pipe.tracker, exp.gt_landmarks, {"fps": round(pipe.fps(), 1)})
    if verbose:
        print(f"\n=== {name}: {exp.desc}  ({exp.n_frames} frames, {exp.duration:.1f}s)")
        for k, v in m.items():
            print(f"  {k:22s} {v}")
        for e in pipe.slam.events:
            print("   *", e["msg"])
    return pipe, m


if __name__ == "__main__":
    names = sys.argv[1:] or list(EXPERIMENTS)
    for nm in names:
        if nm == "repeat_reloc":
            mp, _ = run_headless("mapping", verbose=False)
            run_headless(nm, map_dict=mp.slam.map_dict())
        else:
            run_headless(nm)
