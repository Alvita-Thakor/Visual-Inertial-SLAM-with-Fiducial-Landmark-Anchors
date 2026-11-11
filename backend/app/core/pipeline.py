"""
Per-frame estimation pipeline shared by the live phone stream, dataset replay and
the synthetic experiments (so all three exercise exactly the same code):

    frame_k, IMU(t_{k-1}, t_k]
        -> ArUco detection + IPPE pose          (aruco_tracker)
        -> KLT optical flow + Essential matrix  (vio_estimator.VisualOdometry)
        -> IMU propagation + VO fusion          (vio_baseline, vio_slam)
        -> anchor / landmark / loop closure / relocalisation   (graph_slam)
        -> metrics + state packet for the dashboards
"""
import time
from collections import deque

import cv2
import numpy as np

from .aruco_tracker import ArucoTracker
from .calibration import CameraCalibration, CheckerboardCalibrator, ImuBiasCalibrator
from .graph_slam import FrameNode, GraphSLAM
from .imu_tools import GyroAxisResolver
from .metrics import compute_metrics, error_series
from .se3 import quat_xyzw
from .vio_estimator import VIOEstimator, VisualOdometry


def _pose(T):
    return {"p": T[:3, 3].round(4).tolist(), "q": [round(v, 5) for v in quat_xyzw(T[:3, :3])],
            "R": T[:3, :3].round(4).tolist()}


def _wp(f):
    gt = None if np.isnan(f.waypoint).any() else np.round(f.waypoint, 3).tolist()
    return [f.T[:3, 3].round(3).tolist(), f.T_base[:3, 3].round(3).tolist(), gt]


class SlamPipeline:
    def __init__(self, calib: CameraCalibration = None, imu_calib: ImuBiasCalibrator = None, source="idle",
                 speed_source="pdr", max_marker_id=9):
        self.calib = calib or CameraCalibration()
        self.imu_calib = imu_calib or ImuBiasCalibrator()
        self.tracker = ArucoTracker()
        self.vo = VisualOdometry()
        self.speed_source = speed_source
        sl = getattr(self.calib, "step_length", 0.65)
        self.vio_base = VIOEstimator(self.calib.R_C_I, "baseline", speed_source=speed_source, step_length=sl)
        self.vio_slam = VIOEstimator(self.calib.R_C_I, "slam", speed_source=speed_source, step_length=sl)
        self.gyro_axes = GyroAxisResolver()
        # only IDs we printed are accepted (texture can decode as random 4x4 IDs)
        self.valid_ids = set(range(max_marker_id + 1))
        self.slam = GraphSLAM()
        self.checker = CheckerboardCalibrator()
        self.source = source
        self.gt_landmarks = None
        self.room = None             # simulator room box (for drawing)
        self.waypoints = []          # surveyed floor points [[x,y,z],...]
        self.reset()

    # ------------------------------------------------------------------ control
    def reset(self, keep_map=False, reloc=False):
        saved = self.slam.map_dict() if keep_map else None
        self.slam.reset()
        if saved and saved["landmarks"]:
            self.slam.load_map(saved, reloc=reloc)
        self.vo.reset()
        for v in (self.vio_base, self.vio_slam):
            v.set_extrinsics(self.calib.R_C_I)
            v.step_length = getattr(self.calib, "step_length", 0.65)
            v.reset()
            if self.imu_calib.calibrated:
                v.set_biases(self.imu_calib.accel_bias, self.imu_calib.gyro_bias)
        self.tracker.reset_stats()
        self.gyro_axes.reset()
        self._seen = {}              # marker id -> consecutive frames detected
        self.frame_idx = 0
        self.last_t = None
        self.t0 = None
        self._proc_times = deque(maxlen=30)
        self._frame_times = deque(maxlen=30)
        self._pending_waypoint = None
        self.waypoint_idx = 0
        self._sent_rev = -1
        self.last_metrics = {}
        self.last_imu = None
        self.last_dets = []
        self.image_size = (640, 480)

    def load_map(self, d, reloc=True):
        self.reset()
        self.slam.load_map(d, reloc=reloc)

    def request_waypoint(self, point=None):
        if point is None:
            if self.waypoint_idx < len(self.waypoints):
                point = self.waypoints[self.waypoint_idx]
            self.waypoint_idx += 1
        self._pending_waypoint = point if point is not None else "unsurveyed"

    # ------------------------------------------------------------------ process
    def process(self, t, img, imu, gt=None, annotate=True, t_wall_ms=None):
        t_start = time.perf_counter()
        h, w = img.shape[:2]
        self.image_size = (w, h)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        K = self.calib.K_for(w, h)
        D = self.calib.D()
        if self.t0 is None:
            self.t0 = t
        dt = 0.0 if self.last_t is None else max(t - self.last_t, 1e-3)
        self.last_t = t

        # resolve the browser's gyro axis order, then use the corrected samples
        was_locked = self.gyro_axes.locked
        for s_t, a, g in imu:
            self.gyro_axes.feed(s_t, a, g)
        if self.gyro_axes.locked and not was_locked and imu:
            acc = np.mean([s[1] for s in imu], axis=0)
            for v in (self.vio_base, self.vio_slam):
                v.relevel(acc)
        imu = [(s_t, a, self.gyro_axes.apply(g)) for s_t, a, g in imu]
        for _, a, g in imu:
            self.imu_calib.feed(a, g)
        if imu:
            self.last_imu = imu[-1]

        raw = self.tracker.detect(gray, K, D, self.calib.marker_size, valid_ids=self.valid_ids)
        # a marker not yet in the map must be seen in >= 2 of the last 4 frames before
        # it can anchor the world or become a landmark (rejects one-frame false positives
        # but tolerates flickering detections in poor light)
        for d in raw:
            self._seen.setdefault(d.id, deque(maxlen=4))
        for i, q in self._seen.items():
            q.append(i in {d.id for d in raw})
        dets = [d for d in raw if d.id in self.slam.landmarks or sum(self._seen[d.id]) >= 2]

        # gyro rotation prior for VO parallax test:  C2_R_C1 = (C1_R_C2)^T
        R_prior = None
        if len(imu) > 1:
            Rg = np.eye(3)
            for i in range(1, len(imu)):
                d_t = imu[i][0] - imu[i - 1][0]
                Rg = Rg @ cv2.Rodrigues(((imu[i][2] - self.vio_base.bg) * d_t).reshape(3, 1))[0]
            R_c1c2 = self.calib.R_C_I @ Rg @ self.calib.R_C_I.T
            R_prior = R_c1c2.T
        vo = self.vo.process(gray, K, R_prior)

        self.vio_base.step(imu, vo, t)
        self.vio_slam.step(imu, vo, t)

        self.slam.K, self.slam.D, self.slam.marker_size = K, D, self.calib.marker_size
        f = FrameNode(self.frame_idx, t - self.t0)
        f.gt = gt
        f.T_base = self.vio_base.T_W_C
        res = self.slam.process(f, self.vio_slam.T_W_C, dets, self.vio_slam, self.vio_base, dt,
                                t_wall_ms=t_wall_ms)
        f.T_base = self.vio_base.T_W_C
        if self._pending_waypoint is not None:
            wp = self._pending_waypoint
            f.waypoint = np.full(3, np.nan) if isinstance(wp, str) else np.asarray(wp, float)
            self.slam._event(f"Waypoint #{self.waypoint_idx} logged at frame {f.idx}"
                             + ("" if isinstance(wp, str) else f" (gt {np.round(f.waypoint, 2).tolist()})"))
            self._pending_waypoint = None
        self.frame_idx += 1
        self.last_dets = dets

        cb_corners = self.checker.try_add(gray) if self.checker.active else None

        proc_ms = (time.perf_counter() - t_start) * 1000.0
        self._proc_times.append(proc_ms)
        self._frame_times.append(time.perf_counter())

        jpeg = None
        if annotate:
            vis = img.copy() if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            VisualOdometry.draw(vis, vo)
            ArucoTracker.draw(vis, dets, K, D, self.calib.marker_size, res["roles"])
            if cb_corners is not None:
                cv2.drawChessboardCorners(vis, self.checker.pattern, cb_corners, True)
            col = {"ARUCO_LOCK": (0, 220, 0), "VIO_ONLY": (0, 200, 255), "RELOCALIZED": (255, 140, 0)}.get(
                res["mode"], (180, 180, 180))
            cv2.rectangle(vis, (0, 0), (w, 22), (20, 20, 20), -1)
            cv2.putText(vis, f"{res['mode']}  markers:{len(dets)}  KLT:{vo['tracked']} in:{vo['inliers']}"
                             f"  {proc_ms:.0f}ms", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
            ok, buf = cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 70])
            jpeg = buf.tobytes() if ok else None
        return self._packet(f, res, dets, vo, proc_ms), jpeg

    # ------------------------------------------------------------------ output
    def fps(self):
        if len(self._frame_times) < 2:
            return 0.0
        span = self._frame_times[-1] - self._frame_times[0]
        return (len(self._frame_times) - 1) / span if span > 0 else 0.0

    def trajectories(self):
        fr = self.slam.frames
        return {
            "slam": [np.round(f.T[:3, 3], 3).tolist() for f in fr],
            "base": [np.round(f.T_base[:3, 3], 3).tolist() for f in fr],
            "gt": [np.round(f.gt[:3, 3], 3).tolist() for f in fr if f.gt is not None],
            "modes": [f.mode[0] for f in fr],
            "waypoints": [_wp(f) for f in fr if f.waypoint is not None],
            "loops": [np.round(f.T[:3, 3], 3).tolist() for f in fr if f.loop],
            "errors": error_series(self.slam, every=2),
        }

    def snapshot(self):
        p = {"type": "snapshot", "source": self.source, "rev": self.slam.rev,
             "traj": self.trajectories(), "landmarks": [l.to_dict() for l in self.slam.landmarks.values()],
             "metrics": self.last_metrics, "events": list(self.slam.events),
             "gt_landmarks": self._gt_lm_list(), "room": self.room, "calib": self.calib.to_dict(*self.image_size),
             "imu_calib": self.imu_calib.to_dict()}
        return p

    def _gt_lm_list(self):
        if not self.gt_landmarks:
            return []
        return [{"id": k, "p": T[:3, 3].round(3).tolist(), "R": T[:3, :3].round(4).tolist()}
                for k, T in self.gt_landmarks.items()]

    def _packet(self, f, res, dets, vo, proc_ms):
        perf = {"fps": round(self.fps(), 1), "proc_ms": round(float(np.mean(self._proc_times)), 1)}
        if f.idx % 5 == 0 or res["loop"] or f.idx < 3:
            self.last_metrics = compute_metrics(self.slam, self.tracker, self.gt_landmarks, perf)
        else:
            self.last_metrics.update(perf)
        pkt = {
            "type": "state", "source": self.source, "frame": f.idx, "t": round(f.t, 3),
            "mode": res["mode"], "rev": self.slam.rev,
            "pose": _pose(f.T), "base_pose": _pose(f.T_base),
            "gt_pose": _pose(f.gt) if f.gt is not None else None,
            "detections": [d.to_dict() for d in dets], "roles": {str(k): v for k, v in res["roles"].items()},
            "image_size": list(self.image_size),
            "landmarks": [l.to_dict() for l in self.slam.landmarks.values()],
            "vo": {"tracked": vo["tracked"], "inliers": vo["inliers"], "parallax": round(vo["parallax"], 2),
                   "valid": bool(vo["valid"])},
            "vio": {"speed": round(float(np.linalg.norm(self.vio_slam.v)), 3),
                    "ba": self.vio_slam.ba.round(4).tolist(), "bg": self.vio_slam.bg.round(5).tolist(),
                    "stationary": bool(self.vio_slam.stationary),
                    "steps": self.vio_slam.steps.count, "speed_source": self.speed_source,
                    "gyro_axes": self.gyro_axes.locked,
                    "sigma_p": round(float(np.sqrt(max(self.slam.P, 0))), 4)},
            "imu": None if self.last_imu is None else {
                "acc": np.round(self.last_imu[1], 3).tolist(), "gyro": np.round(self.last_imu[2], 4).tolist()},
            "metrics": self.last_metrics,
            "events": list(self.slam.events),
            "checker": self.checker.status() if self.checker.active or self.checker.img_points else None,
            "imu_calib": self.imu_calib.to_dict() if self.imu_calib.collecting is False else {"collecting": True},
            "loop": bool(res["loop"]),
        }
        if self._sent_rev != self.slam.rev:
            pkt["traj_full"] = self.trajectories()
            self._sent_rev = self.slam.rev
        else:
            e = None
            if f.gt is not None and f.mode not in ("INIT", "RELOC_SEARCH"):
                e = [round(f.t, 3), round(float(np.linalg.norm(f.T[:3, 3] - f.gt[:3, 3])), 4),
                     round(float(np.linalg.norm(f.T_base[:3, 3] - f.gt[:3, 3])), 4)]
            pkt["traj_pt"] = {"slam": f.T[:3, 3].round(3).tolist(), "base": f.T_base[:3, 3].round(3).tolist(),
                              "gt": None if f.gt is None else f.gt[:3, 3].round(3).tolist(),
                              "mode": f.mode[0], "err": e,
                              "waypoint": None if f.waypoint is None else _wp(f)}
        return pkt
