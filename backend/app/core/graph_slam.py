"""
ArUco-anchored SLAM back end.

The four marker roles from the handout:

1. ANCHOR      The first marker seen (preferably ID 0) defines the world frame,
               W := M_anchor.  Its pose is fixed to the identity.  At anchoring time
               the odometry frame is aligned to W with
                       W_T_Ck = W_T_Mi (Ck_T_Mi)^-1
               and the whole past trajectory (SLAM and baseline) is re-expressed.
2. LANDMARK    A previously unseen marker is initialised from the current camera
               pose        W_T_Mi = W_T_Ck Ck_T_Mi
               with covariance  P_cam + Lambda_ki, and refined afterwards with
               Kalman-weighted updates (leave-one-out camera pose when >= 2 markers
               are visible).
3. LOOP CLOSURE  A known marker re-observed after >= `loop_gap` frames of absence
               gives an unambiguous re-observation constraint.  The loop-closure
               residual ||p_pred - p_marker|| is logged and a nonlinear least-squares
               pose graph is solved (scipy.optimize.least_squares) over the window
               since that marker was last seen:
                   min_{X,L}  sum_k ||r_VIO(X_k, X_k+1)||^2_Sigma
                            + sum_(k,i) ||r_marker(X_k, L_i, z_ki)||^2_Lambda
                            + priors(first pose, landmarks)
               which spreads the accumulated VIO drift smoothly over the segment.
4. RELOCALISATION  With a saved map loaded, the first detection of any map marker
               snaps the odometry into the stored room frame; time-to-relocalise
               and relocalisation error are recorded.

Between marker detections the pose is predicted by the VIO (vio_slam) and the
marker measurements are fused with a Kalman gain K = P / (P + Lambda).
"""
import time
from collections import deque

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation

from .se3 import inv_T, make_T, project_to_SO3, rot_angle, rot_between, so3_exp, so3_log, twist_angle

E_Y = np.array([0.0, 1.0, 0.0])


class Landmark:
    def __init__(self, mid, T, var_p, var_r, frame_idx, source="slam", fixed=False):
        self.id = int(mid)
        self.T = T.copy()
        self.var_p = float(var_p)
        self.var_r = float(var_r)
        self.n_obs = 1
        self.first_frame = frame_idx
        self.last_seen = frame_idx
        self.source = source  # anchor | slam | map
        self.fixed = fixed

    def to_dict(self):
        return {
            "id": self.id, "p": self.T[:3, 3].round(4).tolist(),
            "R": self.T[:3, :3].round(5).tolist(),
            "sigma_p": round(float(np.sqrt(self.var_p)), 4),
            "n_obs": self.n_obs, "source": self.source, "fixed": self.fixed,
        }


class FrameNode:
    __slots__ = ("idx", "t", "T", "T_base", "T_rel", "obs", "gt", "mode", "waypoint", "loop")

    def __init__(self, idx, t):
        self.idx = idx
        self.t = t
        self.T = np.eye(4)
        self.T_base = np.eye(4)
        self.T_rel = np.eye(4)   # odometry increment inv(T_{k-1}) T_k (VIO only)
        self.obs = []            # (id, T_C_M, sigma_p, sigma_r)
        self.gt = None
        self.mode = "INIT"
        self.waypoint = None
        self.loop = False


class GraphSLAM:
    def __init__(self, anchor_id=0, loop_gap=15, max_keyframes=120, vertical_markers=True,
                 robust_loops=True):
        self.anchor_id = anchor_id
        # robust_loops=True  -> improved loop handling (added after the first real-room runs):
        #   (a) chi-square gate: a marker measurement that disagrees with the prediction
        #       by more than the combined uncertainty allows is rejected (unless the
        #       disagreement persists, which means the estimate itself is off);
        #   (b) a re-observation only counts as a loop closure after a real absence
        #       (>= loop_min_s seconds AND >= loop_min_dist metres walked);
        #   (c) after pose-graph optimisation, landmark variances come from their
        #       observations instead of being forced down to 3 cm.
        # robust_loops=False -> original behaviour (kept for the before/after comparison).
        self.robust_loops = robust_loops
        self.use_pgo = True             # False: loop closures logged but no pose-graph solve (ablation)
        self.loop_min_s = 2.0
        self.loop_min_dist = 1.0
        self.gate_chi2 = 11.34          # chi-square, 3 dof, 99 %
        self.gate_max_reject = 8        # accept anyway after this many consecutive rejections
        self.gate_floor = 0.15          # m, unmodelled motion (body sway / turning) in the gate
        self.gate_drift = 0.30          # m per m walked since the marker was last seen: drift of
                                        # step-counting VIO measured in the real marker-loss runs
        # markers taped upright on walls => marker y-axis = world 'up' (gravity)
        self.vertical_markers = vertical_markers
        self.anchor_max_dist = 2.5
        self.loop_gap = loop_gap
        self.max_keyframes = max_keyframes
        self.reset()

    def reset(self, keep_map=False):
        if not keep_map:
            self.landmarks = {}
        self.frames = []
        self.anchored = False
        self.reloc_mode = False
        self.reloc_start_t = None
        self.reloc_time_ms = None
        self.reloc_error_m = None
        self.reloc_wall_ms = None
        self.loop_closures = []     # dicts: frame, id, residual_before, residual_after, ms
        self.rejected = 0           # marker measurements rejected by the gate (frames)
        self.rejected_loops = 0     # loop-closure candidates rejected by the gate
        self._reject_streak = 0
        self.events = deque(maxlen=12)
        self.P = 0.0                # position variance of current camera (m^2)
        self.Pr = 0.0               # rotation variance (rad^2)
        self.rev = 0                # bumps when past trajectory changes
        self._vel_hist = deque(maxlen=30)
        self._first_det_frame = None
        self.last_opt_ms = None
        self.K = None
        self.D = np.zeros(5)
        self.marker_size = 0.15

    # ------------------------------------------------------------------ map io
    def map_dict(self):
        return {"anchor_id": self.anchor_id, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                "landmarks": [lm.to_dict() for lm in sorted(self.landmarks.values(), key=lambda l: l.id)]}

    def load_map(self, d, reloc=True):
        self.reset()
        for m in d.get("landmarks", []):
            T = make_T(np.array(m["R"]), np.array(m["p"]))
            lm = Landmark(m["id"], T, m.get("sigma_p", 0.01) ** 2, 0.02 ** 2, -1, source="map", fixed=True)
            lm.n_obs = m.get("n_obs", 1)
            self.landmarks[lm.id] = lm
        self.reloc_mode = reloc
        self.reloc_start_t = None
        self._event(f"Map loaded: {len(self.landmarks)} markers - relocalisation mode")

    def _frame_pos(self, idx):
        """Position in self.frames of the frame with index idx (frames are stored in order)."""
        if not self.frames:
            return None
        k = len(self.frames) - 1 - (self.frames[-1].idx - idx)
        if 0 <= k < len(self.frames) and self.frames[k].idx == idx:
            return k
        return next((i for i, f in enumerate(self.frames) if f.idx == idx), None)

    def _path_since(self, k):
        """Estimated distance travelled from stored frame k to now."""
        P = np.array([f.T[:3, 3] for f in self.frames[k:]])
        return float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum()) if len(P) > 1 else 0.0

    def _is_loop(self, d, frame):
        """Re-observation of a known marker that qualifies as a loop closure."""
        lm = self.landmarks[d.id]
        if lm.last_seen < 0 or frame.idx - lm.last_seen < self.loop_gap:
            return False
        if not self.robust_loops:
            return True
        k = self._frame_pos(lm.last_seen)
        if k is None:
            return True
        return (frame.t - self.frames[k].t >= self.loop_min_s) and (self._path_since(k) >= self.loop_min_dist)

    def _marker_only_pos(self, dets, T_ref):
        """Marker-only camera position with the current map (same estimator as the
        measurement update: fused per-marker poses refined by multi-marker PnP)."""
        meas = [self._meas_from(d, d.T_C_M, self.landmarks[d.id]) for d in dets]
        T_m, _, _ = self._fuse(meas)
        ref = self._pnp_refine(make_T(T_ref[:3, :3], T_m[:3, 3]), dets, T_ref[:3, :3],
                               np.sqrt(self.Pr + 0.012 ** 2))
        return ref[0][:3, 3] if ref is not None and ref[3] < 4.0 else T_m[:3, 3]

    def _event(self, msg):
        self.events.append({"t": time.strftime("%H:%M:%S"), "msg": msg})

    # ------------------------------------------------------------- utilities
    def _align_history(self, A, vio_slam, vio_base):
        for f in self.frames:
            f.T = A @ f.T
            f.T_base = A @ f.T_base
        vio_slam.apply_alignment(A)
        vio_base.apply_alignment(A)
        self.rev += 1

    @staticmethod
    def _choose_solution(det, T_C_M_pred):
        """Resolve the IPPE planar ambiguity with the predicted relative pose."""
        if det.alt_T_C_M is None or T_C_M_pred is None:
            return det.T_C_M
        if det.alt_reproj > 2.0 * det.reproj + 0.5:
            return det.T_C_M
        e1 = rot_angle(det.T_C_M[:3, :3].T @ T_C_M_pred[:3, :3])
        e2 = rot_angle(det.alt_T_C_M[:3, :3].T @ T_C_M_pred[:3, :3])
        return det.alt_T_C_M if e2 < e1 else det.T_C_M

    def _fuse(self, meas):
        """meas: list of (T_W_C, var_p, var_r) -> information-weighted mean."""
        wp = np.array([1.0 / m[1] for m in meas])
        wr = np.array([1.0 / m[2] for m in meas])
        p = sum(w * m[0][:3, 3] for w, m in zip(wp, meas)) / wp.sum()
        R_ref = meas[int(np.argmax(wr))][0][:3, :3]
        d = sum(w * so3_log(R_ref.T @ m[0][:3, :3]) for w, m in zip(wr, meas)) / wr.sum()
        return make_T(R_ref @ so3_exp(d), p), 1.0 / wp.sum(), 1.0 / wr.sum()

    def _meas_from(self, det, T_C_M, lm):
        T_W_C = lm.T @ inv_T(T_C_M)
        var_p = det.sigma_p ** 2 + lm.var_p + lm.var_r * det.dist ** 2
        var_r = det.sigma_r ** 2 + lm.var_r
        return T_W_C, var_p, var_r

    def _anchor_candidate(self, dets, idx):
        """Anchor only on a well-conditioned view.  A small marker seen frontally
        from far away has an almost unobservable orientation (IPPE ambiguity, ~10 deg
        at 3 m for a 20 cm marker), and every error in the anchoring yaw becomes a
        position error of d*sin(err) for the whole map."""
        if self._first_det_frame is None:
            self._first_det_frame = idx
        pick = [d for d in dets if d.id == self.anchor_id] or dets
        good = [d for d in pick if d.dist < self.anchor_max_dist or np.degrees(d.theta) > 25.0]
        if good:
            return min(good, key=lambda d: d.sigma_p)
        if idx - self._first_det_frame > 60:      # fallback: never refuse forever
            return min(pick, key=lambda d: d.sigma_p)
        return None

    def _level_camera(self, R_W_C, vio):
        """Gravity-aided anchoring: rotate R_W_C minimally so that the IMU 'up'
        vector (camera frame) maps onto world +y.  This removes the pitch/roll part
        of the single-marker IPPE orientation ambiguity."""
        up_c = vio.camera_up()
        if up_c is None or not self.vertical_markers:
            return R_W_C
        return rot_between(R_W_C @ up_c, E_Y) @ R_W_C

    def _level_marker(self, R_W_M):
        if not self.vertical_markers:
            return R_W_M
        return rot_between(R_W_M @ E_Y, E_Y) @ R_W_M

    def _gravity_to_world(self, vio_slam, vio_base):
        if self.vertical_markers:
            for v in (vio_slam, vio_base):
                if v.f_up is not None:
                    v.f_up = E_Y * np.linalg.norm(v.f_up)

    def _pnp_refine(self, T_init, dets, R_prior=None, sr_prior=None):
        """Camera pose from ALL corners of all known markers (multi-marker PnP):
              min_T  sum_ij || pi(K, T^-1 L_i c_j) - u_ij ||^2 / s_ij^2
                     + || Log(R_prior^T R) ||^2 / sr_prior^2
        The gyro-propagated rotation prior removes the planar (IPPE) orientation
        ambiguity of a single small marker; with >= 2 markers the corners alone
        pin down the pose.  Returns (T_W_C, var_p, var_r, rms_px) or None."""
        if self.K is None:
            return None
        h = self.marker_size / 2.0
        obj = np.array([[-h, h, 0, 1], [h, h, 0, 1], [h, -h, 0, 1], [-h, -h, 0, 1]]).T
        Xw, uv, sig = [], [], []
        for d in dets:
            lm = self.landmarks[d.id]
            Xw.append((lm.T @ obj)[:3].T)
            uv.append(cv2.undistortPoints(d.corners.reshape(-1, 1, 2), self.K, self.D, P=self.K).reshape(4, 2))
            sig.append(np.full(8, 0.6 + 0.3 * d.reproj))
        Xw, uv, sig = np.vstack(Xw), np.vstack(uv), np.concatenate(sig)
        f, c = np.array([self.K[0, 0], self.K[1, 1]]), self.K[:2, 2]
        R_prior_inv = None if R_prior is None else R_prior.T

        def res(x):
            R = so3_exp(x[:3])
            Xc = (Xw - x[3:]) @ R
            z = np.maximum(Xc[:, 2:3], 1e-3)
            r = ((Xc[:, :2] / z * f + c - uv).ravel()) / sig
            if R_prior_inv is not None:
                r = np.concatenate([r, so3_log(R_prior_inv @ R) / sr_prior])
            return r
        x0 = np.concatenate([so3_log(T_init[:3, :3]), T_init[:3, 3]])
        try:
            sol = least_squares(res, x0, method="lm", max_nfev=60)
        except Exception:
            return None
        n_px = len(uv) * 2
        rms = float(np.sqrt(np.mean((sol.fun[:n_px] * sig) ** 2)))
        try:
            cov = np.linalg.pinv(sol.jac.T @ sol.jac)
        except np.linalg.LinAlgError:
            return None
        T = make_T(so3_exp(sol.x[:3]), sol.x[3:])
        # landmark uncertainty shifts the whole marker (correlated), so it enters the
        # camera position covariance directly rather than as per-corner pixel noise
        w = np.array([1.0 / max(self.landmarks[d.id].var_p, 1e-6) for d in dets])
        var_L = 1.0 / w.sum() if np.all([self.landmarks[d.id].var_p > 0 for d in dets]) else 0.0
        C = cov[3:, 3:] + np.eye(3) * (var_L + 1e-6)
        return T, float(np.trace(C) / 3), float(np.trace(cov[:3, :3]) / 3 + 1e-6), rms, C

    # ------------------------------------------------------------- main step
    def process(self, frame, T_pred, dets, vio_slam, vio_base, dt, t_wall_ms=None):
        """Returns dict(mode, roles, loop) and stores the corrected pose in frame.T."""
        roles = {}
        step = np.linalg.norm(T_pred[:3, 3] - (self.frames[-1].T[:3, 3] if self.frames else T_pred[:3, 3]))
        # VIO drift is dominated by bias-like (correlated) errors, so the position
        # std grows ~linearly with distance travelled (10 %) plus a small random walk
        self.P = (np.sqrt(self.P) + 0.10 * step) ** 2 + 0.01 ** 2 * dt
        self.Pr += 0.004 ** 2 * dt
        frame.T_rel = inv_T(self.frames[-1].T) @ T_pred if self.frames else np.eye(4)

        # ---------------- 1. anchoring / relocalisation ----------------
        if not self.anchored:
            if self.reloc_mode and self.reloc_start_t is None:
                self.reloc_start_t = frame.t
                self.reloc_wall_ms = t_wall_ms
            known = [d for d in dets if d.id in self.landmarks]
            if self.reloc_mode and known:
                meas = [self._meas_from(d, d.T_C_M, self.landmarks[d.id]) for d in known]
                T_meas, vp, vr = self._fuse(meas)
                R_lvl = self._level_camera(T_meas[:3, :3], vio_slam)
                ref = self._pnp_refine(make_T(R_lvl, T_meas[:3, 3]), known, R_lvl, 0.03)
                if ref is not None and ref[3] < 4.0:
                    T_meas, vp, vr = ref[0], ref[1], ref[2]
                A = T_meas @ inv_T(T_pred)
                self._align_history(A, vio_slam, vio_base)
                self._gravity_to_world(vio_slam, vio_base)
                T_pred = T_meas
                self.anchored = True
                self.reloc_time_ms = (frame.t - self.reloc_start_t) * 1000.0
                self.P, self.Pr = vp, vr
                for d in known:
                    roles[d.id] = "reloc"
                if frame.gt is not None:
                    self.reloc_error_m = float(np.linalg.norm(T_meas[:3, 3] - frame.gt[:3, 3]))
                self._event(f"RELOCALISED on marker(s) {[d.id for d in known]} after "
                            f"{self.reloc_time_ms:.0f} ms" +
                            (f", error {self.reloc_error_m:.3f} m" if self.reloc_error_m is not None else ""))
                frame.mode = "RELOCALIZED"
            elif not self.reloc_mode and dets and self._anchor_candidate(dets, frame.idx) is not None:
                d0 = self._anchor_candidate(dets, frame.idx)
                self.landmarks[d0.id] = Landmark(d0.id, np.eye(4), 0.0, 0.0, frame.idx, "anchor", fixed=True)
                T_meas = inv_T(d0.T_C_M)
                R_lvl = self._level_camera(T_meas[:3, :3], vio_slam)
                ref = self._pnp_refine(make_T(R_lvl, T_meas[:3, 3]), [d0], R_lvl, 0.03)
                vp, vr = d0.sigma_p ** 2, d0.sigma_r ** 2
                if ref is not None and ref[3] < 4.0:
                    T_meas, vp, vr = ref[0], ref[1], ref[2]
                A = T_meas @ inv_T(T_pred)
                self._align_history(A, vio_slam, vio_base)
                self._gravity_to_world(vio_slam, vio_base)
                T_pred = T_meas
                self.anchored = True
                self.P, self.Pr = vp, vr
                roles[d0.id] = "anchor"
                self._event(f"ANCHOR: world frame W := marker {d0.id}")
            else:
                frame.T = T_pred
                frame.mode = "RELOC_SEARCH" if self.reloc_mode else "INIT"
                self.frames.append(frame)
                return {"mode": frame.mode, "roles": roles, "loop": False}

        # ---------------- 2. measurement update from known markers -------------
        T_pred_inv = inv_T(T_pred)
        known, new = [], []
        for d in dets:
            if d.id in self.landmarks:
                lm = self.landmarks[d.id]
                d.T_C_M = self._choose_solution(d, T_pred_inv @ lm.T)
                known.append(d)
            else:
                new.append(d)

        T = T_pred
        loop = False
        rej_ids = set()
        if known:
            meas = [self._meas_from(d, d.T_C_M, self.landmarks[d.id]) for d in known]
            # gate gross outliers (flipped poses / false IDs) when more than one marker
            if len(meas) > 1:
                ok = [rot_angle(T_pred[:3, :3].T @ m[0][:3, :3]) < np.radians(35) for m in meas]
                if any(ok):
                    known = [d for d, o in zip(known, ok) if o]
                    meas = [m for m, o in zip(meas, ok) if o]
            T_meas, vp, vr = self._fuse(meas)
            T_init = make_T(T_pred[:3, :3], T_meas[:3, 3])
            ref = self._pnp_refine(T_init, known, T_pred[:3, :3], np.sqrt(self.Pr + 0.012 ** 2))
            C_meas = np.eye(3) * vp
            if ref is not None and ref[3] < 4.0:
                T_meas, vp, vr, C_meas = ref[0], ref[1], ref[2], ref[4]
                Kr_override = 1.0     # rotation prior already fused inside the PnP
            else:
                Kr_override = None
            innov = T_meas[:3, 3] - T_pred[:3, 3]
            gaps = [frame.idx - self.landmarks[d.id].last_seen for d in known
                    if self.landmarks[d.id].last_seen >= 0]
            reobs = [d for d in known if self._is_loop(d, frame)]
            last_lc = self.loop_closures[-1]["frame"] if self.loop_closures else -10 ** 9
            loop = bool(reobs) and frame.idx - last_lc >= self.loop_gap
            # chi-square gate on loop-closure candidates (robust mode only).  Ordinary
            # frame-to-frame marker updates are not gated: the filter's P does not model
            # the camera swinging around the walker's body in turns, so small, valid
            # corrections would be rejected.  A loop closure triggers a pose-graph solve,
            # so a wrong one is expensive; S gets a 15 cm floor for that unmodelled motion.
            if self.robust_loops and loop:
                k0 = self._frame_pos(min(self.landmarks[d.id].last_seen for d in reobs))
                walked = self._path_since(k0) if k0 is not None else 0.0
                S = np.eye(3) * (self.P + self.gate_floor ** 2 + (self.gate_drift * walked) ** 2) + C_meas
                try:
                    d2 = float(innov @ np.linalg.solve(S, innov))
                except np.linalg.LinAlgError:
                    d2 = 0.0
                if d2 > self.gate_chi2 and self._reject_streak < self.gate_max_reject:
                    rej_ids = {d.id for d in known}
                    if self._reject_streak == 0:
                        self._event(f"Rejected loop closure on {sorted(rej_ids)}: disagrees with prediction "
                                    f"by {np.linalg.norm(innov):.2f} m (chi2 {d2:.0f} > {self.gate_chi2:.1f})")
                        self.rejected_loops += 1
                    self._reject_streak += 1
                    self.rejected += 1
                else:
                    if self._reject_streak >= self.gate_max_reject:
                        self._event(f"Accepted marker(s) {[d.id for d in known]} after "
                                    f"{self._reject_streak} rejected frames (persistent disagreement)")
                    self._reject_streak = 0
        if rej_ids:
            for d in known:
                roles[d.id] = "rejected"
            known = []
            loop = False
            frame.mode = "VIO_ONLY"
            self._vel_hist.clear()
        elif known:
            # Kalman update with the full 3x3 PnP position covariance: depth along
            # the optical axis is far better determined than the lateral position
            P3 = np.eye(3) * self.P
            Kmat = P3 @ np.linalg.inv(P3 + C_meas)
            Kr = self.Pr / (self.Pr + vr) if self.Pr + vr > 0 else 1.0
            if Kr_override is not None:
                Kr, self.Pr = Kr_override, vr
            p_new = T_pred[:3, 3] + Kmat @ innov
            # 4-DoF update: markers correct x, y, z and yaw; roll/pitch stay with the
            # gravity-referenced VIO (they are observable from the accelerometer)
            u = vio_slam.up_W if vio_slam.up_W is not None else E_Y
            yaw = twist_angle(T_meas[:3, :3] @ T_pred[:3, :3].T, u)
            T = make_T(so3_exp(Kr * yaw * u) @ T_pred[:3, :3], p_new)
            self.P = float(np.trace((np.eye(3) - Kmat) @ P3) / 3)
            if Kr_override is None:
                self.Pr = (1 - Kr) * self.Pr
            for d in known:
                roles[d.id] = "loop" if (loop and d in reobs) else "landmark"
            frame.mode = "ARUCO_LOCK"
            if loop:
                frame.loop = True
                residual = float(np.linalg.norm(innov))
                frame.obs = [(d.id, d.T_C_M, d.sigma_p, d.sigma_r) for d in known]
                frame.T = T
                self.frames.append(frame)
                start = min(self.landmarks[d.id].last_seen for d in reobs)
                t0 = time.perf_counter()
                after_raw = self.optimize_window(start) if self.use_pgo else None
                ms = (time.perf_counter() - t0) * 1000.0
                self.last_opt_ms = ms
                T = self.frames[-1].T
                self.frames.pop()
                # residual after optimisation, measured against the SAME kind of reference
                # as the residual before (marker-only pose from the refined multi-marker PnP,
                # now with the optimised map).  The original code compared against the raw
                # single-marker pose instead, which made 'after' look worse than it was.
                after = float(np.linalg.norm(T[:3, 3] - self._marker_only_pos(known, T)))
                lc = {"frame": frame.idx, "ids": [d.id for d in reobs], "residual": residual,
                      "residual_after": after, "residual_after_raw": after_raw,
                      "gap_frames": int(max(gaps) if gaps else 0), "opt_ms": ms}
                self.loop_closures.append(lc)
                self._event(f"LOOP CLOSURE #{len(self.loop_closures)} on marker {lc['ids']}: "
                            f"residual {residual:.3f} m -> {after:.3f} m, PGO {ms:.0f} ms")
                self._vel_hist.clear()
            self._velocity_feedback(frame.t, T, vio_slam)
        else:
            frame.mode = "VIO_ONLY"
            self._vel_hist.clear()

        # ---------------- 3. new landmarks & landmark refinement ----------------
        for d in new:
            Tm = T @ d.T_C_M
            Tm[:3, :3] = self._level_marker(Tm[:3, :3])
            self.landmarks[d.id] = Landmark(d.id, Tm, self.P + d.sigma_p ** 2 + self.Pr * d.dist ** 2,
                                            self.Pr + d.sigma_r ** 2, frame.idx)
            roles[d.id] = "new"
            self._event(f"New landmark: marker {d.id} at {np.round(Tm[:3, 3], 2).tolist()}")
        if len(known) >= 2:
            for d in known:
                lm = self.landmarks[d.id]
                if lm.fixed:
                    continue
                others = [self._meas_from(o, o.T_C_M, self.landmarks[o.id]) for o in known if o is not d]
                T_c, vp_c, vr_c = self._fuse(others)
                z = T_c @ d.T_C_M
                vz = vp_c + d.sigma_p ** 2 + vr_c * d.dist ** 2
                k = lm.var_p / (lm.var_p + vz)
                kr = lm.var_r / (lm.var_r + vr_c + d.sigma_r ** 2)
                p = lm.T[:3, 3] + k * (z[:3, 3] - lm.T[:3, 3])
                Rm = self._level_marker(lm.T[:3, :3] @ so3_exp(kr * so3_log(lm.T[:3, :3].T @ z[:3, :3])))
                lm.T = make_T(Rm, p)
                lm.var_p *= (1 - k)
                lm.var_r *= (1 - kr)
        for d in dets:
            if d.id in self.landmarks and d.id not in rej_ids:
                lm = self.landmarks[d.id]
                if lm.last_seen != frame.idx:
                    lm.n_obs += 1
                lm.last_seen = frame.idx

        frame.obs = [(d.id, d.T_C_M, d.sigma_p, d.sigma_r) for d in dets if d.id not in rej_ids]
        frame.T = T
        self.frames.append(frame)
        vio_slam.set_camera_pose_4dof(T)
        return {"mode": frame.mode, "roles": roles, "loop": loop}

    def _last_obs_frame(self):
        for f in reversed(self.frames[-400:]):
            if f.obs:
                return f.idx
        return None

    def _velocity_feedback(self, t, T, vio):
        """Markers make the velocity observable: blend the IMU velocity towards the
        finite-difference velocity of marker-corrected positions (over ~0.5 s).
        (Estimating b_a from this signal proved ill-conditioned - the lagged
        finite difference correlates with the walking dynamics - so the
        accelerometer bias is left to the stationary calibration.)"""
        p = T[:3, 3]
        self._vel_hist.append((t, p.copy()))
        old = [h for h in self._vel_hist if 0.3 <= t - h[0] <= 0.7]
        if not old:
            return
        t0, p0 = old[-1]
        v_meas = (p - p0) / (t - t0)
        vio.v = vio.v + 0.1 * (v_meas - vio.v)

    # ------------------------------------------------------- pose-graph (PGO)
    def optimize_window(self, start_idx):
        """Solve the windowed factor graph from frame `start_idx` to now.
        Returns the post-optimisation loop residual (distance between the last
        pose and its marker-only estimate)."""
        f0 = next((i for i, f in enumerate(self.frames) if f.idx >= start_idx), 0)
        f0 = max(f0, len(self.frames) - 1500)
        win = self.frames[f0:]
        n = len(win)
        if n < 3:
            return 0.0
        s = max(1, int(np.ceil(n / self.max_keyframes)))
        kf = sorted(set(list(range(0, n, s)) + [n - 1] +
                        [i for i, f in enumerate(win) if f.loop and i > n - 4]))
        Nk = len(kf)
        kf_pos = {i: j for j, i in enumerate(kf)}

        # --- odometry factors between consecutive keyframes
        odo_a, odo_b, Zr, Zt, wr, wt = [], [], [], [], [], []
        for j in range(Nk - 1):
            a, b = kf[j], kf[j + 1]
            Z = np.eye(4)
            for i in range(a + 1, b + 1):
                Z = Z @ win[i].T_rel
            L = np.linalg.norm(Z[:3, 3])
            m = b - a
            odo_a.append(j); odo_b.append(j + 1)
            Zr.append(so3_log(Z[:3, :3])); Zt.append(Z[:3, 3])
            wt.append(1.0 / (0.12 * L + 0.003 * np.sqrt(m) + 1e-3))
            wr.append(1.0 / (0.004 * np.sqrt(m) + 0.02 * rot_angle(Z[:3, :3]) + 1e-3))

        # --- marker factors
        free_ids = []
        info_p, info_r = {}, {}         # per-landmark information from window observations
        o_pose, o_lm, o_fixed, Or, Ot, owr, owt = [], [], [], [], [], [], []
        for j, i in enumerate(kf):
            for (mid, T_C_M, sp, sr) in win[i].obs:
                lm = self.landmarks.get(mid)
                if lm is None:
                    continue
                if not lm.fixed and mid not in free_ids:
                    free_ids.append(mid)
                if not lm.fixed:
                    info_p[mid] = info_p.get(mid, 0.0) + 1.0 / (sp ** 2 + 0.05 ** 2)
                    info_r[mid] = info_r.get(mid, 0.0) + 1.0 / (sr ** 2 + 0.02 ** 2)
                o_pose.append(j)
                o_lm.append(free_ids.index(mid) if not lm.fixed else 0)
                o_fixed.append(lm.T if lm.fixed else None)
                Or.append(so3_log(T_C_M[:3, :3])); Ot.append(T_C_M[:3, 3])
                owt.append(1.0 / sp); owr.append(1.0 / sr)
        Nl = len(free_ids)
        n_obs = len(o_pose)
        is_free = np.array([f is None for f in o_fixed], bool)
        fix_rv = np.array([so3_log(f[:3, :3]) if f is not None else np.zeros(3) for f in o_fixed]).reshape(-1, 3)
        fix_t = np.array([f[:3, 3] if f is not None else np.zeros(3) for f in o_fixed]).reshape(-1, 3)

        x0 = np.concatenate([np.concatenate([so3_log(win[i].T[:3, :3]), win[i].T[:3, 3]]) for i in kf] +
                            [np.concatenate([so3_log(self.landmarks[m].T[:3, :3]), self.landmarks[m].T[:3, 3]])
                             for m in free_ids]) if Nl else \
            np.concatenate([np.concatenate([so3_log(win[i].T[:3, :3]), win[i].T[:3, 3]]) for i in kf])
        X0 = x0[:6 * Nk].reshape(Nk, 6).copy()
        Y0 = x0[6 * Nk:].reshape(Nl, 6).copy()
        lm_sp = np.array([max(np.sqrt(self.landmarks[m].var_p), 0.01) for m in free_ids])
        lm_sr = np.array([max(np.sqrt(self.landmarks[m].var_r), 0.01) for m in free_ids])

        odo_a = np.array(odo_a, int); odo_b = np.array(odo_b, int)
        Z_R = Rotation.from_rotvec(np.array(Zr).reshape(-1, 3)) if Zr else None
        Zt = np.array(Zt).reshape(-1, 3); wr = np.array(wr); wt = np.array(wt)
        o_pose = np.array(o_pose, int); o_lm = np.array(o_lm, int)
        O_R = Rotation.from_rotvec(np.array(Or).reshape(-1, 3)) if n_obs else None
        Ot = np.array(Ot).reshape(-1, 3); owr = np.array(owr); owt = np.array(owt)
        R00_inv = Rotation.from_rotvec(X0[0, :3]).inv()
        YR0_inv = Rotation.from_rotvec(Y0[:, :3]).inv() if Nl else None

        def fun(x):
            X = x[:6 * Nk].reshape(Nk, 6)
            Y = x[6 * Nk:].reshape(Nl, 6)
            Rk = Rotation.from_rotvec(X[:, :3])
            tk = X[:, 3:]
            res = []
            if len(odo_a):
                Ra_inv = Rk[odo_a].inv()
                R_rel = Ra_inv * Rk[odo_b]
                t_rel = Ra_inv.apply(tk[odo_b] - tk[odo_a])
                res.append(((Z_R.inv() * R_rel).as_rotvec() * wr[:, None]).ravel())
                res.append(((t_rel - Zt) * wt[:, None]).ravel())
            if n_obs:
                lm_rv = np.where(is_free[:, None], Y[o_lm, :3] if Nl else 0.0, fix_rv)
                lm_t = np.where(is_free[:, None], Y[o_lm, 3:] if Nl else 0.0, fix_t)
                Rp_inv = Rk[o_pose].inv()
                pred_R = Rp_inv * Rotation.from_rotvec(lm_rv)
                pred_t = Rp_inv.apply(lm_t - tk[o_pose])
                res.append(((O_R.inv() * pred_R).as_rotvec() * owr[:, None]).ravel())
                res.append(((pred_t - Ot) * owt[:, None]).ravel())
            res.append((R00_inv * Rk[0]).as_rotvec() / 1e-3)
            res.append((tk[0] - X0[0, 3:]) / 1e-3)
            if Nl:
                res.append(((YR0_inv * Rotation.from_rotvec(Y[:, :3])).as_rotvec() / lm_sr[:, None]).ravel())
                res.append(((Y[:, 3:] - Y0[:, 3:]) / lm_sp[:, None]).ravel())
            return np.concatenate(res)

        # Jacobian sparsity pattern
        n_res = 6 * len(odo_a) + 6 * n_obs + 6 + 6 * Nl
        n_var = 6 * (Nk + Nl)
        J = lil_matrix((n_res, n_var), dtype=int)
        r = 0
        for blk in range(2):  # rot rows then trans rows for odometry
            for e in range(len(odo_a)):
                for c in (odo_a[e], odo_b[e]):
                    J[r + 3 * e: r + 3 * e + 3, 6 * c: 6 * c + 6] = 1
            r += 3 * len(odo_a)
        for blk in range(2):
            for e in range(n_obs):
                J[r + 3 * e: r + 3 * e + 3, 6 * o_pose[e]: 6 * o_pose[e] + 6] = 1
                if is_free[e]:
                    c = Nk + o_lm[e]
                    J[r + 3 * e: r + 3 * e + 3, 6 * c: 6 * c + 6] = 1
            r += 3 * n_obs
        J[r:r + 6, 0:6] = 1
        r += 6
        for blk in range(2):
            for l in range(Nl):
                c = Nk + l
                J[r + 3 * l: r + 3 * l + 3, 6 * c: 6 * c + 6] = 1
            r += 3 * Nl

        sol = least_squares(fun, x0, jac_sparsity=J, method="trf", max_nfev=40, x_scale="jac")
        X = sol.x[:6 * Nk].reshape(Nk, 6)
        Y = sol.x[6 * Nk:].reshape(Nl, 6)

        # write back: keyframes exactly, in-between frames by interpolated correction
        # The correction of each keyframe is split into a rotation about the frame's own
        # position (dR) and a shift of that position (dp), and both are interpolated.
        # (Interpolating the world-frame correction C = T_new * T_old^-1 instead rotates
        # in-between frames about the room origin, which threw the frames just before a
        # loop closure up to ~1 m sideways in the real runs.)
        old_T = [f.T.copy() for f in win]
        new_kf = [make_T(so3_exp(X[j, :3]), X[j, 3:]) for j in range(Nk)]
        dR = [new_kf[j][:3, :3] @ old_T[kf[j]][:3, :3].T for j in range(Nk)]
        dp = [new_kf[j][:3, 3] - old_T[kf[j]][:3, 3] for j in range(Nk)]
        for j in range(Nk):
            a = kf[j]
            win[a].T = new_kf[j]
            if j + 1 < Nk:
                b = kf[j + 1]
                # the newest frame was just moved by its marker measurement, so its
                # correction says nothing about the odometry before it: frames between the
                # last regular keyframe and it keep the previous keyframe's correction
                last = b == n - 1
                dr = np.zeros(3) if last else so3_log(dR[j].T @ dR[j + 1])
                for i in range(a + 1, b):
                    u = 0.0 if last else (i - a) / (b - a)
                    Ri = dR[j] @ so3_exp(u * dr)
                    win[i].T = make_T(Ri @ old_T[i][:3, :3], old_T[i][:3, 3] + (1 - u) * dp[j] + u * dp[j + 1])
        for l, mid in enumerate(free_ids):
            lm = self.landmarks[mid]
            lm.T = make_T(so3_exp(Y[l, :3]), Y[l, 3:])
            if self.robust_loops:
                # variance from the landmark's own observations in the window (each with
                # its PnP std plus a 5 cm / 0.02 rad pose floor); a marker that was only
                # seen from far away therefore stays uncertain instead of being trusted
                lm.var_p = min(lm.var_p, 1.0 / info_p[mid]) if info_p.get(mid) else lm.var_p
                lm.var_r = min(lm.var_r, 1.0 / info_r[mid]) if info_r.get(mid) else lm.var_r
            else:
                lm.var_p = min(lm.var_p, 0.03 ** 2)
                lm.var_r = min(lm.var_r, 0.03 ** 2)
        if not self.robust_loops:
            self.P = min(self.P, 0.02 ** 2)
        self.rev += 1

        # residual after: last pose vs marker-only pose
        last = win[-1]
        meas = []
        for (mid, T_C_M, sp, sr) in last.obs:
            if mid in self.landmarks:
                meas.append(self.landmarks[mid].T @ inv_T(T_C_M))
        if not meas:
            return 0.0
        p_m = np.mean([m[:3, 3] for m in meas], axis=0)
        return float(np.linalg.norm(last.T[:3, 3] - p_m))
