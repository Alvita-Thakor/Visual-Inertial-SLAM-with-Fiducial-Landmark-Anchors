"""
Visual-Inertial Odometry front end (marker-free).

State (15-DoF, as in the course handout):
    x_k = [ p_k, v_k, q_k, b_a, b_w ]      p,v in W ; q = W_R_I ; biases in I.

IMU propagation (per IMU sample, dt):
    W_R_I  <- W_R_I * Exp((w_m - b_w) dt)
    a_W     = W_R_I (f_m - b_a) - f_up_W          (f_up_W: specific force at rest)
    p      <- p + v dt + 1/2 a_W dt^2
    v      <- (v + a_W dt) * exp(-dt / tau)        (pedestrian velocity damping)
  ZUPT: if |f| and |w| are steady over the frame interval  ->  v = 0.

Visual odometry (for every frame, needed when no marker is visible):
    Shi-Tomasi corners -> pyramidal Lucas-Kanade tracking -> Essential matrix
    (RANSAC) -> recoverPose gives  C2_R_C1 and the unit translation direction.
  Fusion:
    * rotation: the gyro increment is pulled towards the VO rotation
      (complementary filter), and the residual feeds a slow gyro-bias estimate;
    * translation: monocular VO has no metric scale, so the IMU speed |v| gives
      the scale and VO gives the direction of motion:  dp = |dp_imu| * dir_W.

Two instances are run on identical inputs:
    vio_baseline - never corrected  ->  the "VIO-only" baseline (red dashed);
    vio_slam     - receives ArUco / pose-graph corrections (green solid).
"""
import cv2
import numpy as np

from .imu_tools import StepDetector
from .se3 import make_T, project_to_SO3, so3_exp, so3_log, twist_angle


def recover_pose(E, a, b, K, mask):
    """E -> (R, t) by the cheirality test: of the four decompositions
    {R1,R2} x {+t,-t}, keep the one that puts most triangulated inliers in front
    of both cameras.  (Same as cv2.recoverPose, written out explicitly because its
    Python overloads differ between OpenCV 4.x and 5.x.)"""
    R1, R2, t = cv2.decomposeEssentialMat(E)
    inl = mask.ravel().astype(bool)
    a_i, b_i = a[inl].T.astype(np.float64), b[inl].T.astype(np.float64)
    if a_i.shape[1] < 5:
        return 0, np.eye(3), np.zeros((3, 1))
    P1 = K @ np.hstack([np.eye(3), np.zeros((3, 1))])
    best = (-1, None, None)
    for R in (R1, R2):
        for tt in (t, -t):
            P2 = K @ np.hstack([R, tt])
            X = cv2.triangulatePoints(P1, P2, a_i, b_i)
            X = X[:3] / np.where(np.abs(X[3]) < 1e-12, 1e-12, X[3])
            z2 = (R @ X + tt)[2]
            good = int(np.sum((X[2] > 0) & (z2 > 0) & (X[2] < 100)))
            if good > best[0]:
                best = (good, R, tt)
    return best


def gyro_aided_direction(a, b, K, R, iters=120, thr=4e-3, rng=None):
    """Translation direction with the rotation known from the gyro.
    Epipolar constraint x2^T [t]x R x1 = 0  <=>  t . (R x1 x x2) = 0, i.e. t is
    orthogonal to every m_n = R x1_n x x2_n.  2-point RANSAC: t = m_i x m_j.
    Returns (camera-2 centre direction in C1, inliers) or None."""
    if rng is None:
        rng = np.random.default_rng(0)
    Ki = np.linalg.inv(K)
    x1 = (Ki @ np.c_[a, np.ones(len(a))].T).T
    x2 = (Ki @ np.c_[b, np.ones(len(b))].T).T
    rx1 = (R @ x1.T).T
    m = np.cross(rx1, x2)
    mn = m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-12)
    n = len(mn)
    if n < 10:
        return None
    best_t, best_in = None, None
    for _ in range(iters):
        i, j = rng.choice(n, 2, replace=False)
        t = np.cross(mn[i], mn[j])
        nt = np.linalg.norm(t)
        if nt < 1e-6:
            continue
        t /= nt
        inl = np.abs(mn @ t) < thr
        if best_in is None or inl.sum() > best_in.sum():
            best_t, best_in = t, inl
    if best_in is None or best_in.sum() < 15:
        return None
    _, _, Vt = np.linalg.svd(mn[best_in])       # least-squares refit on inliers
    t = Vt[-1]
    # cheirality: depth z1 = -(x2 x t).(x2 x R x1) / |x2 x R x1|^2 must be > 0
    z1 = -np.einsum("ij,ij->i", np.cross(x2[best_in], t), np.cross(x2[best_in], rx1[best_in]))
    if np.sum(z1 > 0) < np.sum(z1 < 0):
        t = -t
    c = -R.T @ t
    return c / np.linalg.norm(c), int(best_in.sum())


class VisualOdometry:
    def __init__(self, max_corners=300, min_tracked=120):
        self.max_corners = max_corners
        self.min_tracked = min_tracked
        self.prev_gray = None
        self.prev_pts = None
        self.lk = dict(winSize=(21, 21), maxLevel=3,
                       criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))

    def reset(self):
        self.prev_gray = None
        self.prev_pts = None
        # own RANSAC generator, re-seeded on every reset, so that replaying a
        # dataset gives exactly the same result every time (repeatable numbers)
        self.rng = np.random.default_rng(0)

    def _detect(self, gray):
        pts = cv2.goodFeaturesToTrack(gray, self.max_corners, 0.01, 8, blockSize=7)
        return pts if pts is not None else np.empty((0, 1, 2), np.float32)

    def process(self, gray, K, R_c2c1_prior=None):
        """Returns dict(valid, R (C2_R_C1), dir_c1, inliers, tracked, parallax, flow)."""
        res = {"valid": False, "dir_valid": False, "R": None, "dir_c1": None, "inliers": 0, "method": "-",
               "tracked": 0, "parallax": 0.0, "median_flow": 0.0, "flow": None}
        if self.prev_gray is None or self.prev_gray.shape != gray.shape:
            self.prev_gray = gray
            self.prev_pts = self._detect(gray)
            return res
        p0 = self.prev_pts
        if p0 is None or len(p0) < 8:
            p0 = self._detect(self.prev_gray)
        if len(p0) < 8:
            self.prev_gray, self.prev_pts = gray, self._detect(gray)
            return res
        p1, st, _ = cv2.calcOpticalFlowPyrLK(self.prev_gray, gray, p0, None, **self.lk)
        st = st.reshape(-1).astype(bool)
        a = p0.reshape(-1, 2)[st]
        b = p1.reshape(-1, 2)[st]
        res["tracked"] = int(len(a))
        res["flow"] = (a, b)
        if len(a) >= 15:
            flow = np.linalg.norm(b - a, axis=1)
            res["median_flow"] = float(np.median(flow))
            # parallax after removing the rotation predicted by the gyro
            if R_c2c1_prior is not None:
                H = K @ R_c2c1_prior @ np.linalg.inv(K)
                ah = cv2.perspectiveTransform(a.reshape(-1, 1, 2), H).reshape(-1, 2)
                res["parallax"] = float(np.median(np.linalg.norm(b - ah, axis=1)))
            else:
                res["parallax"] = res["median_flow"]
            if res["median_flow"] > 0.3:
                # (a) gyro-aided 2-point RANSAC: robust on planar walls, uses the IMU rotation
                if R_c2c1_prior is not None and res["parallax"] > 1.0:
                    d = gyro_aided_direction(a, b, K, R_c2c1_prior, rng=self.rng)
                    if d is not None:
                        res["dir_c1"], res["inliers"] = d
                        res["dir_valid"] = True
                        res["method"] = "gyro-2pt"
                # (b) 5-point essential matrix (Nister) + cheirality; its rotation is used
                #     only when it agrees with the gyro (wrong decompositions are common
                #     for near-planar scenes and low inlier counts)
                E, mask = cv2.findEssentialMat(a, b, K, cv2.RANSAC, 0.999, 1.0)
                if E is not None and E.shape == (3, 3) and mask is not None:
                    n_in, R, t = recover_pose(E, a, b, K, mask)
                    agree = R_c2c1_prior is None or                         np.degrees(np.linalg.norm(so3_log(R_c2c1_prior.T @ R))) < 1.5
                    if n_in >= 25 and agree:
                        res["valid"] = True
                        res["R"] = R  # x_c2 = R x_c1 + t
                        if not res["dir_valid"] and res["parallax"] > 1.0:
                            c = -R.T @ t.reshape(3)  # camera-2 centre in camera-1 frame
                            res["dir_c1"] = c / max(np.linalg.norm(c), 1e-9)
                            res["inliers"] = int(n_in)
                            res["dir_valid"] = True
                            res["method"] = "5pt-E"
        # keep tracked points, re-detect when they get sparse
        if len(b) < self.min_tracked:
            self.prev_pts = self._detect(gray)
        else:
            self.prev_pts = b.reshape(-1, 1, 2).astype(np.float32)
        self.prev_gray = gray
        return res

    @staticmethod
    def draw(img, vo):
        if vo.get("flow") is None:
            return img
        a, b = vo["flow"]
        for (x0, y0), (x1, y1) in zip(a[::2], b[::2]):
            cv2.line(img, (int(x0), int(y0)), (int(x1), int(y1)), (255, 255, 0), 1, cv2.LINE_AA)
            cv2.circle(img, (int(x1), int(y1)), 1, (255, 255, 0), -1)
        return img


class VIOEstimator:
    def __init__(self, R_C_I, name="vio", speed_source="imu", step_length=0.65, tau=30.0, rot_blend=0.2, gyro_bias_gain=0.005):
        self.name = name
        # "imu": scale from integrated accelerometer (ideal / simulated IMU)
        # "pdr": scale from step detection (real phones: a 0.1 m/s^2-quantised, 60 Hz
        #        accelerometer cannot be double-integrated; hand jitter makes no steps)
        self.speed_source = speed_source
        self.step_length = step_length
        self.tau = tau
        self.tau_z = 1.0
        self.rot_blend = rot_blend
        self.gyro_bias_gain = gyro_bias_gain
        # rad/s per rad of tilt error (~20 s time constant).  A faster filter mistakes
        # walking accelerations for tilt and cancels them -> speed under-estimated.
        self.tilt_gain = 0.05
        self.set_extrinsics(R_C_I)
        self.reset()

    def set_extrinsics(self, R_C_I):
        self.R_C_I = np.asarray(R_C_I, float)
        self.R_I_C = self.R_C_I.T

    def reset(self):
        self.R = np.eye(3)      # W_R_I
        self.p = np.zeros(3)
        self.v = np.zeros(3)
        self.ba = np.zeros(3)
        self.bg = np.zeros(3)
        self.f_up = None        # specific force of gravity in W (|f_up| ~ 9.81)
        self.last_t = None
        self.stationary = True
        self.distance = 0.0
        self._init_acc = []
        self.steps = StepDetector(step_length=self.step_length, thr=0.3)
        self._heading = None

    # ---- pose helpers -----------------------------------------------------
    @property
    def T_W_C(self):
        return make_T(self.R @ self.R_I_C, self.p)

    def set_camera_pose(self, T_W_C):
        self.R = project_to_SO3(T_W_C[:3, :3] @ self.R_C_I)
        self.p = T_W_C[:3, 3].copy()

    @property
    def up_W(self):
        return None if self.f_up is None else self.f_up / np.linalg.norm(self.f_up)

    def camera_up(self):
        """Gravity 'up' direction expressed in the camera frame (from the IMU)."""
        return None if self.f_up is None else self.R_C_I @ (self.R.T @ self.up_W)

    def set_camera_pose_4dof(self, T_W_C):
        """Apply a correction in x, y, z and yaw only.  Roll and pitch are observable
        from gravity and stay with the IMU, so the gravity model f_up stays
        consistent with W_R_I (otherwise a 1 deg tilt error leaks 0.17 m/s^2 of
        gravity into the horizontal acceleration)."""
        if self.f_up is None:
            return self.set_camera_pose(T_W_C)
        R_target = T_W_C[:3, :3] @ self.R_C_I
        u = self.up_W
        yaw = twist_angle(R_target @ self.R.T, u)
        self.R = project_to_SO3(so3_exp(yaw * u) @ self.R)
        self.p = T_W_C[:3, 3].copy()

    def relevel(self, acc_body):
        """Rotate the attitude minimally so the measured gravity direction (body
        frame) maps onto world 'up' - used when the gyro axis order gets resolved."""
        if self.f_up is None:
            return
        from .se3 import rot_between
        self.R = project_to_SO3(rot_between(self.R @ np.asarray(acc_body, float), self.up_W) @ self.R)

    def apply_alignment(self, A):
        """Re-express the state in a new world frame:  new_T_old = A."""
        Ar, At = A[:3, :3], A[:3, 3]
        self.R = project_to_SO3(Ar @ self.R)
        self.p = Ar @ self.p + At
        self.v = Ar @ self.v
        if self.f_up is not None:
            self.f_up = Ar @ self.f_up

    def set_biases(self, ba=None, bg=None):
        if ba is not None:
            self.ba = np.asarray(ba, float).copy()
        if bg is not None:
            self.bg = np.asarray(bg, float).copy()

    # ---- main step --------------------------------------------------------
    def step(self, imu, vo, t_frame):
        """imu: list of (t, acc, gyro) in (t_{k-1}, t_k];  vo: VisualOdometry result."""
        if self.f_up is None:
            for s in imu:
                self._init_acc.append(s[1])
            if imu:
                self.last_t = imu[-1][0]
            # initialise gravity from a quiet window (the phone may still be moving
            # right after 'Start'); give up waiting after ~1 s of samples
            last = np.array(self._init_acc[-8:])
            quiet = len(last) == 8 and np.linalg.norm(last, axis=1).std() < 0.15
            if quiet or len(self._init_acc) >= 60:
                self.f_up = self.R @ (np.mean(last, axis=0) - self.ba)
            return {"stationary": True, "speed": 0.0}

        R0, p0 = self.R.copy(), self.p.copy()
        dp_imu = np.zeros(3)
        accs, gyrs = [], []
        for t, a, w in imu:
            dt = 0.0 if self.last_t is None else float(np.clip(t - self.last_t, 0.0, 0.05))
            self.last_t = t
            accs.append(a)
            gyrs.append(w)
            self.steps.feed(t, a)
            if dt <= 0:
                continue
            a_W = self.R @ (a - self.ba) - self.f_up
            dp_imu += self.v * dt + 0.5 * a_W * dt * dt
            self.v = (self.v + a_W * dt) * np.exp(-dt / self.tau)
            # pedestrian prior: a hand-held phone keeps ~constant height, so the
            # vertical velocity component is damped much faster (tau_z = 1 s)
            vz = np.dot(self.v, self.up_W)
            self.v -= self.up_W * vz * (1.0 - np.exp(-dt / self.tau_z))
            self.R = self.R @ so3_exp((w - self.bg) * dt)

        # accelerometer tilt correction (Mahony complementary filter): when the
        # specific force is close to |g|, it measures 'up' in the body frame
        if accs and len(imu) > 1:
            fm = np.mean(accs, axis=0) - self.ba
            if abs(np.linalg.norm(fm) - np.linalg.norm(self.f_up)) < 0.5:
                e = np.cross(fm / np.linalg.norm(fm), self.R.T @ self.up_W)
                # quiet = |a| steady AND equal to g AND hardly rotating; a smooth walking
                # acceleration can keep |a| steady, so all three are needed
                an_q = np.linalg.norm(np.array(accs), axis=1)
                quiet = (len(accs) >= 3 and an_q.std() < 0.1
                         and abs(np.linalg.norm(fm) - np.linalg.norm(self.f_up)) < 0.15
                         and np.linalg.norm(np.mean(gyrs, axis=0) - self.bg) < 0.1)
                # quiet phone: |a| measures gravity alone -> correct tilt fast (~1 s)
                gain = 1.0 if (quiet and self.speed_source == "pdr") else self.tilt_gain
                self.R = self.R @ so3_exp(gain * e * (imu[-1][0] - imu[0][0]))

        # zero-velocity detection (phone held still)
        if len(accs) >= 3:
            an = np.linalg.norm(np.array(accs), axis=1)
            wn = np.linalg.norm(np.array(gyrs) - self.bg, axis=1)
            self.stationary = bool(an.std() < 0.12 and wn.mean() < 0.05)
        if self.stationary and vo.get("median_flow", 0.0) < 0.6:
            self.v[:] = 0.0
            dp_imu[:] = 0.0
            # online gyro-bias estimate, only when truly at rest (on a table, not hand-held:
            # a hand-held phone rotates slowly and that would be mistaken for bias)
            if not getattr(self, "_strict", True) or (an.std() < 0.07 and wn.mean() < 0.025):
                self.bg += 0.1 * (np.mean(gyrs, axis=0) - self.bg)

        # visual rotation: complementary blend + slow gyro-bias estimation
        # (only with real parallax: E is degenerate under pure rotation)
        if vo.get("valid") and vo.get("parallax", 0.0) > 1.0:
            dR_g = R0.T @ self.R                                   # I1_R_I2 from gyro
            dR_v = self.R_I_C @ vo["R"].T @ self.R_C_I             # I1_R_I2 from VO
            delta = so3_log(dR_g.T @ dR_v)
            ang = np.linalg.norm(delta)
            if ang < 0.05:
                self.R = R0 @ dR_g @ so3_exp(self.rot_blend * delta)
                # gyro over-rotation by e*dt shows up as delta = -e*dt
                frame_dt = (imu[-1][0] - imu[0][0]) if len(imu) > 1 else 0.0
                if frame_dt > 1e-3:
                    self.bg -= self.gyro_bias_gain * delta / frame_dt
        # visual translation direction with IMU scale
        if vo.get("dir_valid"):
            dir_W = R0 @ self.R_I_C @ vo["dir_c1"]
            step = np.linalg.norm(dp_imu)
            dp = dir_W * step
            # re-orient the velocity towards the visual direction, keeping its magnitude
            sp = np.linalg.norm(self.v)
            if sp > 1e-6:
                d = 0.5 * self.v / sp + 0.5 * dir_W
                self.v = sp * d / max(np.linalg.norm(d), 1e-9)
        elif vo.get("valid") and vo.get("parallax", 0.0) < 0.3 and vo.get("median_flow", 0) < 0.4:
            dp = dp_imu * 0.5      # vision sees an almost static scene
            self.v *= 0.7
        else:
            dp = dp_imu
        if self.speed_source == "pdr":
            dp = self._pdr_step(R0, vo, t_frame, imu)
        self.R = project_to_SO3(self.R)   # keep W_R_I a proper rotation
        self.p = p0 + dp
        self.distance += float(np.linalg.norm(dp))
        return {"stationary": self.stationary, "speed": float(np.linalg.norm(self.v))}

    def _pdr_step(self, R0, vo, t_frame, imu):
        """Pedestrian dead-reckoning: horizontal displacement = step speed x dt along
        the visual direction of motion (or the camera's forward axis), height constant."""
        prev = getattr(self, "_prev_frame_t", None)
        self._prev_frame_t = t_frame
        frame_dt = 0.0 if prev is None else float(np.clip(t_frame - prev, 0.0, 0.3))
        speed = self.steps.speed(self.last_t if self.last_t is not None else t_frame)
        u = self.up_W

        def horiz(d):
            h = d - np.dot(d, u) * u
            n = np.linalg.norm(h)
            return h / n if n > 0.3 else None
        # walking direction ~ camera axis when upright, ~ phone top edge when the
        # camera looks at the floor; their sum is well defined at any pitch
        R_WC = self.R @ self.R_I_C
        fwd = horiz(R_WC[:, 2] - R_WC[:, 1])
        d = horiz(R0 @ self.R_I_C @ vo["dir_c1"]) if vo.get("dir_valid") else None
        if d is not None and fwd is not None and np.dot(d, fwd) < -0.3:
            d = None                      # VO says 'backwards' while walking: distrust it
        d = d if d is not None else (fwd if fwd is not None else self._heading)
        if d is None:
            return np.zeros(3)
        self._heading = d if self._heading is None else             (0.7 * self._heading + 0.3 * d) / max(np.linalg.norm(0.7 * self._heading + 0.3 * d), 1e-9)
        self.v = self._heading * speed
        return self.v * frame_dt
