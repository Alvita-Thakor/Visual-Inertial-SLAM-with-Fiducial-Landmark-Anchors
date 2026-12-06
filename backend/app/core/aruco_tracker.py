"""
ArUco detection and camera-to-marker pose  C_k T_M_i.

Detector : cv2.aruco.ArucoDetector, DICT_4X4_50, sub-pixel corner refinement.
Pose     : cv2.solvePnPGeneric(..., SOLVEPNP_IPPE_SQUARE).  IPPE returns the two
           planar-pose solutions; we keep both so the SLAM back end can resolve the
           well-known planar ambiguity using its pose prediction.
Quality  : reprojection RMSE (px) and viewing obliqueness
              theta_view = angle between the camera optical axis and the marker
                           normal (0 deg = frontal).
Covariance (isotropic model used by the back end):
              sigma_p = sigma0 * d / cos(theta_view)      -> Lambda ~ d^2 / cos^2(theta)
              sigma_r = sigma0_rot * d / cos(theta_view)
"""
import cv2
import numpy as np

from .se3 import make_T

SIGMA0_POS = 0.012   # m of position std per metre of range (frontal view)
SIGMA0_ROT = 0.05    # rad of rotation std per metre of range: single-marker IPPE
                     # orientation is weakly observable for small / frontal markers
MAX_THETA_DEG = 78.0
MAX_REPROJ_PX = 4.0


class Detection:
    __slots__ = ("id", "corners", "T_C_M", "alt_T_C_M", "reproj", "alt_reproj", "dist",
                 "theta", "sigma_p", "sigma_r", "perimeter")

    def to_dict(self):
        return {
            "id": int(self.id),
            "corners": self.corners.round(1).tolist(),
            "dist": round(float(self.dist), 3),
            "theta": round(float(np.degrees(self.theta)), 1),
            "reproj": round(float(self.reproj), 2),
            "sigma_p": round(float(self.sigma_p), 4),
            "t": self.T_C_M[:3, 3].round(3).tolist(),
        }


class ArucoTracker:
    def __init__(self, dictionary=cv2.aruco.DICT_4X4_50):
        self.dictionary = cv2.aruco.getPredefinedDictionary(dictionary)
        p = cv2.aruco.DetectorParameters()
        p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        p.cornerRefinementWinSize = 5
        p.cornerRefinementMaxIterations = 40
        p.adaptiveThreshWinSizeMin = 3
        p.adaptiveThreshWinSizeMax = 33
        p.adaptiveThreshWinSizeStep = 6
        p.minMarkerPerimeterRate = 0.02
        self.detector = cv2.aruco.ArucoDetector(self.dictionary, p)
        self.n_frames = 0
        self.n_frames_with_det = 0
        self.n_rejected = 0

    def reset_stats(self):
        self.n_frames = self.n_frames_with_det = self.n_rejected = 0

    def detect(self, gray, K, D, marker_size, valid_ids=None):
        self.n_frames += 1
        corners, ids, _ = self.detector.detectMarkers(gray)
        out = []
        if ids is None:
            return out
        s = marker_size / 2.0
        obj = np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]], np.float32)
        for c, mid in zip(corners, ids.reshape(-1)):
            mid = int(mid)
            if valid_ids is not None and mid not in valid_ids:
                continue
            img = c.reshape(4, 2).astype(np.float32)
            try:
                n, rvecs, tvecs, errs = cv2.solvePnPGeneric(
                    obj, img, K, D, flags=cv2.SOLVEPNP_IPPE_SQUARE)
            except cv2.error:
                continue
            if n == 0:
                continue
            sols = []
            for rv, tv in zip(rvecs, tvecs):
                R, _ = cv2.Rodrigues(rv)
                T = make_T(R, tv.reshape(3))
                proj, _ = cv2.projectPoints(obj, rv, tv, K, D)
                err = float(np.sqrt(np.mean(np.sum((proj.reshape(4, 2) - img) ** 2, axis=1))))
                sols.append((err, T))
            sols.sort(key=lambda x: x[0])
            reproj, T = sols[0]
            d = Detection()
            d.id = mid
            d.corners = img
            d.T_C_M = T
            d.reproj = reproj
            d.alt_T_C_M = sols[1][1] if len(sols) > 1 else None
            d.alt_reproj = sols[1][0] if len(sols) > 1 else None
            t = T[:3, 3]
            d.dist = float(np.linalg.norm(t))
            # marker normal (z_M) in camera frame vs. ray from camera to marker centre
            n_c = T[:3, 2]
            cos_t = abs(float(np.dot(n_c, -t / max(d.dist, 1e-6))))
            d.theta = float(np.arccos(np.clip(cos_t, 0.0, 1.0)))
            d.perimeter = float(cv2.arcLength(img.reshape(-1, 1, 2), True))
            if t[2] <= 0 or d.reproj > MAX_REPROJ_PX or np.degrees(d.theta) > MAX_THETA_DEG:
                self.n_rejected += 1
                continue
            c_eff = max(np.cos(d.theta), 0.2)
            d.sigma_p = SIGMA0_POS * max(d.dist, 0.2) / c_eff + 0.002 * d.reproj
            d.sigma_r = SIGMA0_ROT * max(d.dist, 0.2) / c_eff + 0.02
            out.append(d)
        if out:
            self.n_frames_with_det += 1
        return out

    def detection_rate(self):
        return 100.0 * self.n_frames_with_det / self.n_frames if self.n_frames else 0.0

    @staticmethod
    def draw(img, dets, K, D, marker_size, roles=None):
        """Annotate: green border, ID, distance, RGB 3-D axes."""
        roles = roles or {}
        for d in dets:
            pts = d.corners.astype(np.int32).reshape(-1, 1, 2)
            role = roles.get(d.id, "")
            col = (255, 200, 0) if role == "loop" else ((0, 0, 255) if role == "rejected" else (0, 255, 0))
            cv2.polylines(img, [pts], True, col, 2, cv2.LINE_AA)
            rvec, _ = cv2.Rodrigues(d.T_C_M[:3, :3])
            try:
                cv2.drawFrameAxes(img, K, D, rvec, d.T_C_M[:3, 3], marker_size * 0.6, 2)
            except cv2.error:
                pass
            p = d.corners[0].astype(int)
            label = f"ID {d.id}  {d.dist:.2f}m  {np.degrees(d.theta):.0f}deg"
            if role:
                label += f"  [{role}]"
            cv2.putText(img, label, (int(p[0]), int(p[1]) - 8), cv2.FONT_HERSHEY_SIMPLEX,
                        0.45, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(img, label, (int(p[0]), int(p[1]) - 8), cv2.FONT_HERSHEY_SIMPLEX,
                        0.45, col, 1, cv2.LINE_AA)
        return img
