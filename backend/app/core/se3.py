"""
Rigid-body transformation utilities (SO(3) / SE(3)).

Notation used throughout the project
------------------------------------
    A_T_B   4x4 homogeneous transform that maps points expressed in frame B into
            frame A:  x_A = A_T_B @ x_B.   (written T_A_B in code)
    Frames: W = world (room, defined by the anchor marker),
            C_k = camera at frame k (OpenCV: x right, y down, z forward),
            I_k = IMU / phone body at frame k (W3C DeviceMotion: x right, y up, z out of screen),
            M_i = marker i (OpenCV ArUco: x right, y up, z out of the marker plane).
"""
import numpy as np
from scipy.spatial.transform import Rotation


def make_T(R=None, t=None):
    T = np.eye(4)
    if R is not None:
        T[:3, :3] = R
    if t is not None:
        T[:3, 3] = np.asarray(t, dtype=float).reshape(3)
    return T


def inv_T(T):
    R = T[:3, :3]
    t = T[:3, 3]
    Ti = np.eye(4)
    Ti[:3, :3] = R.T
    Ti[:3, 3] = -R.T @ t
    return Ti


def so3_exp(w):
    return Rotation.from_rotvec(np.asarray(w, dtype=float)).as_matrix()


def so3_log(R):
    return Rotation.from_matrix(R).as_rotvec()


def rot_angle(R):
    """Geodesic angle (rad) of a rotation matrix."""
    c = (np.trace(R) - 1.0) / 2.0
    return float(np.arccos(np.clip(c, -1.0, 1.0)))


def T_from_rvec_tvec(rvec, tvec):
    import cv2
    R, _ = cv2.Rodrigues(np.asarray(rvec, dtype=float))
    return make_T(R, np.asarray(tvec, dtype=float).reshape(3))


def T_to_vec6(T):
    return np.concatenate([so3_log(T[:3, :3]), T[:3, 3]])


def vec6_to_T(v):
    return make_T(so3_exp(v[:3]), v[3:6])


def project_to_SO3(M):
    """Closest rotation matrix (in Frobenius norm) to M."""
    U, _, Vt = np.linalg.svd(M)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    return R


def quat_xyzw(R):
    return Rotation.from_matrix(R).as_quat().tolist()


def rot_err_deg(R_a, R_b):
    return float(np.degrees(rot_angle(R_a.T @ R_b)))


def look_at_R_W_C(forward, up=(0.0, 1.0, 0.0)):
    """Rotation W_R_C for an OpenCV camera whose optical axis (z_c) points along
    `forward` with image 'down' (y_c) aligned against world `up`."""
    z = np.asarray(forward, float)
    z = z / np.linalg.norm(z)
    x = np.cross(z, np.asarray(up, float))
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    return np.column_stack([x, y, z])


def twist_angle(R, axis):
    """Swing-twist decomposition: angle of the rotation R about unit `axis`."""
    q = Rotation.from_matrix(R).as_quat()  # x, y, z, w
    return float(2.0 * np.arctan2(np.dot(q[:3], axis), q[3]))


def rot_between(a, b):
    """Minimal rotation taking direction a onto direction b."""
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    v = np.cross(a, b)
    s, c = np.linalg.norm(v), float(np.dot(a, b))
    if s < 1e-9:
        return np.eye(3) if c > 0 else so3_exp(np.pi * _perp(a))
    return so3_exp(v / s * np.arctan2(s, c))


def _perp(a):
    p = np.cross(a, [1.0, 0, 0])
    if np.linalg.norm(p) < 1e-6:
        p = np.cross(a, [0, 1.0, 0])
    return p / np.linalg.norm(p)


# Camera <-> IMU (phone body) extrinsic rotation.
# Rear camera, portrait: x_c = x_b, y_c = -y_b, z_c = -z_b  (camera looks out of the back).
# Front camera: looks out of the screen (+z_b) and the browser mirrors x.
R_C_I_REAR = np.diag([1.0, -1.0, -1.0])
R_C_I_FRONT = np.diag([-1.0, -1.0, 1.0])
