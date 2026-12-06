"""
Section 9 evaluation metrics.

  e_p(k)        = || p_est(k) - p_gt(k) ||_2              translational error
  ATE RMSE      = sqrt( mean_k e_p(k)^2 )
  e_R(k)        = angle( R_est(k)^T R_gt(k) )              orientation error
  endpoint drift= e_p(last)
  drift / metre = endpoint drift / ground-truth path length  (x100 %)
  + loop-closure residuals, relocalisation time/error, marker detection rate,
    marker-map position/orientation error, processing rate.

Ground truth is either
  * the simulator's exact pose (synthetic experiments), or
  * surveyed floor waypoints: the user taps "Waypoint" when standing on a taped
    mark whose room coordinates were measured (real phone runs).
Errors are always computed for the ArUco-SLAM estimate AND the VIO-only baseline.
"""
import csv
import io

import numpy as np

from .se3 import rot_err_deg


def _path_len(P):
    return float(np.sum(np.linalg.norm(np.diff(P, axis=0), axis=1))) if len(P) > 1 else 0.0


def compute_metrics(slam, tracker=None, gt_landmarks=None, perf=None):
    frames = [f for f in slam.frames if f.mode not in ("INIT", "RELOC_SEARCH")]
    m = {
        "frames": len(slam.frames),
        "landmarks": len(slam.landmarks),
        "loop_closures": len(slam.loop_closures),
        "loop_residual_last": slam.loop_closures[-1]["residual"] if slam.loop_closures else None,
        "loop_residual_mean": float(np.mean([l["residual"] for l in slam.loop_closures])) if slam.loop_closures else None,
        "loop_residual_after": slam.loop_closures[-1]["residual_after"] if slam.loop_closures else None,
        "reloc_time_ms": slam.reloc_time_ms,
        "reloc_error_m": slam.reloc_error_m,
        "detection_rate": tracker.detection_rate() if tracker else None,
        "rejected_detections": tracker.n_rejected if tracker else None,
        "rejected_marker_frames": getattr(slam, "rejected", 0),
        "rejected_loops": getattr(slam, "rejected_loops", 0),
    }
    if frames:
        P = np.array([f.T[:3, 3] for f in frames])
        B = np.array([f.T_base[:3, 3] for f in frames])
        m["path_length_est"] = _path_len(P)
        m["vio_only_fraction"] = 100.0 * sum(f.mode == "VIO_ONLY" for f in frames) / len(frames)

    gt_frames = [f for f in frames if f.gt is not None]
    wp_frames = [f for f in frames if f.waypoint is not None and not np.isnan(f.waypoint).any()]
    if gt_frames:
        P = np.array([f.T[:3, 3] for f in gt_frames])
        B = np.array([f.T_base[:3, 3] for f in gt_frames])
        G = np.array([f.gt[:3, 3] for f in gt_frames])
        es = np.linalg.norm(P - G, axis=1)
        eb = np.linalg.norm(B - G, axis=1)
        L = _path_len(G)
        m.update({
            "gt_source": "simulator",
            "ate_slam": float(np.sqrt(np.mean(es ** 2))),
            "ate_base": float(np.sqrt(np.mean(eb ** 2))),
            "max_err_slam": float(es.max()), "max_err_base": float(eb.max()),
            "err_slam_now": float(es[-1]), "err_base_now": float(eb[-1]),
            "end_drift_slam": float(es[-1]), "end_drift_base": float(eb[-1]),
            "path_length_gt": L,
            "drift_pct_slam": 100.0 * es[-1] / L if L > 0.5 else None,
            "drift_pct_base": 100.0 * eb[-1] / L if L > 0.5 else None,
            "rot_err_slam": float(np.mean([rot_err_deg(f.T[:3, :3], f.gt[:3, :3]) for f in gt_frames[::3]])),
            "rot_err_base": float(np.mean([rot_err_deg(f.T_base[:3, :3], f.gt[:3, :3]) for f in gt_frames[::3]])),
        })
    elif wp_frames:
        P = np.array([f.T[:3, 3] for f in wp_frames])
        B = np.array([f.T_base[:3, 3] for f in wp_frames])
        G = np.array([f.waypoint for f in wp_frames])
        # waypoints only constrain the floor-plane position (x, z); height is the hand height
        es = np.linalg.norm((P - G)[:, [0, 2]], axis=1)
        eb = np.linalg.norm((B - G)[:, [0, 2]], axis=1)
        L = m.get("path_length_est", 0.0)
        m.update({
            "gt_source": f"{len(wp_frames)} waypoints",
            "ate_slam": float(np.sqrt(np.mean(es ** 2))), "ate_base": float(np.sqrt(np.mean(eb ** 2))),
            "err_slam_now": float(es[-1]), "err_base_now": float(eb[-1]),
            "end_drift_slam": float(es[-1]), "end_drift_base": float(eb[-1]),
            "drift_pct_slam": 100.0 * es[-1] / L if L > 0.5 else None,
            "drift_pct_base": 100.0 * eb[-1] / L if L > 0.5 else None,
        })

    if gt_landmarks:
        pe, re = [], []
        for mid, T_gt in gt_landmarks.items():
            lm = slam.landmarks.get(mid)
            if lm is not None:
                pe.append(np.linalg.norm(lm.T[:3, 3] - T_gt[:3, 3]))
                re.append(rot_err_deg(lm.T[:3, :3], T_gt[:3, :3]))
        if pe:
            m["marker_pos_err"] = float(np.mean(pe))
            m["marker_rot_err"] = float(np.mean(re))
    if perf:
        m.update(perf)
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()}


def error_series(slam, every=1):
    """Per-frame (t, err_slam, err_base) for charts (simulator ground truth only)."""
    out = []
    for f in slam.frames[::every]:
        if f.gt is not None and f.mode not in ("INIT", "RELOC_SEARCH"):
            out.append([round(f.t, 3), round(float(np.linalg.norm(f.T[:3, 3] - f.gt[:3, 3])), 4),
                        round(float(np.linalg.norm(f.T_base[:3, 3] - f.gt[:3, 3])), 4)])
    return out


def trajectory_csv(slam):
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["frame", "t", "mode", "slam_x", "slam_y", "slam_z", "base_x", "base_y", "base_z",
                "gt_x", "gt_y", "gt_z", "err_slam", "err_base", "markers", "loop", "waypoint"])
    for f in slam.frames:
        p, b = f.T[:3, 3], f.T_base[:3, 3]
        g = f.gt[:3, 3] if f.gt is not None else None
        row = [f.idx, round(f.t, 4), f.mode, *np.round(p, 4), *np.round(b, 4)]
        row += list(np.round(g, 4)) if g is not None else ["", "", ""]
        row += [round(float(np.linalg.norm(p - g)), 4), round(float(np.linalg.norm(b - g)), 4)] if g is not None else ["", ""]
        row += [" ".join(str(o[0]) for o in f.obs), int(f.loop),
                "" if f.waypoint is None else " ".join(f"{v:.3f}" for v in f.waypoint)]
        w.writerow(row)
    return buf.getvalue()


SUMMARY_FIELDS = ["experiment", "frames", "path_length_gt", "path_length_est", "ate_slam", "ate_base",
                  "end_drift_slam", "end_drift_base", "drift_pct_slam", "drift_pct_base",
                  "rot_err_slam", "rot_err_base", "loop_closures", "loop_residual_mean",
                  "loop_residual_after", "rejected_loops", "reloc_time_ms", "reloc_error_m", "detection_rate",
                  "marker_pos_err", "marker_rot_err", "vio_only_fraction", "fps", "proc_ms"]


def summary_csv(results):
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(SUMMARY_FIELDS)
    for name, m in results.items():
        w.writerow([name] + [m.get(k, "") if m.get(k) is not None else "" for k in SUMMARY_FIELDS[1:]])
    return buf.getvalue()
