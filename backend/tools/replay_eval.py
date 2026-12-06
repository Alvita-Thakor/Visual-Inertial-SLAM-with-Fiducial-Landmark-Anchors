"""Replay recorded datasets offline and compare estimator variants.

    python tools/replay_eval.py                      # every dataset in app/storage/datasets
    python tools/replay_eval.py run_20261206_163652  # selected datasets (names or paths)

Variants (same recorded data, same calibration as stored in each dataset's meta.json):
    original : loop handling as first implemented (robust_loops=False)
    improved : chi-square gate + real-loop test + honest landmark variances (robust_loops=True)
    no_pgo   : improved, but no pose-graph optimisation at loop closures (ablation)

Prints a per-dataset table and writes app/storage/replay_eval.csv.
Waypoint errors are horizontal (x, z) distances between the estimate and the
surveyed floor mark at each Waypoint tap.  Replays are deterministic.
"""
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.core.calibration import CameraCalibration, ImuBiasCalibrator  # noqa: E402
from app.core.dataset import DatasetReader  # noqa: E402
from app.core.metrics import compute_metrics  # noqa: E402
from app.core.pipeline import SlamPipeline  # noqa: E402

DATASETS = ROOT / "app" / "storage" / "datasets"
VARIANTS = {"original": dict(robust=False, pgo=True),
            "improved": dict(robust=True, pgo=True),
            "no_pgo": dict(robust=True, pgo=False)}


def replay(path, robust=True, pgo=True):
    rd = DatasetReader(path)
    calib = CameraCalibration().from_dict(rd.meta["calibration"])
    pipe = SlamPipeline(calib, ImuBiasCalibrator(), source=f"replay:{Path(path).name}")
    ic = rd.meta.get("imu_calib", {})
    if ic.get("calibrated"):
        pipe.imu_calib.accel_bias = np.array(ic["accel_bias"])
        pipe.imu_calib.gyro_bias = np.array(ic["gyro_bias"])
        pipe.imu_calib.calibrated = True
    pipe.slam.robust_loops = robust
    pipe.slam.use_pgo = pgo
    pipe.reset()
    for t, img, imu, wp, has_wp in rd.iterate():
        if has_wp:
            pipe.request_waypoint(wp)
        pipe.process(t, img, imu, annotate=False)
    s = pipe.slam
    m = compute_metrics(s, pipe.tracker)
    wp_slam, wp_base = [], []
    for f in s.frames:
        if f.waypoint is not None:
            g = np.asarray(f.waypoint)[[0, 2]]
            wp_slam.append(float(np.linalg.norm(f.T[[0, 2], 3] - g)))
            wp_base.append(float(np.linalg.norm(f.T_base[[0, 2], 3] - g)))
    return m, s.loop_closures, wp_slam, wp_base


def fmt(v, n=2):
    return "-" if v is None else f"{v:.{n}f}"


def main(args):
    paths = [Path(a) if Path(a).exists() else DATASETS / a for a in args] or \
        sorted(p for p in DATASETS.iterdir() if p.is_dir() and (p / "meta.json").exists())
    rows = []
    for p in paths:
        print(f"\n== {p.name}")
        for name, v in VARIANTS.items():
            m, lcs, ws, wb = replay(p, v["robust"], v["pgo"])
            lc_txt = ", ".join(f"{l['residual']:.2f}->{fmt(l['residual_after'])}" for l in lcs) or "none"
            print(f"  {name:9s} ATE slam {fmt(m.get('ate_slam'))}  vio {fmt(m.get('ate_base'))}  "
                  f"wp slam [{', '.join(f'{e:.2f}' for e in ws)}]  "
                  f"loops {len(lcs)} ({lc_txt})  rejected loops {m.get('rejected_loops', 0)}  "
                  f"rejected frames {m.get('rejected_marker_frames', 0)}")
            rows.append({"dataset": p.name, "variant": name, "ate_slam": m.get("ate_slam"),
                         "ate_vio_only": m.get("ate_base"), "end_drift_slam": m.get("end_drift_slam"),
                         "end_drift_vio_only": m.get("end_drift_base"),
                         "waypoint_err_slam": " ".join(f"{e:.3f}" for e in ws),
                         "waypoint_err_vio_only": " ".join(f"{e:.3f}" for e in wb),
                         "loop_closures": len(lcs),
                         "loop_residuals_before": " ".join(f"{l['residual']:.3f}" for l in lcs),
                         "loop_residuals_after": " ".join(fmt(l["residual_after"], 3) for l in lcs),
                         "rejected_loops": m.get("rejected_loops", 0),
                         "rejected_marker_frames": m.get("rejected_marker_frames", 0),
                         "landmarks": m.get("landmarks"), "detection_rate": m.get("detection_rate"),
                         "vio_only_fraction": m.get("vio_only_fraction")})
    with_gt = [r for r in rows if r["ate_slam"] is not None]
    if with_gt:
        print("\nMean over datasets with ground truth:")
        for name in VARIANTS:
            a = [r["ate_slam"] for r in with_gt if r["variant"] == name]
            b = [r["ate_vio_only"] for r in with_gt if r["variant"] == name]
            print(f"  {name:9s} ATE SLAM {np.mean(a):.3f} m   ATE VIO-only {np.mean(b):.3f} m   (n={len(a)})")
    out = ROOT / "app" / "storage" / "replay_eval.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwritten {out}")


if __name__ == "__main__":
    main(sys.argv[1:])
