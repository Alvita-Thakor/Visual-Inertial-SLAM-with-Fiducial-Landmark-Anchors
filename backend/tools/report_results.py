"""Reproduce every number and figure of the technical report from the recorded datasets.

    cd backend
    python tools/report_results.py

Replays each final dataset through the current code (deterministic), writes
app/storage/results/report_results.json and the figures in app/storage/results/figs/.
Experiment 4 loads the saved map app/storage/maps/exp3_map.json.
"""
import sys, json, csv, time, glob, os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np, cv2
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from app.core.dataset import DatasetReader
from app.core.pipeline import SlamPipeline
from app.core.calibration import CameraCalibration, ImuBiasCalibrator
from app.core.metrics import compute_metrics
DS = str(ROOT / 'app' / 'storage' / 'datasets') + '/'
OUT = str(ROOT / 'app' / 'storage' / 'results') + '/'
os.makedirs(OUT + 'figs', exist_ok=True)
# approximate surveyed marker positions, SYSTEM frame (x_user-1.3, z), and wall normal (unit, floor plane)
L2 = {0:((0,0),(0,1)),3:((1.0,0),(0,1)),1:((3.4,1.5),(-1,0)),2:((3.4,3.2),(-1,0)),4:((2.1,6.5),(0,-1)),5:((-1.3,3.0),(1,0)),6:((-1.3,5.0),(1,0))}
L3 = {0:((0,0),(0,1)),3:((1.0,0),(0,1)),6:((2.75,0),(0,1)),1:((3.4,1.5),(-1,0)),2:((3.4,3.2),(-1,0)),4:((3.4,4.95),(-1,0))}
EXPS = {
 'exp1': dict(name='Exp 1 - simple L-path', layout=3, runs=['run_20261206_215118','run_20261206_215200','run_20261206_215236'], path=4.1, loop=False),
 'exp2': dict(name='Exp 2 - marker loss', layout=3, runs=['run_20261206_221752','run_20261206_221917','run_20261206_222001'], path=8.2, loop=True),
 'exp3': dict(name='Exp 3 - closed loop (dense)', layout=2, runs=['run_20261206_183439','run_20261206_183544','run_20261206_183655'], path=11.2, loop=True),
 'exp4': dict(name='Exp 4 - relocalisation', layout=2, runs=['run_20261206_185459','run_20261206_190009','run_20261206_190118'], path=3.5, loop=False, reloc=True),
 'exp5a': dict(name='Exp 5 - dim light', layout=2, runs=['run_20261206_190723'], path=11.2, loop=True),
 'exp5b': dict(name='Exp 5 - dim + fast motion', layout=2, runs=['run_20261206_191423','run_20261206_191453'], path=11.2, loop=True),
 'ext': dict(name='Extension - sparse markers', layout=2, runs=['run_20261206_192001','run_20261206_192036'], path=11.2, loop=True),
}
MAP = json.load(open(ROOT / 'app' / 'storage' / 'maps' / 'exp3_map.json'))
det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50))

def replay(r, reloc=False):
    D = DS + r
    rd = DatasetReader(D); c = CameraCalibration().from_dict(rd.meta['calibration'])
    p = SlamPipeline(c, ImuBiasCalibrator(), source='replay'); ic = rd.meta['imu_calib']
    p.imu_calib.accel_bias = np.array(ic['accel_bias']); p.imu_calib.gyro_bias = np.array(ic['gyro_bias']); p.imu_calib.calibrated = True
    p.reset()
    if reloc: p.load_map(MAP, reloc=True)
    times = []
    for t, img, imu, wp, has in rd.iterate():
        if has: p.request_waypoint(wp)
        t0 = time.perf_counter(); p.process(t, img, imu, annotate=False); times.append(time.perf_counter() - t0)
    return rd, p, np.array(times)

def image_stats(rd, D):
    br, sh, vis = [], [], []
    for i, (idx, t, fn) in enumerate(rd.frames):
        g = cv2.imread(f'{D}/frames/{fn}', 0)
        _, ids, _ = det.detectMarkers(g)
        vis.append(ids is not None and any(x < 10 for x in ids.flatten()))
        if i % 10 == 0: br.append(g.mean()); sh.append(cv2.Laplacian(g, cv2.CV_64F).var())
    return float(np.mean(br)), float(np.mean(sh)), vis

missing = [r for E in EXPS.values() for r in E['runs'] if not os.path.isdir(DS + r)]
if missing:
    sys.exit('Missing datasets (unzip the dataset package into app/storage/datasets/ first): ' + ', '.join(missing))
rows = []; runs_store = {}
for key, E in EXPS.items():
    GT = L2 if E['layout'] == 2 else L3
    for r in E['runs']:
        D = DS + r
        rd, p, times = replay(r, E.get('reloc', False))
        s = p.slam; m = compute_metrics(s, p.tracker)
        w = [f for f in s.frames if f.waypoint is not None]
        es = [float(np.linalg.norm(f.T[[0,2],3] - f.waypoint[[0,2]])) for f in w]
        eb = [float(np.linalg.norm(f.T_base[[0,2],3] - f.waypoint[[0,2]])) for f in w]
        br, sh, vis = image_stats(rd, D)
        fr = [x[1] for x in rd.frames]
        # longest blind stretch
        best = cur = 0
        for i, v in enumerate(vis + [True]):
            if not v: cur += 1
            else:
                if cur > best: best, bend = cur, i - 1
                cur = 0
        blind_s = (fr[bend] - fr[bend - best + 1]) / 1000 if best else 0
        # marker errors
        merr, oerr = {}, {}
        for i, lm in s.landmarks.items():
            if i in GT and i != 0:
                merr[i] = float(np.linalg.norm(lm.T[[0,2],3] - np.array(GT[i][0])))
                n = lm.T[[0,2],2]; n = n / np.linalg.norm(n); e = np.array(GT[i][1], float)
                oerr[i] = float(np.degrees(np.arccos(np.clip(n @ e, -1, 1))))
        row = dict(exp=key, run=r, layout=E['layout'], taps=len(w),
                   wp_slam=es, wp_vio=eb, ate_slam=m.get('ate_slam'), ate_vio=m.get('ate_base'),
                   det=m['detection_rate'], vio_only=m['vio_only_fraction'], landmarks=m['landmarks'],
                   loops=[(l['residual'], l['residual_after'], l['opt_ms']) for l in s.loop_closures],
                   gap_slam=float(np.linalg.norm(w[-1].T[[0,2],3] - w[0].T[[0,2],3])) if E['loop'] else None,
                   gap_vio=float(np.linalg.norm(w[-1].T_base[[0,2],3] - w[0].T_base[[0,2],3])) if E['loop'] else None,
                   dur=(fr[-1] - fr[0]) / 1000, nframes=len(fr), cam_fps=len(fr) / ((fr[-1] - fr[0]) / 1000),
                   proc_ms_mean=float(times.mean() * 1000), proc_ms_p95=float(np.percentile(times, 95) * 1000),
                   bright=br, sharp=sh, blind_s=blind_s, marker_err=merr, orient_err=oerr,
                   seen=sorted({d for f in s.frames for (d, *_) in f.obs}), path=E['path'])
        if E.get('reloc'):
            rel = next((f.idx for f in s.frames if f.mode != 'RELOC_SEARCH'), None)
            first = next((i for i, v in enumerate(vis) if v), None)
            row['reloc_latency_ms'] = fr[rel] - fr[first] if rel is not None and first is not None else None
        rows.append(row)
        runs_store[r] = dict(T=np.array([f.T[[0,2],3] for f in s.frames]), B=np.array([f.T_base[[0,2],3] for f in s.frames]),
                             modes=[f.mode for f in s.frames], wp=[(f.T[[0,2],3], f.T_base[[0,2],3], f.waypoint[[0,2]]) for f in w],
                             lms={i: lm.T[[0,2],3] for i, lm in s.landmarks.items()})
        print(key, r, 'ATE', row['ate_slam'], row['ate_vio'], 'gap', row['gap_slam'], row['gap_vio'], flush=True)

json.dump(rows, open(OUT + 'report_results.json', 'w'), indent=1, default=float)
R = rows; T = runs_store


# ---------------------------------------------------------------- figures
from matplotlib.collections import LineCollection
SH = 1.3
def plot(run, layout, title, fname, labels):
    d = T[run]; GT = L2 if layout == 2 else L3
    fig, ax = plt.subplots(figsize=(6.2, 7.4), dpi=150)
    ax.add_patch(plt.Rectangle((0, 0), 4.7, 6.5, fill=False, lw=1.2, ec='0.55'))
    ax.text(2.35, -0.25, 'front wall', ha='center', fontsize=8, color='0.4')
    for i, ((x, z), w) in GT.items():
        ax.plot(x + SH, z, 's', ms=8, mfc='none', mec='0.25', mew=1.4)
        ax.annotate(f'M{i}', (x + SH, z), xytext=(5, 5), textcoords='offset points', fontsize=8, color='0.25')
    for i, p in d['lms'].items():
        ax.plot(p[0] + SH, p[1], 'x', color='tab:green', ms=7, mew=1.8)
    P = d['T'] + [SH, 0]; B = d['B'] + [SH, 0]
    loc = np.array([m == 'ARUCO_LOCK' for m in d['modes']])
    keep = np.array([m not in ('INIT', 'RELOC_SEARCH') for m in d['modes']])
    seg = np.stack([P[:-1], P[1:]], 1); ok = keep[:-1] & keep[1:]
    col = np.where(loc[1:], 'tab:blue', 'tab:orange')
    ax.add_collection(LineCollection(seg[ok], colors=col[ok], lw=2.2))
    ax.plot(B[keep, 0], B[keep, 1], '--', color='tab:red', lw=1.4)
    for k, (s, b, g) in enumerate(d['wp']):
        g = g + [SH, 0]; s = s + [SH, 0]
        ax.plot(*g, 'o', ms=10, mfc='white', mec='k', mew=1.5, zorder=5)
        ax.annotate(labels[k], g, xytext=(-14, -14), textcoords='offset points', fontsize=10, fontweight='bold')
        ax.plot([g[0], s[0]], [g[1], s[1]], ':', color='tab:blue', lw=1)
        ax.plot(*s, 'o', ms=5, color='tab:blue', zorder=6)
    h = [plt.Line2D([], [], color='tab:blue', lw=2.2, label='SLAM, marker in view'),
         plt.Line2D([], [], color='tab:orange', lw=2.2, label='SLAM, no marker (VIO only)'),
         plt.Line2D([], [], color='tab:red', ls='--', lw=1.4, label='VIO-only baseline'),
         plt.Line2D([], [], marker='o', ls='', mfc='white', mec='k', ms=9, label='Surveyed floor spot'),
         plt.Line2D([], [], marker='s', ls='', mfc='none', mec='0.25', ms=8, label='Surveyed marker'),
         plt.Line2D([], [], marker='x', ls='', color='tab:green', ms=7, mew=1.8, label='Mapped marker')]
    ax.legend(handles=h, loc='lower left', fontsize=7.5, framealpha=0.9)
    ax.set_xlim(-0.6, 5.6); ax.set_ylim(7.3, -0.7); ax.set_aspect('equal')
    ax.set_xlabel('x along front wall (m)'); ax.set_ylabel('z into the room (m)')
    ax.set_title(title, fontsize=10.5); ax.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(OUT + 'figs/' + fname); plt.close(fig)

plot('run_20261206_215200', 3, 'Exp 1, simple L-path (run 215200)', 'exp1.png', 'ABC')
plot('run_20261206_221752', 3, 'Exp 2, marker loss (run 221752)', 'exp2.png', ['A','B','C','D','A\''])
plot('run_20261206_183544', 2, 'Exp 3, closed loop, 7 markers (run 183544)', 'exp3.png', ['A','B','C','D','A\''])
plot('run_20261206_190009', 2, 'Exp 4, relocalisation on saved map (run 190009)', 'exp4.png', ['D','A'])
plot('run_20261206_191453', 2, 'Exp 5, dim light + fast motion (run 191453)', 'exp5.png', ['A','B','C','D','A\''])
plot('run_20261206_192001', 2, 'Extension, sparse markers: 0 and 3 only (run 192001)', 'ext.png', ['A','B','C','D','A\''])

# summary figure: start-to-end gap for the loop experiments, mean with min/max
groups = [('Exp 2\nmarker loss','exp2'),('Exp 3\ndense loop','exp3'),('Exp 5\ndim','exp5a'),('Exp 5\ndim+fast','exp5b'),('Ext.\nsparse','ext')]
fig, ax = plt.subplots(figsize=(7, 3.6), dpi=150)
xs = np.arange(len(groups)); w = 0.36
for off, key, c, lab in [(-w/2, 'gap_slam', 'tab:blue', 'SLAM (with ArUco)'), (w/2, 'gap_vio', 'tab:red', 'VIO-only')]:
    m, lo, hi = [], [], []
    for _, g in groups:
        v = [r[key] for r in R if r['exp'] == g]; m.append(np.mean(v)); lo.append(np.mean(v) - min(v)); hi.append(max(v) - np.mean(v))
    ax.bar(xs + off, m, w, color=c, alpha=0.85, label=lab, yerr=[lo, hi], capsize=3, error_kw=dict(lw=1))
    for x, v in zip(xs + off, m): ax.text(x, v + 0.04, f'{v:.2f}', ha='center', fontsize=7.5)
ax.set_xticks(xs); ax.set_xticklabels([g for g, _ in groups], fontsize=8.5)
ax.set_ylabel('start-to-end gap (m)'); ax.set_title('Returning to the start spot: drift with and without ArUco constraints\n(bars = mean, whiskers = min-max over runs)', fontsize=9.5)
ax.legend(fontsize=8); ax.grid(axis='y', alpha=0.3); fig.tight_layout(); fig.savefig(OUT + 'figs/summary_gap.png'); plt.close(fig)
print('written', OUT + 'report_results.json and figs/')
