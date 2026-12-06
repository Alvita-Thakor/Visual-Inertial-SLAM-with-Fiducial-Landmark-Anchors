# IE415 — Visual–Inertial SLAM with Fiducial Landmark Anchors

**Group 9:** Alvita Thakor (202401012, group leader) · Kanika Pal (202401082) · Mrunali Parmar (202401122)

**Architecture C (phone–laptop hybrid).** A phone streams camera frames and IMU over Wi-Fi from a web page, with no app install. The laptop runs our own VIO + ArUco + pose-graph SLAM in Python. Both the laptop dashboard and the phone show the live 3-D room map, the trajectories and the metrics.

There is no ARCore/ARKit and no black-box SLAM. Every estimation step is our code, built on OpenCV/NumPy/SciPy primitives (see [§7](#7-what-we-implemented-vs-reused-handout-13)).

---

## 1. Folder structure

```
vio-aruco-slam/
├── aruco_markers_15cm.pdf          # ready to print: IDs 0–7 (15 cm) + checkerboard
├── backend/
│   ├── requirements.txt
│   ├── run_server.py               # makes the self-signed HTTPS cert, starts FastAPI on :8000
│   ├── tools/
│   │   ├── generate_markers_pdf.py # exact-scale A4 marker / checkerboard PDF
│   │   ├── fake_phone.py           # streams a synthetic run over /ws/mobile (test without a phone)
│   │   ├── replay_eval.py          # replays recorded datasets through estimator variants (ablation)
│   │   └── report_results.py       # reproduces every number and figure of the technical report
│   └── app/
│       ├── main.py                 # REST API + WebSocket hub (/ws/mobile, /ws/dashboard)
│       ├── core/
│       │   ├── se3.py              # SE(3)/SO(3) helpers, camera–IMU extrinsics
│       │   ├── clock_sync.py       # NTP-style phone↔laptop clock offset, IMU ring buffer
│       │   ├── calibration.py      # K, D (checkerboard), IMU bias calibration
│       │   ├── aruco_tracker.py    # ArUco detect, IPPE pose, covariance model
│       │   ├── vio_estimator.py    # KLT + E-matrix / gyro-aided VO, IMU propagation (15-state)
│       │   ├── graph_slam.py       # anchor, landmarks, Kalman update, loop closure PGO, relocalisation
│       │   ├── pipeline.py         # per-frame pipeline shared by live / replay / simulator
│       │   ├── metrics.py          # Section 9 metrics + CSV export
│       │   ├── dataset.py          # recording and replay of phone datasets
│       │   ├── experiment_simulator.py  # synthetic room + the 5 Section-8 experiments
│       │   └── markers.py          # marker sheet / checkerboard rendering
│       └── storage/
│           ├── maps/exp3_map.json  # map saved from closed-loop run 183544 (used in Experiment 4)
│           ├── datasets/           # recorded runs (see the separate dataset package for all final runs)
│           ├── results/            # report_results.json + figs/ (written by report_results.py)
│           └── replay_eval.csv     # ablation table (written by replay_eval.py)
└── frontend/                       # no build step, no CDN: works on an offline hotspot
    ├── index.html  js/dashboard.js # laptop mission control  (/)
    ├── mobile.html js/mobile.js    # phone app                (/mobile)
    ├── js/map3d.js                 # shared 3-D map renderer + line chart
    ├── js/store.js                 # shared client state / websocket
    └── css/app.css
```

---

## 2. Install and run (step by step)

**Requirements:** Python 3.9+ on the laptop. A phone with Chrome (Android) or Safari (iOS), on the same Wi-Fi as the laptop. A phone hotspot shared to the laptop also works.

```bash
cd vio-aruco-slam/backend
```

```bash
pip install -r requirements.txt
```

```bash
python run_server.py
```

The console prints two addresses:

```
Laptop dashboard : https://localhost:8000/
Phone            : https://192.168.x.x:8000/mobile
```

1. **Laptop:** open `https://localhost:8000/`. The browser warns about the certificate because it is self-signed and local only. Click *Advanced → Proceed*.
2. **Phone:** on the dashboard click **📱 Pair phone** and scan the QR code. Accept the same certificate warning on the phone.
3. On the phone tap **▶ Start** and allow camera and motion sensors. iOS asks for the motion permission separately.
4. Hold the phone **upright in portrait**, rear camera forward. Start facing **marker ID 0**: the first well-conditioned view of it becomes the room origin.

> **Why HTTPS?** Mobile browsers only expose `getUserMedia` (camera) and `DeviceMotionEvent` (IMU) on secure origins. `run_server.py` creates a certificate with SANs `localhost, 127.0.0.1, <LAN IP>` and regenerates it when the LAN IP changes.
>
> **Windows firewall:** allow Python on *private networks* when prompted, or the phone cannot connect.

**No phone yet?** Click any experiment button on the dashboard (synthetic room), or stream a synthetic run through the real phone path:

```bash
python tools/fake_phone.py --url wss://localhost:8000/ws/mobile --exp closed_loop
```

**Headless (prints all metrics, good for the report):**

```bash
python -m app.core.experiment_simulator
```

---

## 3. Setting up the real room (Handout §8)

1. **Print** `aruco_markers_15cm.pdf` at **100 % / actual size** (never "fit to page"). Measure the black square with a ruler; it should be 15.0 cm.
2. **Place 8 markers (IDs 0–7) upright on the walls**, about 1.2–1.5 m high, spread around the room. Put **ID 0** on the wall where you start. Write down each marker's position, height and orientation for the report.
3. **Dashboard → ⚙ Calibration:**
   - **Marker size** = the measured edge in metres (0.15).
   - **Camera intrinsics:** print the checkerboard (last PDF page) and click *Start capture*. Stream the board from about 15 different angles from the phone, then *Compute*. The RMS reprojection error is shown (aim for < 0.5 px). Without this, K defaults to about a 65° field of view.
   - **IMU bias:** put the phone flat on a table, click *Calibrate IMU bias*, and keep it still for 3 s.
   - **Ground-truth waypoints:** tape 4 marks on the floor and measure their (x, z) in the frame of marker 0 (x to the right of ID 0, z away from the wall into the room, y up). Enter them as JSON, e.g. `[[0,-1.3,2],[1.5,-1.3,2],[1.5,-1.3,3.5],[0,-1.3,3.5]]`. Tap **⚑ Waypoint** on the phone each time you stand on the next mark.
4. Click **● Start recording** before each real run so the dataset (frames, IMU, timestamps, waypoints, calibration) is saved and can be **replayed** later from *Calibration → Datasets*.

### The five experiments with the real phone

| # | What to do | What to show |
|---|---|---|
| 1 Simple path | Walk an L or rectangle over the taped marks, tapping Waypoint at each corner | SLAM vs VIO-only error at the waypoints |
| 2 Marker loss | Walk about 3–5 m facing a wall with no markers (or cover the lens briefly), then look back at a marker | Continuous VIO (amber segment), then the snap back when a marker reappears |
| 3 Closed loop | Start at ID 0, go round the room, return to ID 0 | Loop-closure event, residual before/after PGO, endpoint drift |
| 4 Repeat run | After run 3: **💾 Save map**, then **⌖ Relocalise**, then start from anywhere | Relocalisation time (ms) and error |
| 5 Difficult | Dim lights / fast motion / views over 60° / partly cover markers | Detection rate, rejected detections, error growth |

Then **⬇ Report CSV** (summary of all runs), **⬇ Trajectory CSV** (per-frame poses) and **⬇ Map JSON**.

---

## 4. Coordinate frames and state

| Frame | Definition |
|---|---|
| **W** (world/room) | the frame of the anchor marker (ID 0): x right, **y up** (markers mounted upright), z into the room |
| **C_k** (camera) | OpenCV convention: x right, y down, z forward |
| **I_k** (IMU/phone body) | W3C DeviceMotion: x right, y towards the top of the screen, z out of the screen |
| **M_i** (marker) | ArUco convention: x right, y up, z out of the marker |

Camera–IMU extrinsic rotation (rear camera, portrait): `C_R_I = diag(1, −1, −1)`. The lever arm (a few cm) is neglected.

**State** (handout §5): `x_k = [p_k, v_k, q_k, b_a, b_ω]` (15 DoF in error-state form), with p and v in W, `q = W_R_I`, and the biases in I.

### 4.1 Synchronisation (`clock_sync.py`)
Camera frames and IMU samples are both stamped with the phone's `performance.now()`, so they share one clock. For each frame k, the estimator uses exactly the IMU samples in (t_{k−1}, t_k] from a ring buffer. The phone↔laptop offset (used for latency) is estimated NTP-style: `offset = t_s − (t_0 + t_3)/2`, keeping the minimum-RTT sample.

### 4.2 IMU propagation (`vio_estimator.py`)
```
W_R_I ← W_R_I · Exp((ω_m − b_ω)Δt)
a_W   = W_R_I (f_m − b_a) − f_up          (f_up = specific force of gravity in W)
p ← p + vΔt + ½a_WΔt² ,  v ← (v + a_WΔt)·e^{−Δt/τ}
```
On top of this:
- **ZUPT** when |f| and |ω| are steady.
- **Pedestrian height prior:** the vertical velocity decays with τ_z = 1 s.
- **Slow accelerometer tilt correction** (Mahony, about 20 s time constant).

### 4.3 Visual odometry
1. Shi-Tomasi corners, tracked with pyramidal Lucas–Kanade.
2. The direction of motion comes from a **gyro-aided 2-point RANSAC**. With the rotation known, the epipolar constraint `t·(R x₁ × x₂) = 0` is linear in t.
3. The **5-point essential matrix** (`findEssentialMat` + cheirality decomposition) is also computed. Its rotation is fused only when it agrees with the gyro to within 1.5°.
4. Monocular VO has no scale, so **scale comes from the IMU speed**: `Δp = |Δp_IMU| · dir_W`.

### 4.4 ArUco measurements (`aruco_tracker.py`)
- **Detection:** `ArucoDetector(DICT_4X4_50)` with sub-pixel corners.
- **Pose:** `solvePnPGeneric(IPPE_SQUARE)` returns both planar solutions; the ambiguity is resolved with the predicted pose.
- **Quality:** reprojection RMSE and the viewing angle θ_view are reported. Detections with θ > 78° or reprojection > 4 px are rejected.
- **Covariance:** σ_p = σ₀·d / cos θ_view, so **Λ ∝ d²/cos²θ_view**.

### 4.5 The four marker roles (`graph_slam.py`)
- **Anchor**
  - The first *well-conditioned* view of ID 0 (d < 2.5 m or θ > 25°) defines W: `W_T_C = W_T_M (C_T_M)⁻¹`.
  - The orientation is **levelled with the IMU gravity vector**, and the whole past trajectory is re-expressed in W.
- **Landmarks**
  - A new marker is initialised as `W_T_M = W_T_C · C_T_M` with covariance `P_cam + Λ`.
  - It is refined by Kalman updates (leave-one-out camera pose when ≥ 2 markers are visible).
- **Measurement update** (every frame with known markers):
  - A *multi-marker PnP* over all known-marker corners, with the gyro-propagated rotation as a prior.
  - A Kalman update with the full 3×3 PnP covariance.
  - Markers correct **x, y, z and yaw** (4-DoF); roll and pitch stay with the gravity-referenced IMU, as in VINS-Mono.
- **Loop closure**
  - Triggered when a known marker is re-observed after a real absence: ≥ 15 frames **and** ≥ 2 s **and** ≥ 1 m walked since it was last seen. (The first version used only the 15-frame rule, so a marker lost for a second during a turn counted as a "loop".)
  - The candidate must pass a **χ² gate** (3 dof, 99 %): the disagreement between prediction and marker is compared with the filter covariance + PnP covariance + a 15 cm floor (body sway in turns) + 0.30 m per metre walked since the marker was last seen (step-counting drift measured in the real marker-loss runs). A failing candidate is rejected and shown in red; if the disagreement persists for 8 frames it is accepted anyway (then the estimate, not the marker, is wrong).
  - The residual ‖p_pred − p_marker‖ is logged, and a sparse nonlinear least-squares **pose graph** (`scipy.optimize.least_squares`, with a Jacobian sparsity pattern) is solved over the window since that marker was last seen:
  ```
  min_{X,L} Σ_k ‖r_VIO(X_k,X_k+1)‖²_Σ + Σ_(k,i) ‖r_marker(X_k,L_i,z_ki)‖²_Λ + priors
  ```
  - Σ uses about 12 % of the distance travelled. Keyframes are capped at 120, and in-between frames receive an interpolated correction.
  - In-between frames receive the interpolated correction of their neighbouring keyframes, split into a rotation about the frame's own position and a shift; frames just before the loop frame keep the previous keyframe's correction (the loop frame itself was just moved by its marker measurement).
  - After the solve, each landmark's variance comes from its own observations in the window (information sum, with a 5 cm / 0.02 rad pose floor). The first version forced every landmark to ≤ 3 cm and the camera to ≤ 2 cm, so a marker first seen from far away was suddenly "trusted" and later pulled the trajectory towards a wrong position.
  - The residual *after* is measured against the same reference as *before* (marker-only pose from the refined multi-marker PnP, with the optimised map). The first version compared against the raw single-marker pose, which made 4 of 10 real loop closures look worse than they were.
  - `GraphSLAM(robust_loops=False)` restores the original behaviour, and `use_pgo=False` keeps the loop logic but skips the solve; both are used for the comparison in §5.
- **Relocalisation**
  - With a saved `room_map.json` loaded, map markers are fixed. The first detection snaps the odometry into the room frame.
  - Time-to-relocalise and the relocalisation error are reported.

**Baseline (handout §11):** a second, identical VIO instance runs on the same inputs and never receives marker corrections. It is the red dashed **VIO-only** path. Both are aligned once at anchoring, so the comparison is fair.

---

## 5. Results

Full analysis: the technical report. Every number below is an offline replay of the recorded datasets through this code; replays are deterministic. To reproduce them, unzip the dataset package (`IE415_Group9_datasets.zip`) into `backend/app/storage/datasets/`, then run `python tools/report_results.py` from `backend/` (about 5 minutes; accuracy numbers are identical on every run, processing times vary slightly); it writes `app/storage/results/report_results.json` and the report's figures. This code package includes one representative run (`run_20261206_221752`, Experiment 2) so the replay can be tried straight away from the dashboard.

### 5.1 Real room (Android phone, 15 cm markers, approximate floor survey ±0.3–0.5 m)

| Experiment | Layout | Datasets (run_20261206_…) | SLAM with ArUco | VIO-only (same data) |
|---|---|---|---|---|
| 1 Simple L-path, 4.1 m | B, 6 markers | 215118, 215200, 215236 | ATE 0.86 m | 1.14 m |
| 2 Marker loss, 13–14.5 s blind | B, 6 markers | 221752, 221917, 222001 | start-to-end gap 0.08 m; error at B 0.33 m; ATE 0.57 m | 0.32 m; 0.96 m; 0.85 m |
| 3 Closed loop, 11.2 m | A, 7 markers | 183439, 183544, 183655 | start-to-end gap 0.37 m; loop residual 0.05–0.19 m after PGO; ATE 1.06 m | 0.89 m; ATE 0.73 m |
| 4 Relocalisation (map `exp3_map.json`) | A | 185459, 190009, 190118 | relocalised 72 ms after first sighting; 0.23 m error after 3.5 m | 1.53 m |
| 5 Dim light | A | 190723 | start-to-end gap 0.02 m | 0.26 m |
| 5 Dim + fast motion | A | 191423, 191453 | start-to-end gap 0.25 m; detection 50 % | 0.75 m |
| Extension: sparse (markers 0, 3 only) | A | 192001, 192036 | start-to-end gap 0.29 m; 2 landmarks | 1.27 m |

Layout A: markers 0 (1.3, 0), 3 (2.3, 0), 1 (4.7, 1.5), 2 (4.7, 3.2), 4 (3.4, 6.5), 5 (0, 3.0), 6 (0, 5.0). Layout B: 0, 3 and 6 (4.05, 0) on the front wall; 1, 2 and 4 (4.7, 4.95) on the right wall. Coordinates in metres from the front-left room corner (x along the front wall, z into the room); the system frame W has x shifted so that marker 0 is at x = 0.

Main findings: loop closure on the anchor cuts the start-to-end gap 2.4–13× in every loop experiment; markers in view improve tracking about 3× (Exp 2, spot B); landmarks seen once, alone and from ≥ 2.5 m are mapped 0.6–2.8 m off and then degrade the middle of a loop (Exp 3 mid-loop ATE 1.06 m vs 0.73 m VIO-only).

Excluded runs: `run_20261206_181420/181550/181845` (the phone's "invert accelerometer" box was ticked by mistake) and `run_20261206_220620` (gyro recorded turns with the opposite sign; one tap missing).

### 5.2 Ablation of the loop-closure design (`python tools/replay_eval.py <runs>`)

14 final runs with surveyed spots (Exp 1, 2, 3, 5, extension):

| variant | loop closures | mean ATE SLAM |
|---|---|---|
| original (`robust_loops=False`) | 14 | 0.960 m |
| final (default) | 12 | 0.967 m |
| final without pose-graph solve (`use_pgo=False`) | 12 | 0.913 m |
| VIO-only baseline | – | 0.989 m |

The stricter loop rules removed two re-observations that were not real loops; the χ² gate rejected nothing in these runs. The pose-graph solve did not lower the mean waypoint error (helped 4 runs, hurt 6, no change in 4): the endpoint is corrected by the marker update either way, and the solve spreads the correction evenly with distance whereas the drift came mainly from heading errors at turns and mis-placed landmarks. Per-run numbers: `backend/app/storage/replay_eval.csv`.

### 5.3 Simulator (`python -m app.core.experiment_simulator`, exact ground truth)

Room 4 × 5 m, 8 markers of 20 cm, 640×480 @ 15 fps, IMU 100 Hz with biases and noise.

| experiment | path (m) | ATE SLAM | ATE VIO-only | end drift SLAM | end drift VIO | loop residual → after PGO | reloc |
|---|---|---|---|---|---|---|---|
| simple_path | 2.9 | **0.13** | 0.65 | 0.31 | 1.33 | – | – |
| marker_loss | 6.2 | **0.43** | 1.82 | 0.21 | 5.12 | 3.33 → 0.07 | – |
| closed_loop | 8.7 | **0.24** | 0.65 | 0.18 | 0.91 | 0.53 → 0.05 | – |
| repeat_reloc | 1.8 | **0.21** | 2.04 | 0.20 | 3.78 | – | 2400 ms / 0.29 m |
| difficult_condition | 11.7 | **0.51** | 0.98 | 0.36 | 2.03 | 1.37 → 0.06 | – |

### Development findings (we hit each of these while building it)
1. **Single-marker orientation is weakly observable.** A 20 cm marker seen frontally at 3 m has about 11° of IPPE rotation error, while its translation is accurate to 5 mm. Because `p_cam = −R·t`, that becomes about 0.6 m of camera-position error. Fixes: gate the anchor on view geometry, level with gravity, and use multi-marker PnP with a gyro prior.
2. **Tilt errors leak gravity.** 1° of roll/pitch error turns 0.17 m/s² of gravity into horizontal acceleration. That is why markers correct only yaw and position (4-DoF).
3. **A fast accelerometer tilt filter destroys the speed estimate.** It interprets walking accelerations as tilt. A 2 s time constant gave a speed scale of 0.4; 20 s gives 1.0.
4. **The 5-point essential matrix is unreliable on planar walls.** Using the gyro rotation and solving only for translation direction cut the median direction error from 9° to 2–4°.
5. **Covariance modelling matters.** Treating landmark uncertainty as independent pixel noise inflated the PnP covariance tenfold, and the filter stopped listening to good measurements.
6. **Loop closures need real absences and a gate.** A marker lost for one second during a turn counted as a "loop", a 2 m outlier was accepted, and landmark variances forced to 3 cm after a solve made a far-initialised marker "trusted". Fixed in §4.5.
7. **15 cm markers work to about 2 m with this phone (f ≈ 304 px)** and must be ahead of the walking direction: a portrait camera sees only about ±38° to each side.

### Real-phone test (dataset `run_20261108_163345`, Android Chrome, no markers)
35 s: phone still on a table, picked up, small hand movements, then about 15 steps straight ahead.
The first version, tuned only on simulated data, failed on it. These were the problems and the fixes:

| Problem seen on real data | Fix |
|---|---|
| Random texture decoded as markers ID 17 / 37, so the world was anchored on noise | accept only printed IDs 0–9; a new marker must appear in ≥ 2 of the last 4 frames |
| Chrome reports `rotationRate` as alpha = x, beta = y, gamma = z (not the W3C order), giving a 75° orientation error | `GyroAxisResolver` checks the 3 axis orders against gravity and locks the right one (0.9° error); the phone also sends Chrome order by default |
| The accelerometer is quantised to 0.1 m/s² at 60 Hz, so double integration gave 242 m and up to 20 m/s | **pedestrian dead-reckoning**: step detection (15/15 steps, 0 false steps during hand motion) × step length, direction from VO / phone heading |
| Gyro bias of about 0.6°/s while still | online bias estimate whenever the phone is truly at rest |
| Wrong tilt after the pick-up made yaw look like curvature | re-level when the gyro order is verified, plus fast tilt correction while the phone is quiet |

Result on that recording: **0.00 m** of movement while still or hand-held (was metres), **10.0 m** path for 15 steps (step length 0.65 m), and no height drift.
The walk still shows an S-shape of about 1.8 m sideways that follows the phone's measured swing (−40° then +43°); markers correct this in real runs.

## 6. Interface overview (handout §7)

**Laptop (`/`)**
- 3-D map with orbit, top-down, follow and fit views.
  - Markers: anchor gold, SLAM landmarks green, map landmarks blue.
  - Camera frustum, observation rays, ground-truth markers and path.
  - Loop-closure rings and waypoints.
- Annotated camera feed: green marker borders, 3-D axes, IDs, distance and angle, cyan optical-flow vectors.
- Live error chart (SLAM vs VIO) and IMU oscilloscope.
- Section 9 metric tiles and an events log.
- Experiment runner, record/replay, and CSV/JSON export.
- Modals: QR pairing, printable / on-screen markers (click one to show it full-screen and point the phone at the laptop), calibration, waypoints, map save/load and datasets.

**Phone (`/mobile`)**
- Status bar: tracking mode (ARUCO_LOCK / VIO_ONLY / RELOCALIZED), latency, transmit FPS, IMU rate.
- Camera with an AR overlay of the server detections, plus live accelerometer and gyro readouts.
- The same live 3-D map.
- Buttons: Start/Stop, flip camera, Waypoint, Save map, Relocalise, IMU bias, Record, Reset.

---

## 7. What we implemented vs reused (handout §13)

| Component | Status |
|---|---|
| ArUco detection, `solvePnPGeneric(IPPE_SQUARE)`, LK tracking, `findEssentialMat`, `calibrateCamera` | **reused** (OpenCV primitives) |
| Nonlinear least-squares solver | **reused** (`scipy.optimize.least_squares`) |
| Essential-matrix decomposition and cheirality test, gyro-aided 2-point RANSAC | **implemented** |
| 15-state IMU propagation, ZUPT, tilt filter, height prior, VO–IMU fusion | **implemented** |
| Marker covariance model, IPPE ambiguity resolution, gravity-levelled anchoring | **implemented** |
| Multi-marker PnP with rotation prior, 4-DoF Kalman update, landmark refinement | **implemented** |
| Windowed pose-graph (factor) formulation, residuals, Jacobian sparsity, correction interpolation | **implemented** |
| Loop closure, relocalisation, map save/load | **implemented** |
| Clock sync, dataset record/replay, metrics, simulator, web UI, 3-D renderer | **implemented** |

---

## 8. Limitations and possible extensions

- On real phones, distance during marker-free segments comes from step counting × a fixed step length (set it in Calibration). Simulated runs use ideal IMU integration (`speed_source="imu"`).
- The camera–IMU lever arm and time offset are not estimated. Rolling shutter is ignored.
- PGO runs on the processing thread, which gives a hiccup of about 0.1–0.5 s at a loop closure.
- Landmarks are placed from their first sighting and refined only when two markers are visible; markers seen once, alone and far away keep their initial error (the main real-room weakness).
- Floor-spot and marker positions in the real room were surveyed without a tape measure (about ±0.3–0.5 m).
- The filter's position variance grows at 10 % of distance walked, while the real step-counting drift was about 25 % (up to 60 %) in the marker-loss runs, and turning in place adds none although the camera swings around the body. The filter is therefore over-confident between markers; the loop gate compensates with its own drift term, but a principled fix is a better motion-noise model.
- Loop-closure factors still use the full single-marker rotation, which is the weakly observed part of a single-marker pose.
- Markers are assumed upright (used for gravity levelling). Set `vertical_markers=False` in `GraphSLAM` otherwise.
- iOS Safari reports `accelerationIncludingGravity` with the opposite sign. The phone page detects iOS and inverts it; there is also a manual checkbox.
- **Done as extensions:** factor-graph (pose-graph) optimisation, automatic map saving and relocalisation, robustness to false detections, sparse vs dense marker configurations and marker-placement findings.
- **Possible next steps:** delayed landmark initialisation (only from views closer than ~2 m), a sliding-window factor graph with all landmarks free, a check that gyro turns match the camera rotation, online camera–IMU calibration, uncertainty ellipses.

## 9. Troubleshooting

| Symptom | Fix |
|---|---|
| Phone shows "offline" or never loads | Same Wi-Fi? Firewall allowed for Python? Use the exact `https://<ip>:8000/mobile` URL. Accept the certificate. |
| Camera or IMU permission error | The page must be HTTPS. On iOS tap Start (the motion permission needs a tap). |
| IMU shows 0 Hz | Some browsers block motion sensors in in-app browsers (e.g. a QR scanner app). Open the link in Chrome/Safari. |
| Markers detected but the pose is wrong | Marker size not set to the printed size, or intrinsics not calibrated. |
| Path drifts upwards or explodes | Run *IMU bias* calibration; on iOS check the accelerometer sign box. |
