// Laptop mission-control dashboard
'use strict';
const $ = id => document.getElementById(id);
const val = id => $(id).value;
const store = new SlamStore();
const map = new Map3D($('map'), store);
const errChart = new LineChart($('errchart'), [
  { name: 'ArUco-SLAM', color: '#2ee59d' }, { name: 'VIO baseline', color: '#ff5c6c', dash: [6, 4] }],
  { ymin: 0, empty: 'ground truth: simulator experiments or surveyed waypoints' });
const imuChart = new LineChart($('imuchart'), [
  { name: 'ax', color: '#ff5c6c' }, { name: 'ay', color: '#2ee59d' }, { name: 'az', color: '#4aa8ff' },
  { name: 'ωx·5', color: '#ffbf47' }, { name: 'ωy·5', color: '#b18cff' }, { name: 'ωz·5', color: '#3ee6ff' }], { window: 150 });
const imuRows = [];
let status = null;

const sock = new Socket('/ws/dashboard', msg => store.apply(msg), ok => { $('conn').textContent = ok ? 'online' : 'offline'; });
function cmd(c, args) { sock.send({ type: 'cmd', cmd: c, args: args || {} }); }

// --------------------------------------------------------------- map tools
document.querySelectorAll('.map-tools [data-v]').forEach(b => b.onclick = () => {
  document.querySelectorAll('.map-tools [data-v]').forEach(x => x.classList.toggle('on', x === b)); map.setMode(b.dataset.v);
});
const toggle = (id, key) => $(id).onclick = () => { map.show[key] = !map.show[key]; $(id).classList.toggle('on', map.show[key]); map.dirty = true; };
toggle('b-base', 'base'); toggle('b-gt', 'gt'); toggle('b-rays', 'rays');
$('b-follow').onclick = () => { map.follow = !map.follow; $('b-follow').classList.toggle('on', map.follow); };
$('b-fit').onclick = () => map.fit();
try { const f = localStorage.getItem('floorY'); if (f) { map.floorY = +f; $('floor').value = f; } } catch (e) {}
$('floor').onchange = () => { map.floorY = +val('floor'); map.dirty = true; try { localStorage.setItem('floorY', val('floor')); } catch (e) {} };

// --------------------------------------------------------------- store events
store.on((kind, msg) => {
  if (kind === 'snapshot') {
    if (msg.status) applyStatus(msg.status);
    map.fit(); renderEvents(); renderTiles(); errChart.setData(store.traj.errors);
  } else if (kind === 'state') {
    $('mode').textContent = store.mode; $('mode').className = 'badge ' + store.mode;
    $('src').textContent = store.source;
    const m = store.metrics;
    $('fps').textContent = fmt(m.fps, 1); $('proc').textContent = fmt(m.proc_ms, 0);
    $('lat').textContent = store.latency == null ? '–' : store.latency.toFixed(0);
    const sl = store.statusLite;
    if (sl) {
      $('imuhz').textContent = fmt(sl.imu_hz, 0); $('clk').textContent = sl.clock.rtt_ms == null ? '–' : sl.clock.rtt_ms.toFixed(0);
      $('rec').style.display = sl.recording ? '' : 'none';
    }
    const vo = store.vo, vio = store.vio;
    $('vo').textContent = vo ? `KLT ${vo.tracked} · E-inliers ${vo.inliers} · parallax ${vo.parallax}px · |v| ${vio.speed} m/s · σp ${vio.sigma_p} m` : '';
    $('trajinfo').textContent = `${store.traj.slam.length} poses · ${store.landmarks.length} markers · rev ${store.rev}`;
    $('prog').style.width = (store.progress ?? 0) + '%';
    if (store.imu) {
      const a = store.imu.acc, g = store.imu.gyro, t = performance.now() / 1000;
      imuRows.push([t, a[0], a[1], a[2], g[0] * 5, g[1] * 5, g[2] * 5]); if (imuRows.length > 300) imuRows.shift();
    }
    map.dirty = true; throttled();
  } else if (kind === 'video') {
    $('feed').src = 'data:image/jpeg;base64,' + msg.jpeg; $('feedph').style.display = 'none';
  } else if (kind === 'experiment_done') {
    toast(`Experiment ${msg.name} finished – ATE SLAM ${fmt(msg.metrics.ate_slam)} m vs VIO ${fmt(msg.metrics.ate_base)} m`, 5000);
    refreshStatus();
  } else if (kind === 'event') { toast(msg.msg); }
  else if (kind === 'error') { toast('⚠ ' + msg.msg, 6000); console.error(msg.msg); }
  else if (kind === 'cmd_result') { if (!msg.ok) toast('⚠ ' + msg.error, 5000); else if (msg.dataset) toast(`Dataset saved: ${msg.dataset.name} (${msg.dataset.frames} frames)`); }
});

let lastSlow = 0;
function throttled() {
  const now = performance.now(); if (now - lastSlow < 250) return; lastSlow = now;
  renderTiles(); renderEvents(); errChart.setData(store.traj.errors); imuChart.setData(imuRows);
}

// --------------------------------------------------------------- metric tiles
function renderTiles() {
  const m = store.metrics || {};
  $('gtsrc').textContent = m.gt_source ? 'ground truth: ' + m.gt_source : 'no ground truth';
  const T = [
    ['ATE RMSE SLAM', m.ate_slam, 'm', 'g'], ['ATE RMSE VIO-only', m.ate_base, 'm', 'r'],
    ['error now SLAM', m.err_slam_now, 'm', 'g'], ['error now VIO', m.err_base_now, 'm', 'r'],
    ['endpoint drift SLAM', m.end_drift_slam, 'm', 'g'], ['endpoint drift VIO', m.end_drift_base, 'm', 'r'],
    ['drift / metre SLAM', m.drift_pct_slam, '%', 'g', 1], ['drift / metre VIO', m.drift_pct_base, '%', 'r', 1],
    ['heading err SLAM', m.rot_err_slam, '°', 'g', 1], ['heading err VIO', m.rot_err_base, '°', 'r', 1],
    ['loop closures', m.loop_closures, '', '', 0], ['loop residual', m.loop_residual_last, 'm'],
    ['residual after PGO', m.loop_residual_after, 'm'], ['reloc time', m.reloc_time_ms, 'ms', '', 0],
    ['reloc error', m.reloc_error_m, 'm'], ['marker detect rate', m.detection_rate, '%', '', 1],
    ['marker pos err', m.marker_pos_err, 'm'], ['marker rot err', m.marker_rot_err, '°', '', 1],
    ['VIO-only frames', m.vio_only_fraction, '%', '', 1], ['path length', m.path_length_gt ?? m.path_length_est, 'm', '', 2],
    ['landmarks', m.landmarks, '', '', 0], ['FPS', m.fps, '', '', 1],
    ['rejected loops', m.rejected_loops, '', '', 0], ['rejected marker frames', m.rejected_marker_frames, '', '', 0],
  ];
  $('tiles').innerHTML = T.map(([k, v, u, c, d]) => `<div class="tile ${c || ''}"><div class="k">${k}</div><div class="v">${fmt(v, d ?? 3)} <small>${u}</small></div></div>`).join('');
}
function renderEvents() {
  $('events').innerHTML = store.events.slice().reverse().map(e => `<div><span class="t">${e.t}</span>${e.msg}</div>`).join('');
}

// --------------------------------------------------------------- status, experiments, results
function applyStatus(s) {
  status = s;
  $('qrurl').textContent = s.url;
  $('phone').textContent = s.mobile_connected ? 'connected' : 'not connected';
  $('exps').innerHTML = Object.entries(s.experiments).map(([k, d], i) =>
    `<button onclick="runExp('${k}')"><b>${i + 1}. ${k.replace('_', ' ')}</b><small>${d}</small></button>`).join('');
  renderResults(s.results || {});
  if (s.waypoints && s.waypoints.length) $('wps').value = JSON.stringify(s.waypoints);
  $('b-rec').textContent = s.recording.active ? '■ Stop recording' : '● Start recording';
}
async function refreshStatus() { applyStatus(await api('/api/status')); }
function runExp(name) { api(`/api/experiments/${name}/run?speed=${val('speed')}`, {}); }
function renderResults(r) {
  const keys = Object.keys(r); if (!keys.length) { $('results').innerHTML = '<p class="hint">Results of finished runs appear here (also in Report CSV).</p>'; return; }
  const cols = [['ate_slam', 'ATE SLAM'], ['ate_base', 'ATE VIO'], ['end_drift_slam', 'end SLAM'], ['end_drift_base', 'end VIO'],
    ['drift_pct_slam', 'drift% S'], ['drift_pct_base', 'drift% V'], ['loop_residual_mean', 'LC res'], ['reloc_time_ms', 'reloc ms'], ['detection_rate', 'det %']];
  $('results').innerHTML = `<table class="res"><tr><th>run</th>${cols.map(c => `<th>${c[1]}</th>`).join('')}</tr>` +
    keys.map(k => `<tr><td>${k}</td>${cols.map(c => `<td>${fmt(r[k][c[0]], c[0].includes('pct') || c[0].includes('rate') ? 1 : c[0].includes('ms') ? 0 : 3)}</td>`).join('')}</tr>`).join('') + '</table>';
}
async function toggleRec() {
  const s = await api('/api/status');
  cmd(s.recording.active ? 'record_stop' : 'record_start');
  setTimeout(refreshStatus, 400);
}
setInterval(refreshStatus, 4000);

// --------------------------------------------------------------- markers modal
$('mgrid').innerHTML = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9].map(i =>
  `<figure onclick="fullMarker(${i})"><img src="/api/markers/${i}.png?px=240" alt="ID ${i}"><figcaption>ID ${i}</figcaption></figure>`).join('');
function fullMarker(i) {
  $('fullimg').src = `/api/markers/${i}.png?px=900`;
  $('fulltxt').textContent = `ID ${i} — measure the black square on screen and enter it as marker size. Click to close.`;
  $('fullmarker').classList.add('open');
}

// --------------------------------------------------------------- calibration modal
function openModal(id) { $(id).classList.add('open'); }
function closeModal(id) { $(id).classList.remove('open'); }
document.querySelectorAll('.modal').forEach(m => m.addEventListener('click', e => { if (e.target === m) m.classList.remove('open'); }));

async function refreshCalib() {
  const c = await api('/api/calibration'); const k = c.camera;
  $('c-ms').value = k.marker_size; $('c-step').value = k.step_length ?? 0.65; $('c-src').textContent = k.source;
  $('c-rms').textContent = k.rms ? `RMS ${k.rms.toFixed(3)} px` : '';
  const K = k.K_at.K;
  $('c-w').value = k.ref_w ?? k.K_at.w; $('c-h').value = k.ref_h ?? k.K_at.h;
  $('c-fx').value = k.fx ?? K[0][0]; $('c-fy').value = k.fy ?? K[1][1]; $('c-cx').value = k.cx ?? K[0][2]; $('c-cy').value = k.cy ?? K[1][2];
  $('c-ratio').value = k.default_focal_ratio;
  $('c-k').textContent = `K at ${k.K_at.w}×${k.K_at.h}: ${JSON.stringify(K)}   camera: ${k.camera}`;
  $('imu-st').textContent = c.imu.calibrated ? `b_g = ${JSON.stringify(c.imu.gyro_bias)} rad/s, b_a = ${JSON.stringify(c.imu.accel_bias)} m/s²` : 'not calibrated';
  $('cb-st').textContent = `${c.checker.views} views captured` + (c.checker.active ? ' (capturing…)' : '');
  const maps = await api('/api/maps');
  $('maps').innerHTML = maps.map(m => `<div class="row"><code>${m.name}.json</code> ${m.markers} markers
    <button onclick="cmd('reloc',{name:'${m.name}'});closeModal('m-calib')">Relocalise on this map</button></div>`).join('') || '<p class="hint">no saved maps</p>';
  const ds = await api('/api/datasets');
  $('dsets').innerHTML = ds.map(d => `<div class="row"><code>${d.name}</code> ${d.frames} frames <span class="hint">${d.device}</span>
    <button onclick="api('/api/datasets/${d.name}/replay?speed=${val('speed')}',{});closeModal('m-calib')">▶ Replay</button></div>`).join('') || '<p class="hint">no datasets yet – use “Start recording” while the phone streams</p>';
}
async function saveCalib(useDefault) {
  const b = { marker_size: +val('c-ms'), step_length: +val('c-step') };
  if (useDefault) { b.use_default = true; b.focal_ratio = +val('c-ratio'); }
  else Object.assign(b, { w: +val('c-w'), h: +val('c-h'), fx: +val('c-fx'), fy: +val('c-fy'), cx: +val('c-cx'), cy: +val('c-cy') });
  await api('/api/calibration', b); toast('Calibration saved'); refreshCalib();
}
async function cbStart() { await api('/api/calibration/checkerboard/start', { cols: +val('cb-c'), rows: +val('cb-r'), square: +val('cb-s') }); toast('Capturing chessboard views from the stream…'); refreshCalib(); }
async function cbCompute() { const r = await api('/api/calibration/checkerboard/compute', {}); toast(r.ok ? `Calibrated: RMS ${r.rms_px.toFixed(3)} px from ${r.views} views` : '⚠ ' + r.error, 5000); refreshCalib(); }
async function imuCalib() { $('imu-st').textContent = 'hold the phone still…'; await api('/api/imu/calibrate', {}); refreshCalib(); }
async function saveWps() {
  try { const pts = JSON.parse(val('wps') || '[]'); await api('/api/waypoints', { points: pts }); toast(`${pts.length} waypoints saved`); }
  catch (e) { toast('⚠ waypoints must be JSON like [[x,y,z],...]'); }
}
refreshStatus();
