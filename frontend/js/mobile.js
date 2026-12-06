// Phone: camera + IMU acquisition, clock sync, live overlay and live 3-D map.
'use strict';
const $ = id => document.getElementById(id);
const store = new SlamStore();
const map = new Map3D($('map'), store, { dist: 6, pitch: 1.0 });
map.follow = true;
const video = $('video'), ov = $('ov');
const isIOS = /iPad|iPhone|iPod/.test(navigator.userAgent) || (navigator.platform === 'MacIntel' && navigator.maxTouchPoints > 1);
$('inv').checked = isIOS;

let streaming = false, stream = null, facing = 'environment', imuBatch = [], lastImu = null;
let txCount = 0, imuCount = 0, wakeLock = null;
const FPS = 15, MAXDIM = 640;
const grab = document.createElement('canvas');

const sock = new Socket('/ws/mobile', msg => onMsg(msg), ok => {
  $('conn').textContent = ok ? 'online' : 'offline';
  if (ok) sock.send({ type: 'hello', ua: navigator.userAgent, w: screen.width, h: screen.height, new_session: false });
});
const cmd = (c, args) => sock.send({ type: 'cmd', cmd: c, args: args || {} });

function onMsg(msg) {
  if (msg.type === 'pong') { sock.send({ type: 'sync', t0: msg.t0, ts: msg.ts, t3: performance.now() }); return; }
  if (msg.type === 'cmd_result') { if (!msg.ok) toast('⚠ ' + msg.error, 4000); else if (msg.dataset) toast(`saved ${msg.dataset.name}`); return; }
  if (msg.type === 'error') { toast('⚠ ' + msg.msg, 5000); return; }
  store.apply(msg);
}

store.on(kind => {
  if (kind !== 'state' && kind !== 'snapshot') return;
  $('mode').textContent = store.mode; $('mode').className = 'badge ' + store.mode;
  $('lat').textContent = store.latency == null ? '–' : store.latency.toFixed(0);
  const m = store.metrics || {};
  $('mm').innerHTML = `markers ${store.landmarks.length} · loops ${m.loop_closures ?? 0}<br>` +
    `path ${fmt(m.path_length_est, 2)} m · det ${fmt(m.detection_rate, 0)}%<br>` +
    (m.ate_slam != null ? `err SLAM ${fmt(m.err_slam_now, 2)} / VIO ${fmt(m.err_base_now, 2)} m<br>` : '') +
    (m.reloc_time_ms != null ? `reloc ${fmt(m.reloc_time_ms, 0)} ms<br>` : '') +
    `<span style="color:#ff5c6c">- - VIO</span> <span style="color:#2ee59d">— SLAM</span>`;
  drawOverlay(); map.dirty = true;
});

// ------------------------------------------------------------ AR overlay of server detections
function drawOverlay() {
  const w = ov.clientWidth, h = ov.clientHeight, dpr = devicePixelRatio || 1;
  if (ov.width !== Math.round(w * dpr)) { ov.width = Math.round(w * dpr); ov.height = Math.round(h * dpr); }
  const g = ov.getContext('2d'); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, w, h);
  if (!streaming) return;
  const [iw, ih] = store.imageSize; const s = Math.min(w / iw, h / ih), ox = (w - iw * s) / 2, oy = (h - ih * s) / 2;
  for (const d of store.detections) {
    const role = store.roles[String(d.id)] || '';
    g.strokeStyle = role === 'loop' ? '#ffbf47' : (role === 'rejected' ? '#ff4d4d' : '#2ee59d'); g.lineWidth = 3; g.beginPath();
    d.corners.forEach(([x, y], i) => i ? g.lineTo(ox + x * s, oy + y * s) : g.moveTo(ox + x * s, oy + y * s));
    g.closePath(); g.stroke();
    const [x0, y0] = d.corners[0];
    g.font = 'bold 14px system-ui'; g.fillStyle = '#000'; g.fillRect(ox + x0 * s, oy + y0 * s - 20, 150, 18);
    g.fillStyle = '#2ee59d'; g.fillText(`ID ${d.id} ${d.dist.toFixed(2)}m ${d.theta.toFixed(0)}° ${role}`, ox + x0 * s + 3, oy + y0 * s - 6);
  }
}

// ------------------------------------------------------------ sensors
function onMotion(e) {
  const a = e.accelerationIncludingGravity, r = e.rotationRate;
  if (!a || a.x == null) return;
  const sgn = $('inv').checked ? -1 : 1, D = Math.PI / 180;
  const t = e.timeStamp > 0 ? e.timeStamp : performance.now();   // same clock as performance.now()
  // Device frame: x right, y up (screen top), z out of screen.  The W3C spec says
  // rotationRate beta=x, gamma=y, alpha=z, but Chromium (Android) reports alpha=x,
  // beta=y, gamma=z (verified on a recorded dataset).  The server re-checks the order
  // against gravity (GyroAxisResolver) and corrects it if this guess is wrong.
  const al = (r?.alpha || 0) * D, be = (r?.beta || 0) * D, ga = (r?.gamma || 0) * D;
  const gyro = isIOS ? [be, ga, al] : [al, be, ga];
  const s = [t, sgn * a.x, sgn * a.y, sgn * a.z, ...gyro];
  imuBatch.push(s); lastImu = s; imuCount++;
}

async function start() {
  try {
    if (typeof DeviceMotionEvent !== 'undefined' && DeviceMotionEvent.requestPermission) {
      const p = await DeviceMotionEvent.requestPermission(); if (p !== 'granted') throw new Error('motion permission denied');
    }
    if (!window.isSecureContext) throw new Error('page must be opened over https:// for camera and IMU');
    await openCamera();
    window.addEventListener('devicemotion', onMotion);
    try { wakeLock = await navigator.wakeLock?.request('screen'); } catch (e) {}
    sock.send({ type: 'hello', ua: navigator.userAgent, w: grab.width, h: grab.height, new_session: true });
    streaming = true; $('b-start').textContent = '■ Stop'; $('b-start').className = 'danger wide';
    captureLoop();
  } catch (e) { toast('⚠ ' + e.message, 6000); console.error(e); }
}
function stop() {
  streaming = false; window.removeEventListener('devicemotion', onMotion);
  if (stream) stream.getTracks().forEach(t => t.stop()); stream = null;
  try { wakeLock?.release(); } catch (e) {}
  $('b-start').textContent = '▶ Start'; $('b-start').className = 'good wide'; drawOverlay();
}
async function openCamera() {
  if (stream) stream.getTracks().forEach(t => t.stop());
  stream = await navigator.mediaDevices.getUserMedia({ audio: false,
    video: { facingMode: { ideal: facing }, width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 30 } } });
  video.srcObject = stream; await video.play();
  video.style.transform = facing === 'user' ? 'scaleX(-1)' : '';
  cmd('camera', { facing });
}

let lastSent = 0;
function captureLoop() {
  if (!streaming) return;
  const now = performance.now();
  if (now - lastSent >= 1000 / FPS && video.videoWidth && sock.buffered < 300000) {
    lastSent = now;
    const vw = video.videoWidth, vh = video.videoHeight, s = Math.min(1, MAXDIM / Math.max(vw, vh));
    grab.width = Math.round(vw * s); grab.height = Math.round(vh * s);
    grab.getContext('2d').drawImage(video, 0, 0, grab.width, grab.height);
    const jpeg = grab.toDataURL('image/jpeg', +$('q').value).split(',')[1];
    flushImu();
    sock.send({ type: 'frame', t: now, w: grab.width, h: grab.height, jpeg });
    txCount++;
  }
  if (video.requestVideoFrameCallback) video.requestVideoFrameCallback(captureLoop); else requestAnimationFrame(captureLoop);
}
function flushImu() { if (imuBatch.length) { sock.send({ type: 'imu', s: imuBatch }); imuBatch = []; } }
setInterval(flushImu, 40);
setInterval(() => sock.send({ type: 'ping', t0: performance.now() }), 2000);
setInterval(() => {
  $('txfps').textContent = txCount; $('imuhz').textContent = imuCount; txCount = 0; imuCount = 0;
  if (lastImu && streaming) {
    const v = lastImu, vio = store.vio;
    $('hud').innerHTML = `acc  ${v.slice(1, 4).map(x => x.toFixed(2).padStart(6)).join(' ')} m/s²<br>` +
      `gyro ${v.slice(4, 7).map(x => x.toFixed(2).padStart(6)).join(' ')} rad/s<br>` +
      (vio ? `|v| ${vio.speed} m/s ${vio.stationary ? '(still)' : ''} · steps ${vio.steps ?? 0} · σp ${vio.sigma_p} m<br>` +
             `gyro axes: ${vio.gyro_axes ? 'verified' : 'checking (tilt the phone once)'}<br>` : '') +
      (store.vo ? `KLT ${store.vo.tracked} · inl ${store.vo.inliers}` : '');
  }
}, 1000);

// ------------------------------------------------------------ buttons
$('b-start').onclick = () => (streaming ? stop() : start());
$('b-flip').onclick = async () => { facing = facing === 'environment' ? 'user' : 'environment'; if (streaming) await openCamera(); };
$('b-wp').onclick = () => { cmd('waypoint'); toast('waypoint logged'); navigator.vibrate?.(60); };
$('b-save').onclick = () => { cmd('save_map', { name: 'room_map' }); toast('map saved as room_map.json'); };
$('b-reloc').onclick = () => { cmd('reloc', { name: 'room_map' }); toast('relocalisation mode: point at any saved marker'); };
$('b-reset').onclick = () => cmd('reset');
$('b-imu').onclick = () => { cmd('imu_calib', { duration: 3 }); toast('hold the phone still for 3 s…', 3200); };
let rec = false;
$('b-rec').onclick = () => { rec = !rec; cmd(rec ? 'record_start' : 'record_stop'); $('b-rec').textContent = rec ? '■ Rec' : '● Rec'; $('b-rec').classList.toggle('danger', rec); };
$('b-follow').onclick = () => { map.follow = !map.follow; $('b-follow').classList.toggle('on', map.follow); };
$('b-view').onclick = () => { const top = map.mode !== 'top'; map.setMode(top ? 'top' : '3d'); $('b-view').textContent = top ? '3D' : 'Top'; };
window.addEventListener('resize', drawOverlay);
