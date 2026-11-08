// Self-contained 3-D room / trajectory viewer (Canvas 2D + perspective projection).
// World frame = anchor marker frame: x right, y UP, z into the room.
'use strict';

class Map3D {
  constructor(canvas, store, opts = {}) {
    this.c = canvas; this.ctx = canvas.getContext('2d'); this.store = store;
    this.yaw = opts.yaw ?? 0.6; this.pitch = opts.pitch ?? 0.75; this.dist = opts.dist ?? 7.5;
    this.target = [0, -0.6, 2.2]; this.fov = 55 * Math.PI / 180;
    this.mode = '3d'; this.follow = false; this.floorY = opts.floorY ?? -1.3;
    this.show = { base: true, gt: true, rays: true, gtMarkers: true };
    this.dirty = true; this._pointers = new Map();
    this._bind(); this._loop();
    new ResizeObserver(() => { this.dirty = true; }).observe(canvas);
  }

  setMode(m) {
    this.mode = m;
    if (m === 'top') { this.pitch = 1.5; this.yaw = 0; } else if (this.pitch > 1.4) this.pitch = 0.75;
    this.dirty = true;
  }

  fit() {
    const pts = [...this.store.traj.slam, ...this.store.landmarks.map(l => l.p)];
    if (!pts.length) { this.target = [0, -0.6, 2.2]; this.dist = 7.5; this.dirty = true; return; }
    const mn = [1e9, 1e9, 1e9], mx = [-1e9, -1e9, -1e9];
    for (const p of pts) for (let i = 0; i < 3; i++) { mn[i] = Math.min(mn[i], p[i]); mx[i] = Math.max(mx[i], p[i]); }
    this.target = mn.map((v, i) => (v + mx[i]) / 2);
    this.dist = Math.max(3, 1.6 * Math.hypot(mx[0] - mn[0], mx[2] - mn[2], mx[1] - mn[1]));
    this.dirty = true;
  }

  // ---------------------------------------------------------------- camera
  _basis() {
    const cp = Math.cos(this.pitch), sp = Math.sin(this.pitch);
    const eye = [this.target[0] + this.dist * cp * Math.sin(this.yaw), this.target[1] + this.dist * sp,
                 this.target[2] + this.dist * cp * Math.cos(this.yaw)];
    const f = norm(sub(this.target, eye));
    let r = cross(f, [0, 1, 0]);
    if (len(r) < 1e-6) r = [Math.cos(this.yaw), 0, -Math.sin(this.yaw)];
    r = norm(r);
    const u = cross(r, f);
    return { eye, f, r, u };
  }
  _view(p) { const d = sub(p, this.B.eye); return [dot(d, this.B.r), dot(d, this.B.u), dot(d, this.B.f)]; }
  _proj(v) { return [this.cx + this.F * v[0] / v[2], this.cy - this.F * v[1] / v[2]]; }
  P(p) { const v = this._view(p); return v[2] > 0.05 ? this._proj(v) : null; }

  seg(a, b) {  // near-plane clipped segment
    let va = this._view(a), vb = this._view(b); const n = 0.05;
    if (va[2] < n && vb[2] < n) return false;
    if (va[2] < n) va = lerp(va, vb, (n - va[2]) / (vb[2] - va[2]));
    else if (vb[2] < n) vb = lerp(vb, va, (n - vb[2]) / (va[2] - vb[2]));
    const A = this._proj(va), B = this._proj(vb);
    this.ctx.moveTo(A[0], A[1]); this.ctx.lineTo(B[0], B[1]);
    return true;
  }
  poly(pts, color, width = 2, dash = null) {
    if (pts.length < 2) return;
    const g = this.ctx; g.beginPath(); g.strokeStyle = color; g.lineWidth = width; g.setLineDash(dash || []);
    for (let i = 1; i < pts.length; i++) this.seg(pts[i - 1], pts[i]);
    g.stroke(); g.setLineDash([]);
  }

  // ---------------------------------------------------------------- input
  _bind() {
    const c = this.c;
    c.addEventListener('contextmenu', e => e.preventDefault());
    c.addEventListener('pointerdown', e => { c.setPointerCapture(e.pointerId); this._pointers.set(e.pointerId, [e.clientX, e.clientY, e.button, e.shiftKey]); });
    c.addEventListener('pointerup', e => { this._pointers.delete(e.pointerId); this._pinch = null; });
    c.addEventListener('pointercancel', e => { this._pointers.delete(e.pointerId); this._pinch = null; });
    c.addEventListener('pointermove', e => {
      const prev = this._pointers.get(e.pointerId); if (!prev) return;
      const dx = e.clientX - prev[0], dy = e.clientY - prev[1];
      this._pointers.set(e.pointerId, [e.clientX, e.clientY, prev[2], prev[3]]);
      if (this._pointers.size === 2) {
        const [a, b] = [...this._pointers.values()];
        const d = Math.hypot(a[0] - b[0], a[1] - b[1]);
        if (this._pinch) this.dist = clamp(this.dist * this._pinch / d, 0.5, 60);
        this._pinch = d; this.dirty = true; return;
      }
      if (prev[2] === 2 || prev[3] || this.mode === 'top') this._pan(dx, dy);
      else { this.yaw -= dx * 0.008; this.pitch = clamp(this.pitch + dy * 0.008, -0.2, 1.55); }
      this.dirty = true;
    });
    c.addEventListener('wheel', e => { e.preventDefault(); this.dist = clamp(this.dist * Math.exp(e.deltaY * 0.0012), 0.5, 60); this.dirty = true; }, { passive: false });
  }
  _pan(dx, dy) {
    const B = this._basis(), s = this.dist / this.F;
    const fwd = norm([B.f[0], 0, B.f[2]]); const right = norm([B.r[0], 0, B.r[2]]);
    const up = this.mode === 'top' ? fwd : B.u;
    for (let i = 0; i < 3; i++) this.target[i] += -dx * s * right[i] + dy * s * up[i];
    this.follow = false;
  }

  _loop() {
    const tick = () => { if (this.dirty || this.follow) { this.dirty = false; this.draw(); } requestAnimationFrame(tick); };
    requestAnimationFrame(tick);
  }

  // ---------------------------------------------------------------- draw
  draw() {
    const c = this.c, dpr = window.devicePixelRatio || 1;
    const w = c.clientWidth, h = c.clientHeight; if (!w || !h) return;
    if (c.width !== Math.round(w * dpr) || c.height !== Math.round(h * dpr)) { c.width = Math.round(w * dpr); c.height = Math.round(h * dpr); }
    const g = this.ctx; g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.fillStyle = '#0a0f1e'; g.fillRect(0, 0, w, h);
    const S = this.store;
    if (this.follow && S.pose) { const p = S.pose.p; this.target = [p[0], p[1] - 0.3, p[2]]; }
    this.cx = w / 2; this.cy = h / 2; this.F = (h / 2) / Math.tan(this.fov / 2); this.B = this._basis();
    const floor = S.room ? S.room.floor : this.floorY;

    // floor grid around the content
    let x0 = -3, x1 = 3, z0 = -1, z1 = 6;
    if (S.room) { x0 = S.room.x0; x1 = S.room.x1; z0 = S.room.z0; z1 = S.room.z1; }
    else {
      const pts = [...S.traj.slam, ...S.landmarks.map(l => l.p)];
      for (const p of pts) { x0 = Math.min(x0, p[0] - 1); x1 = Math.max(x1, p[0] + 1); z0 = Math.min(z0, p[2] - 1); z1 = Math.max(z1, p[2] + 1); }
      x0 = Math.floor(x0); x1 = Math.ceil(x1); z0 = Math.floor(z0); z1 = Math.ceil(z1);
    }
    g.beginPath(); g.strokeStyle = '#1c2742'; g.lineWidth = 1;
    for (let x = Math.ceil(x0 * 2) / 2; x <= x1 + 1e-6; x += 0.5) this.seg([x, floor, z0], [x, floor, z1]);
    for (let z = Math.ceil(z0 * 2) / 2; z <= z1 + 1e-6; z += 0.5) this.seg([x0, floor, z], [x1, floor, z]);
    g.stroke();
    // world axes at the anchor
    this.poly([[0, 0, 0], [0.5, 0, 0]], '#ff5c6c', 2); this.poly([[0, 0, 0], [0, 0.5, 0]], '#2ee59d', 2); this.poly([[0, 0, 0], [0, 0, 0.5]], '#4aa8ff', 2);
    // room box (simulator)
    if (S.room) {
      const r = S.room, cs = [[r.x0, r.z0], [r.x1, r.z0], [r.x1, r.z1], [r.x0, r.z1], [r.x0, r.z0]];
      this.poly(cs.map(([x, z]) => [x, r.floor, z]), '#3a4a72', 1.5);
      this.poly(cs.map(([x, z]) => [x, r.ceil, z]), '#26324f', 1);
      g.beginPath(); g.strokeStyle = '#26324f'; for (const [x, z] of cs.slice(0, 4)) this.seg([x, r.floor, z], [x, r.ceil, z]); g.stroke();
    }

    // ground-truth markers (simulator) as dashed outlines
    if (this.show.gtMarkers) for (const m of S.gtLandmarks) this._plaque(m, 0.2, null, '#5b6788', true);
    // estimated markers
    const seen = new Set(S.detections.map(d => d.id));
    for (const m of S.landmarks) {
      const col = m.source === 'anchor' ? '#ffbf47' : m.source === 'map' ? '#4aa8ff' : '#2ee59d';
      this._plaque(m, 0.2, col, seen.has(m.id) ? '#ffffff' : col, false);
    }
    // trajectories
    const T = S.traj;
    if (this.show.gt && T.gt.length) this.poly(T.gt, 'rgba(200,210,230,.55)', 1.5, [2, 4]);
    if (this.show.base) this.poly(T.base, '#ff5c6c', 2, [7, 5]);
    this._slamPath(T);
    for (const p of T.loops) this._ring(p, '#ffbf47', 7);
    for (const wp of T.waypoints) {
      this._dot(wp[0], '#b18cff', 4);
      if (wp[2]) { this._dot(wp[2], '#b18cff', 3, true); this.poly([wp[0], wp[2]], 'rgba(177,140,255,.6)', 1, [3, 3]); }
    }
    // cameras
    if (S.basePose && this.show.base) this._dot(S.basePose.p, '#ff5c6c', 4);
    if (S.gtPose && this.show.gt) this._frustum(S.gtPose, 'rgba(200,210,230,.5)', 0.25);
    if (S.pose && S.pose.R) {
      this._frustum(S.pose, '#2ee59d', 0.35);
      if (this.show.rays) for (const d of S.detections) {
        const lm = S.landmarks.find(l => l.id === d.id);
        if (lm) this.poly([S.pose.p, lm.p], 'rgba(62,230,255,.7)', 1, [4, 3]);
      }
    }
    // HUD
    g.fillStyle = '#8d98b3'; g.font = '11px ui-monospace, Consolas, monospace';
    const p = S.pose ? S.pose.p : null;
    g.fillText(`${this.mode.toUpperCase()}  grid 0.5 m` + (p ? `   cam [${p.map(v => v.toFixed(2)).join(', ')}] m` : ''), 10, 16);
  }

  _slamPath(T) {
    // colour each segment by tracking mode: green = ArUco lock, amber = VIO only
    const g = this.ctx, P = T.slam;
    for (const [code, col] of [['A', '#2ee59d'], ['R', '#4aa8ff'], ['V', '#ffbf47'], ['I', '#55607a']]) {
      g.beginPath(); g.strokeStyle = col; g.lineWidth = 3; let any = false;
      for (let i = 1; i < P.length; i++) if ((T.modes[i] || 'A') === code) any = this.seg(P[i - 1], P[i]) || any;
      if (any) g.stroke();
    }
  }
  _plaque(m, s, fill, stroke, dashed) {
    const R = m.R, h = s / 2, p = m.p;
    const ax = (a, b) => [p[0] + R[0][0] * a + R[0][1] * b, p[1] + R[1][0] * a + R[1][1] * b, p[2] + R[2][0] * a + R[2][1] * b];
    const cs = [ax(-h, h), ax(h, h), ax(h, -h), ax(-h, -h)].map(q => this.P(q));
    if (cs.some(q => !q)) return;
    const g = this.ctx; g.beginPath(); cs.forEach((q, i) => i ? g.lineTo(q[0], q[1]) : g.moveTo(q[0], q[1])); g.closePath();
    if (fill) { g.fillStyle = fill + '55'; g.fill(); }
    g.setLineDash(dashed ? [3, 3] : []); g.strokeStyle = stroke; g.lineWidth = dashed ? 1 : 2; g.stroke(); g.setLineDash([]);
    if (!dashed) {
      const n = [p[0] + R[0][2] * 0.25, p[1] + R[1][2] * 0.25, p[2] + R[2][2] * 0.25];
      this.poly([p, n], stroke, 1);
      const c = this.P(p);
      if (c) { g.fillStyle = '#fff'; g.font = 'bold 12px system-ui'; g.fillText(`ID ${m.id}`, c[0] + 8, c[1] - 8); }
    }
  }
  _frustum(pose, col, d) {
    const R = pose.R, p = pose.p, w = d * 0.6, hh = d * 0.45;
    const C = (x, y, z) => [p[0] + R[0][0] * x + R[0][1] * y + R[0][2] * z, p[1] + R[1][0] * x + R[1][1] * y + R[1][2] * z, p[2] + R[2][0] * x + R[2][1] * y + R[2][2] * z];
    const c = [C(-w, -hh, d), C(w, -hh, d), C(w, hh, d), C(-w, hh, d)];
    const g = this.ctx; g.beginPath(); g.strokeStyle = col; g.lineWidth = 1.5;
    for (let i = 0; i < 4; i++) { this.seg(p, c[i]); this.seg(c[i], c[(i + 1) % 4]); }
    this.seg(C(-w * 0.4, -hh, d), C(0, -hh * 1.6, d)); this.seg(C(0, -hh * 1.6, d), C(w * 0.4, -hh, d)); // 'up' tick
    g.stroke(); this._dot(p, col, 4);
  }
  _dot(p, col, r, hollow) {
    const q = this.P(p); if (!q) return; const g = this.ctx;
    g.beginPath(); g.arc(q[0], q[1], r, 0, 7);
    if (hollow) { g.strokeStyle = col; g.lineWidth = 1.5; g.stroke(); } else { g.fillStyle = col; g.fill(); }
  }
  _ring(p, col, r) { this._dot(p, col, r, true); }
}

function sub(a, b) { return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]; }
function dot(a, b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
function cross(a, b) { return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]; }
function len(a) { return Math.hypot(a[0], a[1], a[2]); }
function norm(a) { const l = len(a) || 1; return [a[0] / l, a[1] / l, a[2] / l]; }
function lerp(a, b, t) { return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]; }
function clamp(v, a, b) { return Math.max(a, Math.min(b, v)); }

// Minimal scrolling line chart
class LineChart {
  constructor(canvas, series, opts = {}) {
    this.c = canvas; this.series = series; this.opts = opts; this.data = [];
  }
  setData(rows) { this.data = rows; this.draw(); }
  draw() {
    const c = this.c, dpr = window.devicePixelRatio || 1, w = c.clientWidth, h = c.clientHeight;
    if (!w || !h) return;
    if (c.width !== Math.round(w * dpr)) { c.width = Math.round(w * dpr); c.height = Math.round(h * dpr); }
    const g = c.getContext('2d'); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, w, h);
    const rows = this.data.slice(-(this.opts.window || 100000));
    const L = 40, R = 8, Tp = 8, Bm = 18, W = w - L - R, H = h - Tp - Bm;
    g.strokeStyle = '#26324f'; g.strokeRect(L, Tp, W, H);
    g.fillStyle = '#8d98b3'; g.font = '10px system-ui';
    if (!rows.length) { g.fillText(this.opts.empty || 'no data yet', L + 8, Tp + 16); return; }
    const xs = rows.map(r => r[0]); const xmin = xs[0], xmax = Math.max(xs[xs.length - 1], xmin + 1e-6);
    let ymin = this.opts.ymin ?? Infinity, ymax = -Infinity;
    for (const r of rows) for (let i = 1; i <= this.series.length; i++) if (r[i] != null) { ymin = Math.min(ymin, r[i]); ymax = Math.max(ymax, r[i]); }
    if (!(ymax > ymin)) ymax = ymin + 1;
    const X = x => L + (x - xmin) / (xmax - xmin) * W, Y = y => Tp + H - (y - ymin) / (ymax - ymin) * H;
    for (let k = 0; k <= 4; k++) {
      const y = ymin + (ymax - ymin) * k / 4; g.fillText(y.toFixed(Math.abs(ymax) < 2 ? 2 : 1), 2, Y(y) + 3);
      g.strokeStyle = '#18223d'; g.beginPath(); g.moveTo(L, Y(y)); g.lineTo(L + W, Y(y)); g.stroke();
    }
    g.fillText(`${xmin.toFixed(1)} s`, L, h - 4); g.fillText(`${xmax.toFixed(1)} s`, L + W - 34, h - 4);
    this.series.forEach((s, i) => {
      g.beginPath(); g.strokeStyle = s.color; g.lineWidth = 1.6; g.setLineDash(s.dash || []); let st = false;
      for (const r of rows) { const v = r[i + 1]; if (v == null) continue; st ? g.lineTo(X(r[0]), Y(v)) : g.moveTo(X(r[0]), Y(v)); st = true; }
      g.stroke(); g.setLineDash([]);
      g.fillStyle = s.color; g.fillText(s.name, L + 8 + i * 92, Tp + 12);
    });
  }
}
