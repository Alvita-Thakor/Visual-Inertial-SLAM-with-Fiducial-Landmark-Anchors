// Shared client-side state (laptop dashboard + phone) and websocket helper.
'use strict';

class SlamStore {
  constructor() { this.reset(); this.listeners = []; }

  reset() {
    this.traj = { slam: [], base: [], gt: [], modes: [], waypoints: [], loops: [], errors: [] };
    this.landmarks = []; this.gtLandmarks = []; this.room = null;
    this.pose = null; this.basePose = null; this.gtPose = null;
    this.detections = []; this.roles = {}; this.imageSize = [640, 480];
    this.metrics = {}; this.events = []; this.mode = 'INIT'; this.source = 'idle';
    this.status = null; this.statusLite = null; this.imu = null; this.vio = null; this.vo = null;
    this.rev = -1; this.progress = null; this.latency = null; this.checker = null;
  }

  on(fn) { this.listeners.push(fn); }
  emit(kind, msg) { for (const fn of this.listeners) fn(kind, msg); }

  apply(msg) {
    switch (msg.type) {
      case 'snapshot':
        this.reset();
        this.source = msg.source; this.rev = msg.rev;
        if (msg.traj) this.traj = msg.traj;
        this.landmarks = msg.landmarks || []; this.gtLandmarks = msg.gt_landmarks || [];
        this.room = msg.room || null;
        this.metrics = msg.metrics || {}; this.events = msg.events || [];
        if (msg.status) this.status = msg.status;
        if (this.traj.slam.length) {
          const p = this.traj.slam[this.traj.slam.length - 1];
          this.pose = { p, R: null };
        }
        this.emit('snapshot', msg);
        break;
      case 'state': {
        if (msg.source !== this.source) { this.reset(); this.source = msg.source; }
        this.mode = msg.mode; this.pose = msg.pose; this.basePose = msg.base_pose; this.gtPose = msg.gt_pose;
        this.detections = msg.detections; this.roles = msg.roles || {}; this.imageSize = msg.image_size;
        this.landmarks = msg.landmarks; this.metrics = msg.metrics || this.metrics; this.events = msg.events || this.events;
        this.imu = msg.imu; this.vio = msg.vio; this.vo = msg.vo; this.progress = msg.progress ?? null;
        this.latency = msg.latency_ms ?? null; this.statusLite = msg.status_lite || null; this.checker = msg.checker;
        if (msg.traj_full) { this.traj = msg.traj_full; this.rev = msg.rev; }
        else if (msg.traj_pt) {
          const t = msg.traj_pt, T = this.traj;
          T.slam.push(t.slam); T.base.push(t.base); T.modes.push(t.mode);
          if (t.gt) T.gt.push(t.gt);
          if (t.err) T.errors.push(t.err);
          if (t.waypoint) T.waypoints.push(t.waypoint);
          if (msg.loop) T.loops.push(t.slam);
        }
        this.emit('state', msg);
        break;
      }
      default:
        this.emit(msg.type, msg);
    }
  }
}

function wsUrl(path) {
  const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
  return `${proto}//${location.host}${path}`;
}

// Auto-reconnecting websocket
class Socket {
  constructor(path, onMessage, onState) {
    this.path = path; this.onMessage = onMessage; this.onState = onState || (() => {});
    this.ws = null; this.open = false; this.connect();
  }
  connect() {
    const ws = new WebSocket(wsUrl(this.path));
    this.ws = ws;
    ws.onopen = () => { this.open = true; this.onState(true); };
    ws.onclose = () => { this.open = false; this.onState(false); setTimeout(() => this.connect(), 1500); };
    ws.onerror = () => ws.close();
    ws.onmessage = (ev) => { try { this.onMessage(JSON.parse(ev.data)); } catch (e) { console.error(e); } };
  }
  send(obj) { if (this.open && this.ws.readyState === 1) this.ws.send(JSON.stringify(obj)); }
  get buffered() { return this.ws ? this.ws.bufferedAmount : 0; }
}

async function api(path, body, method) {
  const opt = { method: method || (body !== undefined ? 'POST' : 'GET'), headers: {} };
  if (body !== undefined) { opt.headers['Content-Type'] = 'application/json'; opt.body = JSON.stringify(body); }
  const r = await fetch(path, opt);
  if (!r.ok) throw new Error(`${r.status} ${await r.text()}`);
  const ct = r.headers.get('content-type') || '';
  return ct.includes('json') ? r.json() : r.text();
}

function fmt(v, d = 3, unit = '') {
  if (v === null || v === undefined || Number.isNaN(v)) return '–';
  return (typeof v === 'number' ? v.toFixed(d) : v) + unit;
}

function toast(msg, ms = 2600) {
  let el = document.getElementById('toast');
  if (!el) { el = document.createElement('div'); el.id = 'toast'; el.className = 'toast'; document.body.appendChild(el); }
  el.textContent = msg; el.style.display = 'block';
  clearTimeout(el._t); el._t = setTimeout(() => (el.style.display = 'none'), ms);
}
