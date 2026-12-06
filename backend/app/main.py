"""
FastAPI server: REST API + WebSocket hub.

    /            laptop "mission control" dashboard
    /mobile      phone web app (camera + IMU streaming, live map)
    /ws/mobile   phone -> server: frames, IMU batches, clock-sync, commands
    /ws/dashboard  dashboards (laptop or phone) <- state packets, annotated video

Processing model: the phone streams frames faster than they may be processed, so
only the newest frame is kept ("latest-wins" slot) and handed to one worker
thread; IMU samples are never dropped (ring buffer), so the IMU interval of the
next processed frame always covers the skipped frames.
"""
import asyncio
import base64
import json
import os
import socket
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles

from .core.calibration import CameraCalibration, ImuBiasCalibrator
from .core.clock_sync import ClockSync, ImuRingBuffer, server_ms
from .core.dataset import DatasetReader, DatasetRecorder, list_datasets
from .core.experiment_simulator import EXPERIMENTS, ROOM, Experiment, run_headless, sim_calibration
from .core.markers import marker_sheet
from .core.metrics import compute_metrics, summary_csv, trajectory_csv
from .core.pipeline import SlamPipeline

BACKEND = Path(__file__).resolve().parent.parent
FRONTEND = BACKEND.parent / "frontend"
STORAGE = BACKEND / "app" / "storage"
MAPS = STORAGE / "maps"
DATASETS = STORAGE / "datasets"
RESULTS = STORAGE / "results"
for d in (MAPS, DATASETS, RESULTS):
    d.mkdir(parents=True, exist_ok=True)
CALIB_FILE = STORAGE / "calibration.json"


def lan_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))  # no packet is sent; picks the LAN interface
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


class Client:
    """One websocket with its own bounded send queue (slow clients never block)."""

    def __init__(self, ws, role):
        self.ws, self.role = ws, role
        self.q = asyncio.Queue(maxsize=4)
        self.task = asyncio.create_task(self._run())

    def send(self, msg, droppable=True):
        if self.q.full():
            if not droppable:
                while not self.q.empty():
                    self.q.get_nowait()
                self.q.put_nowait(json.dumps(hub.snapshot_msg()))
            return
        self.q.put_nowait(msg if isinstance(msg, str) else json.dumps(msg))

    async def _run(self):
        try:
            while True:
                m = await self.q.get()
                await self.ws.send_text(m)
        except Exception:
            pass


class Hub:
    def __init__(self):
        self.calib = CameraCalibration().load(CALIB_FILE)
        self.imu_calib = ImuBiasCalibrator()
        self.pipeline = SlamPipeline(self.calib, self.imu_calib, source="live")
        self.clock = ClockSync()
        self.imu = ImuRingBuffer()
        self.clients = set()
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.latest = None               # (t_ms, jpeg_bytes, recv_server_ms)
        self.frame_event = asyncio.Event()
        self.last_proc_t = None
        self.task = None                 # running experiment / replay task
        self.task_name = None
        self.recorder = DatasetRecorder(DATASETS)
        self.results = {}
        self.mobile_info = {}
        self.mobile_stats = {"frames_in": 0, "frames_done": 0, "dropped": 0, "t0": time.time()}
        self.waypoints = []
        self.lock = asyncio.Lock()

    # ------------------------------------------------------------ messaging
    def broadcast(self, msg, roles=("dashboard", "mobile"), droppable=True):
        s = json.dumps(msg)
        for c in list(self.clients):
            if c.role in roles:
                c.send(s, droppable)

    def snapshot_msg(self):
        snap = self.pipeline.snapshot()
        snap["status"] = self.status()
        return snap

    def status(self):
        return {
            "mode": self.task_name or ("live" if self.mobile_connected() else "idle"),
            "mobile_connected": self.mobile_connected(),
            "mobile": self.mobile_info,
            "clock": self.clock.status(),
            "imu_hz": round(self.imu.rate_hz(), 1),
            "recording": self.recorder.status(),
            "calib": self.calib.to_dict(*self.pipeline.image_size),
            "imu_calib": self.imu_calib.to_dict(),
            "experiments": {k: v[0] for k, v in EXPERIMENTS.items()},
            "results": self.results,
            "reloc_mode": self.pipeline.slam.reloc_mode,
            "waypoints": self.waypoints,
            "url": f"https://{lan_ip()}:{os.environ.get('VIO_PORT', '8000')}/mobile",
            "stats": self.mobile_stats,
        }

    def mobile_connected(self):
        return any(c.role == "mobile" for c in self.clients)

    def publish(self, pkt, jpeg):
        pkt["status_lite"] = {"mode": self.task_name or "live", "imu_hz": round(self.imu.rate_hz(), 1),
                              "clock": self.clock.status(), "recording": self.recorder.active}
        full = "traj_full" in pkt
        self.broadcast(pkt, droppable=not full)
        if jpeg is not None:
            self.broadcast({"type": "video", "jpeg": base64.b64encode(jpeg).decode("ascii")},
                           roles=("dashboard",))

    # ------------------------------------------------------------ live phone path
    def new_live_pipeline(self):
        self.pipeline = SlamPipeline(self.calib, self.imu_calib, source="live")
        self.pipeline.waypoints = self.waypoints
        self.last_proc_t = None

    async def live_worker(self):
        loop = asyncio.get_running_loop()
        while True:
            await self.frame_event.wait()
            self.frame_event.clear()
            if self.latest is None or self.task is not None:
                continue
            t_ms, jpeg, _ = self.latest
            self.latest = None
            self.last_frame_t_ms = t_ms
            t = t_ms / 1000.0
            t0 = self.last_proc_t if self.last_proc_t is not None else t - 0.1
            samples = self.imu.extract(t0, t)
            self.last_proc_t = t
            pipe = self.pipeline

            def work():
                img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
                if img is None:
                    return None
                return pipe.process(t, img, samples, t_wall_ms=server_ms())
            try:
                out = await loop.run_in_executor(self.executor, work)
            except Exception as e:  # keep the server alive, report the error
                self.broadcast({"type": "error", "msg": f"pipeline: {e!r}"})
                continue
            if out is None:
                continue
            pkt, vis = out
            lat = self.clock.latency_ms(t_ms)
            pkt["latency_ms"] = None if lat is None else round(lat, 1)
            self.mobile_stats["frames_done"] += 1
            self.publish(pkt, vis)

    # ------------------------------------------------------------ experiments / replay
    async def run_experiment(self, name, speed=1.0):
        loop = asyncio.get_running_loop()
        self.task_name = f"sim:{name}"
        try:
            self.broadcast({"type": "event", "msg": f"Preparing experiment '{name}'..."})
            map_dict = None
            if name == "repeat_reloc":
                mp = MAPS / "sim_room_map.json"
                if not mp.exists():
                    self.broadcast({"type": "event", "msg": "No simulated map yet - building one (mapping pass)..."})
                    pipe_m, _ = await loop.run_in_executor(self.executor, lambda: run_headless("mapping", verbose=False))
                    mp.write_text(json.dumps(pipe_m.slam.map_dict(), indent=2))
                map_dict = json.loads(mp.read_text())
            exp = await loop.run_in_executor(self.executor, lambda: Experiment(name))
            pipe = SlamPipeline(sim_calibration(), ImuBiasCalibrator(), source=f"sim:{name}", speed_source="imu")
            pipe.gt_landmarks = exp.gt_landmarks
            pipe.room = ROOM
            if map_dict:
                pipe.load_map(map_dict, reloc=True)
            self.pipeline = pipe
            self.broadcast(self.snapshot_msg(), droppable=False)
            frames = exp.frames()
            dt = 1.0 / 15.0 / max(speed, 0.05)
            while True:
                t_start = time.perf_counter()
                item = await loop.run_in_executor(self.executor, lambda: next(frames, None))
                if item is None:
                    break
                t, img, imu, gt = item
                pkt, vis = await loop.run_in_executor(
                    self.executor, lambda: pipe.process(t, img, imu, gt=gt, t_wall_ms=server_ms()))
                pkt["progress"] = round(100.0 * pkt["frame"] / exp.n_frames, 1)
                self.publish(pkt, vis)
                await asyncio.sleep(max(0.0, dt - (time.perf_counter() - t_start)))
            m = compute_metrics(pipe.slam, pipe.tracker, exp.gt_landmarks, {"fps": round(pipe.fps(), 1)})
            self.results[name] = m
            (RESULTS / f"{name}_trajectory.csv").write_text(trajectory_csv(pipe.slam))
            if name != "repeat_reloc":
                (MAPS / "sim_room_map.json").write_text(json.dumps(pipe.slam.map_dict(), indent=2))
            self.broadcast({"type": "experiment_done", "name": name, "metrics": m}, droppable=False)
        except asyncio.CancelledError:
            self.broadcast({"type": "event", "msg": f"Experiment '{name}' stopped"})
        except Exception as e:
            self.broadcast({"type": "error", "msg": f"experiment {name}: {e!r}"})
            raise
        finally:
            self.task = None
            self.task_name = None

    async def run_replay(self, ds_name, speed=1.0):
        loop = asyncio.get_running_loop()
        self.task_name = f"replay:{ds_name}"
        try:
            rd = await loop.run_in_executor(self.executor, lambda: DatasetReader(DATASETS / ds_name))
            calib = CameraCalibration().from_dict(rd.meta["calibration"]) if "calibration" in rd.meta \
                else self.calib
            pipe = SlamPipeline(calib, ImuBiasCalibrator(), source=f"replay:{ds_name}")
            if rd.meta.get("imu_calib", {}).get("calibrated"):
                ic = rd.meta["imu_calib"]
                pipe.imu_calib.accel_bias = np.array(ic["accel_bias"])
                pipe.imu_calib.gyro_bias = np.array(ic["gyro_bias"])
                pipe.imu_calib.calibrated = True
                pipe.reset()
            self.pipeline = pipe
            self.broadcast(self.snapshot_msg(), droppable=False)
            it = rd.iterate()
            t_prev = None
            while True:
                t_start = time.perf_counter()
                item = await loop.run_in_executor(self.executor, lambda: next(it, None))
                if item is None:
                    break
                t, img, imu, wp, has_wp = item
                if has_wp:
                    pipe.request_waypoint(wp if wp is not None else None)
                pkt, vis = await loop.run_in_executor(self.executor, lambda: pipe.process(t, img, imu))
                pkt["progress"] = round(100.0 * pkt["frame"] / max(len(rd), 1), 1)
                self.publish(pkt, vis)
                gap = 0.066 if t_prev is None else t - t_prev
                t_prev = t
                await asyncio.sleep(max(0.0, gap / max(speed, 0.05) - (time.perf_counter() - t_start)))
            m = compute_metrics(pipe.slam, pipe.tracker)
            self.results[f"replay:{ds_name}"] = m
            (RESULTS / f"replay_{ds_name}_trajectory.csv").write_text(trajectory_csv(pipe.slam))
            self.broadcast({"type": "experiment_done", "name": f"replay:{ds_name}", "metrics": m}, droppable=False)
        except asyncio.CancelledError:
            self.broadcast({"type": "event", "msg": "Replay stopped"})
        finally:
            self.task = None
            self.task_name = None

    def stop_task(self):
        if self.task is not None:
            self.task.cancel()

    # ------------------------------------------------------------ commands (WS or REST)
    async def command(self, cmd, args=None):
        args = args or {}
        p = self.pipeline
        if cmd == "reset":
            self.stop_task()
            self.new_live_pipeline()
        elif cmd == "waypoint":
            pt = args.get("point")
            p.request_waypoint(pt)
            idx = p.waypoint_idx
            surveyed = self.waypoints[idx - 1] if pt is None and 0 < idx <= len(self.waypoints) else pt
            # timestamp of the frame being processed (self.latest is cleared once a frame is
            # taken for processing, which used to make these timestamps 0.000)
            t_wp = self.latest[0] if self.latest else getattr(self, "last_frame_t_ms", 0.0)
            self.recorder.add_waypoint(t_wp, surveyed)
        elif cmd == "save_map":
            name = args.get("name") or "room_map"
            (MAPS / f"{name}.json").write_text(json.dumps(p.slam.map_dict(), indent=2))
            p.slam._event(f"Map saved: {name}.json ({len(p.slam.landmarks)} markers)")
        elif cmd == "reloc":
            name = args.get("name") or "room_map"
            f = MAPS / f"{name}.json"
            if not f.exists():
                return {"ok": False, "error": f"{name}.json not found - save a map first"}
            self.stop_task()
            self.new_live_pipeline()
            self.pipeline.load_map(json.loads(f.read_text()), reloc=True)
        elif cmd == "imu_calib":
            self.imu_calib.start(float(args.get("duration", 3.0)))
        elif cmd == "record_start":
            if not self.recorder.active:
                self.recorder.start({"calibration": self.calib.to_dict(*p.image_size),
                                     "imu_calib": self.imu_calib.to_dict(),
                                     "device": self.mobile_info.get("ua", ""),
                                     "waypoints": self.waypoints})
        elif cmd == "record_stop":
            return {"ok": True, "dataset": self.recorder.stop()}
        elif cmd == "camera":
            self.calib.camera = "front" if args.get("facing") == "user" else "rear"
            for v in (p.vio_base, p.vio_slam):
                v.set_extrinsics(self.calib.R_C_I)
        else:
            return {"ok": False, "error": f"unknown command {cmd}"}
        self.broadcast(self.snapshot_msg(), droppable=False)
        return {"ok": True}


hub: Hub = None
app = FastAPI(title="VIO + ArUco SLAM (IE415)")
app.mount("/static", StaticFiles(directory=FRONTEND), name="static")


@app.on_event("startup")
async def _startup():
    global hub
    hub = Hub()
    asyncio.create_task(hub.live_worker())


# ------------------------------------------------------------------ pages
@app.get("/")
async def page_dashboard():
    return FileResponse(FRONTEND / "index.html")


@app.get("/mobile")
async def page_mobile():
    return FileResponse(FRONTEND / "mobile.html")


@app.get("/manifest.webmanifest")
async def manifest():
    return JSONResponse({"name": "VIO ArUco SLAM", "short_name": "VIO-SLAM", "start_url": "/mobile",
                         "display": "standalone", "background_color": "#0b1020", "theme_color": "#0b1020",
                         "icons": []}, media_type="application/manifest+json")


# ------------------------------------------------------------------ status / qr / markers
@app.get("/api/status")
async def api_status():
    return hub.status()


@app.get("/api/qr.png")
async def api_qr(url: str = None):
    url = url or hub.status()["url"]
    qr = cv2.QRCodeEncoder.create().encode(url)
    qr = cv2.resize(qr, None, fx=10, fy=10, interpolation=cv2.INTER_NEAREST)
    qr = cv2.copyMakeBorder(qr, 30, 30, 30, 30, cv2.BORDER_CONSTANT, value=255)
    return Response(cv2.imencode(".png", qr)[1].tobytes(), media_type="image/png")


def _marker_img(mid, px):
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    m = cv2.aruco.generateImageMarker(d, int(mid), px)
    q = px // 6  # one module of white quiet zone
    return cv2.copyMakeBorder(m, q, q, q, q, cv2.BORDER_CONSTANT, value=255)


@app.get("/api/markers/sheet.png")
async def api_marker_sheet(ids: str = "0,1,2,3,4,5,6,7", dpi: int = 150, size_cm: float = 5.0):
    pages = marker_sheet([int(i) for i in ids.split(",")], dpi=dpi, size_cm=size_cm)
    return Response(cv2.imencode(".png", pages[0])[1].tobytes(), media_type="image/png")


@app.get("/api/markers/{mid}.png")
async def api_marker(mid: int, px: int = 600):
    if not 0 <= mid < 50:
        raise HTTPException(404)
    return Response(cv2.imencode(".png", _marker_img(mid, px))[1].tobytes(), media_type="image/png")


# ------------------------------------------------------------------ calibration
@app.get("/api/calibration")
async def api_get_calib():
    return {"camera": hub.calib.to_dict(*hub.pipeline.image_size), "imu": hub.imu_calib.to_dict(),
            "checker": hub.pipeline.checker.status()}


@app.post("/api/calibration")
async def api_set_calib(req: Request):
    b = await req.json()
    c = hub.calib
    if "marker_size" in b:
        c.marker_size = float(b["marker_size"])
    if b.get("step_length"):
        c.step_length = float(b["step_length"])
        for v in (hub.pipeline.vio_base, hub.pipeline.vio_slam):
            v.step_length = v.steps.step_length = c.step_length
    if all(k in b and b[k] not in (None, "") for k in ("fx", "fy", "cx", "cy", "w", "h")):
        c.set_manual(b["w"], b["h"], b["fx"], b["fy"], b["cx"], b["cy"], b.get("dist"))
    if b.get("use_default"):
        c.ref_w = c.fx = None
        c.source = "default"
        if "focal_ratio" in b:
            c.default_focal_ratio = float(b["focal_ratio"])
    c.save(CALIB_FILE)
    return {"ok": True, "camera": c.to_dict(*hub.pipeline.image_size)}


@app.post("/api/calibration/checkerboard/{action}")
async def api_checker(action: str, req: Request):
    ch = hub.pipeline.checker
    if action == "start":
        b = await req.json() if (await req.body()) else {}
        ch.pattern = (int(b.get("cols", 9)), int(b.get("rows", 6)))
        ch.square = float(b.get("square", 0.025))
        ch.reset()
        ch.active = True
        return {"ok": True, **ch.status()}
    if action == "compute":
        try:
            r = ch.compute(hub.calib)
        except Exception as e:
            return {"ok": False, "error": str(e)}
        hub.calib.save(CALIB_FILE)
        return {"ok": True, **r}
    if action == "reset":
        ch.reset()
        return {"ok": True}
    raise HTTPException(404)


@app.post("/api/imu/calibrate")
async def api_imu_calib():
    hub.imu_calib.start(3.0)
    await asyncio.sleep(3.3)
    return hub.imu_calib.to_dict()


@app.post("/api/waypoints")
async def api_waypoints(req: Request):
    b = await req.json()
    hub.waypoints = [[float(v) for v in p] for p in b.get("points", [])]
    hub.pipeline.waypoints = hub.waypoints
    return {"ok": True, "waypoints": hub.waypoints}


# ------------------------------------------------------------------ commands / maps
@app.post("/api/cmd/{cmd}")
async def api_cmd(cmd: str, req: Request):
    b = await req.json() if (await req.body()) else {}
    return await hub.command(cmd, b)


@app.get("/api/maps")
async def api_maps():
    return [{"name": f.stem, "markers": len(json.loads(f.read_text()).get("landmarks", []))}
            for f in sorted(MAPS.glob("*.json"))]


@app.get("/api/export/map.json")
async def api_export_map():
    return JSONResponse(hub.pipeline.slam.map_dict(),
                        headers={"Content-Disposition": "attachment; filename=room_map.json"})


@app.get("/api/export/trajectory.csv")
async def api_export_traj():
    return PlainTextResponse(trajectory_csv(hub.pipeline.slam), media_type="text/csv",
                             headers={"Content-Disposition": "attachment; filename=trajectory.csv"})


@app.get("/api/export/report.csv")
async def api_export_report():
    res = dict(hub.results)
    cur = hub.pipeline.last_metrics
    if cur:
        res.setdefault(f"current:{hub.pipeline.source}", cur)
    return PlainTextResponse(summary_csv(res), media_type="text/csv",
                             headers={"Content-Disposition": "attachment; filename=report.csv"})


# ------------------------------------------------------------------ experiments / datasets
@app.get("/api/experiments")
async def api_experiments():
    return {"experiments": {k: v[0] for k, v in EXPERIMENTS.items()}, "results": hub.results,
            "running": hub.task_name}


@app.post("/api/experiments/{name}/run")
async def api_run_exp(name: str, speed: float = 1.0):
    if name not in EXPERIMENTS:
        raise HTTPException(404, f"unknown experiment {name}")
    hub.stop_task()
    await asyncio.sleep(0.05)
    hub.task = asyncio.create_task(hub.run_experiment(name, speed))
    return {"ok": True}


@app.post("/api/experiments/stop")
async def api_stop_exp():
    hub.stop_task()
    return {"ok": True}


@app.get("/api/datasets")
async def api_datasets():
    return list_datasets(DATASETS)


@app.post("/api/datasets/{name}/replay")
async def api_replay(name: str, speed: float = 1.0):
    if not (DATASETS / name / "meta.json").exists():
        raise HTTPException(404)
    hub.stop_task()
    await asyncio.sleep(0.05)
    hub.task = asyncio.create_task(hub.run_replay(name, speed))
    return {"ok": True}


# ------------------------------------------------------------------ websockets
async def _handle_common(c, msg):
    t = msg.get("type")
    if t == "ping":
        c.send({"type": "pong", "t0": msg["t0"], "ts": server_ms()}, droppable=False)
    elif t == "cmd":
        r = await hub.command(msg.get("cmd"), msg.get("args"))
        c.send({"type": "cmd_result", "cmd": msg.get("cmd"), **r}, droppable=False)


@app.websocket("/ws/dashboard")
async def ws_dashboard(ws: WebSocket):
    await ws.accept()
    c = Client(ws, "dashboard")
    hub.clients.add(c)
    c.send(hub.snapshot_msg(), droppable=False)
    try:
        while True:
            await _handle_common(c, json.loads(await ws.receive_text()))
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        hub.clients.discard(c)
        c.task.cancel()


@app.websocket("/ws/mobile")
async def ws_mobile(ws: WebSocket):
    await ws.accept()
    c = Client(ws, "mobile")
    hub.clients.add(c)
    c.send(hub.snapshot_msg(), droppable=False)
    try:
        while True:
            msg = json.loads(await ws.receive_text())
            t = msg.get("type")
            if t == "imu":
                for s in msg["s"]:
                    tm, a, g = s[0], s[1:4], s[4:7]
                    hub.imu.push(tm / 1000.0, a, g)
                    hub.recorder.add_imu(tm, a, g)
            elif t == "frame":
                jpeg = base64.b64decode(msg["jpeg"])
                hub.mobile_stats["frames_in"] += 1
                if hub.latest is not None:
                    hub.mobile_stats["dropped"] += 1
                hub.latest = (float(msg["t"]), jpeg, server_ms())
                hub.recorder.add_frame(float(msg["t"]), jpeg)
                hub.frame_event.set()
            elif t == "sync":
                hub.clock.add_sample(msg["t0"], msg["ts"], msg["t3"])
            elif t == "hello":
                hub.mobile_info = {"ua": msg.get("ua", ""), "w": msg.get("w"), "h": msg.get("h")}
                if msg.get("new_session", True) and hub.task is None:
                    hub.new_live_pipeline()
                    hub.imu.clear()
                    hub.broadcast(hub.snapshot_msg(), droppable=False)
            else:
                await _handle_common(c, msg)
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        hub.clients.discard(c)
        c.task.cancel()
