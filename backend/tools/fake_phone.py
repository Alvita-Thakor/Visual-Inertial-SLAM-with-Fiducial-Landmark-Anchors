"""
Fake phone: streams a synthetic experiment over /ws/mobile exactly like the web app
(base64 JPEG frames + batched IMU + NTP pings).  Lets you test the live path,
recording and replay without a phone.

    python tools/fake_phone.py --url wss://localhost:8000/ws/mobile --exp simple_path
"""
import argparse
import asyncio
import base64
import json
import ssl
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.core.experiment_simulator import Experiment  # noqa: E402


async def main(url, exp_name, speed):
    import websockets
    ctx = None
    if url.startswith("wss"):
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
    exp = Experiment(exp_name)
    t0 = time.perf_counter()
    now_ms = lambda: (time.perf_counter() - t0) * 1000.0
    states = 0
    async with websockets.connect(url, ssl=ctx, max_size=2 ** 24) as ws:
        await ws.send(json.dumps({"type": "hello", "ua": "fake-phone", "new_session": True}))

        async def rx():
            nonlocal states
            async for m in ws:
                d = json.loads(m)
                if d["type"] == "pong":
                    await ws.send(json.dumps({"type": "sync", "t0": d["t0"], "ts": d["ts"], "t3": now_ms()}))
                elif d["type"] == "state":
                    states += 1
                    if states % 30 == 0:
                        print(f"state #{states} mode={d['mode']} lat={d.get('latency_ms')}ms "
                              f"markers={len(d['landmarks'])} err={d['metrics'].get('err_slam_now')}")
        rtask = asyncio.create_task(rx())
        for k, (t, img, imu, gt) in enumerate(exp.frames()):
            target = t / speed
            while now_ms() / 1000.0 < target:
                await asyncio.sleep(0.002)
            if k % 30 == 0:
                await ws.send(json.dumps({"type": "ping", "t0": now_ms()}))
            if imu:  # IMU stamped on the same (phone) clock as the frames
                await ws.send(json.dumps({"type": "imu", "s": [[s[0] * 1000.0, *s[1].tolist(), *s[2].tolist()] for s in imu]}))
            jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 70])[1].tobytes()
            await ws.send(json.dumps({"type": "frame", "t": t * 1000.0, "jpeg": base64.b64encode(jpg).decode()}))
        await asyncio.sleep(1.0)
        rtask.cancel()
    print(f"done: sent {exp.n_frames} frames, received {states} state packets")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="wss://localhost:8000/ws/mobile")
    ap.add_argument("--exp", default="simple_path")
    ap.add_argument("--speed", type=float, default=1.0)
    a = ap.parse_args()
    asyncio.run(main(a.url, a.exp, a.speed))
