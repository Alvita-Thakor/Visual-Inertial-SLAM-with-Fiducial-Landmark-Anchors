"""
Timestamp synchronisation between the phone and the laptop.

1. Clock offset (NTP style).  The phone stamps every camera frame and IMU sample
   with its own monotonic clock (performance.now(), ms).  To relate that clock to
   the laptop clock, the phone periodically sends  ping{t0}; the server answers
   pong{t0, ts} and the phone reports back {t0, ts, t3}.  Assuming a symmetric
   link:
        rtt    = t3 - t0
        offset = ts - (t0 + t3) / 2          (server_time = phone_time + offset)
   We keep the last N samples and use the one with the smallest RTT, because it
   has the smallest possible asymmetry error (|error| <= rtt / 2).

2. Camera/IMU alignment.  Both streams come from the SAME phone clock, so they
   are already mutually synchronised.  The IMU ring buffer lets the estimator pull
   exactly the samples in (t_{k-1}, t_k] for camera frame k.
"""
import time
from collections import deque

import numpy as np


def server_ms():
    return time.perf_counter() * 1000.0


class ClockSync:
    def __init__(self, window=30):
        self.samples = deque(maxlen=window)
        self.offset_ms = None
        self.rtt_ms = None

    def add_sample(self, t0, ts, t3):
        rtt = float(t3) - float(t0)
        if rtt < 0 or rtt > 5000:
            return
        off = float(ts) - (float(t0) + float(t3)) / 2.0
        self.samples.append((rtt, off))
        best = min(self.samples, key=lambda s: s[0])
        self.rtt_ms, self.offset_ms = best

    def to_server_ms(self, t_phone_ms):
        if self.offset_ms is None:
            return None
        return float(t_phone_ms) + self.offset_ms

    def latency_ms(self, t_phone_ms):
        """End-to-end latency of a phone-stamped event, measured now on the server."""
        s = self.to_server_ms(t_phone_ms)
        return None if s is None else server_ms() - s

    def status(self):
        return {
            "offset_ms": None if self.offset_ms is None else round(self.offset_ms, 2),
            "rtt_ms": None if self.rtt_ms is None else round(self.rtt_ms, 2),
            "samples": len(self.samples),
        }


class ImuRingBuffer:
    """Time-ordered buffer of IMU samples: (t [s], acc[3] m/s^2, gyro[3] rad/s)."""

    def __init__(self, maxlen=6000):
        self.buf = deque(maxlen=maxlen)
        self._rate_times = deque(maxlen=400)

    def clear(self):
        self.buf.clear()
        self._rate_times.clear()

    def push(self, t, acc, gyro):
        if self.buf and t <= self.buf[-1][0]:
            return  # drop duplicates / out-of-order samples
        self.buf.append((float(t), np.asarray(acc, float), np.asarray(gyro, float)))
        self._rate_times.append(t)

    def extract(self, t_start, t_end):
        """Samples with t_start < t <= t_end (the IMU interval of one camera frame)."""
        return [s for s in self.buf if t_start < s[0] <= t_end]

    def latest(self):
        return self.buf[-1] if self.buf else None

    def rate_hz(self):
        if len(self._rate_times) < 2:
            return 0.0
        span = self._rate_times[-1] - self._rate_times[0]
        return (len(self._rate_times) - 1) / span if span > 0 else 0.0
