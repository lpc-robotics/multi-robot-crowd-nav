"""Module I 24B low-bandwidth peer beacon & timestamp-interpolated SE(2) pose buffer."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
import struct
import numpy as np


# Wire-compatible with Module III PeerBeacon24B, 10 ms modular clock.
BEACON_WIRE_FMT = "<BBHfffff"
PERIOD = 655.35
assert struct.calcsize(BEACON_WIRE_FMT) == 24


def wrap_angle(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def interp_angle(a0: float, a1: float, alpha: float) -> float:
    return wrap_angle(a0 + alpha * wrap_angle(a1 - a0))


@dataclass(frozen=True)
class PeerBeacon:
    robot: str
    stamp_s: float
    x: float
    y: float
    yaw: float
    vx: float = 0.0
    vy: float = 0.0
    tau_rem_s: float | None = None

    def pack_24b(self, robot_idx: int) -> bytes:
        if not 1 <= robot_idx <= 255:
            raise ValueError("robot index out of range")
        values = [self.x, self.y, self.vx, self.vy]
        if not all(math.isfinite(v) for v in values+[self.stamp_s]):
            raise ValueError("invalid pose")
        valid = self.tau_rem_s is not None and math.isfinite(self.tau_rem_s) and self.tau_rem_s >= 0
        ticks = round((self.stamp_s % PERIOD)*100)
        return struct.pack(BEACON_WIRE_FMT, robot_idx, int(valid), ticks, *values,
                           self.tau_rem_s if valid else -1.)

    @classmethod
    def unpack(cls, payload: bytes, reference: float, expected: str):
        if len(payload) != 24 or not math.isfinite(reference):
            raise ValueError("invalid beacon")
        i, flags, ticks, x, y, vx, vy, tau = struct.unpack(BEACON_WIRE_FMT, payload)
        t = ticks * .01
        t += PERIOD * round((reference-t)/PERIOD)
        if (expected != f"robot_{i}" or not i or flags & ~1 or
            not all(math.isfinite(z) for z in (x,y,vx,vy,tau)) or
            not -.06 <= reference-t <= .35 or (flags and tau<0)):
            raise ValueError("invalid identity, age or state")
        # Never infer a stationary heading from the world axes.
        yaw = math.atan2(vy,vx) if math.hypot(vx,vy) >= .08 else math.nan
        return cls(expected,t,x,y,yaw,vx,vy,tau if flags else None)


class PoseBuffer:
    """Timestamp-interpolated SE(2) pose buffer (eliminates sensor-to-odom sync lag)."""

    def __init__(self, maxlen: int = 200):
        self._buf: deque[tuple[float, float, float, float, float, float]] = deque(maxlen=maxlen)

    def push(
        self,
        stamp_s: float,
        x: float,
        y: float,
        yaw: float,
        vx: float = 0.0,
        vy: float = 0.0,
    ) -> None:
        t = float(stamp_s)
        if self._buf and t < self._buf[-1][0] - 1e-6:
            # Clock reset or out-of-order jump
            if self._buf[-1][0] - t > 1.0:
                self._buf.clear()
            else:
                return
        if self._buf and abs(t - self._buf[-1][0]) <= 1e-6:
            self._buf[-1] = (t, float(x), float(y), wrap_angle(float(yaw)), float(vx), float(vy))
            return
        self._buf.append((t, float(x), float(y), wrap_angle(float(yaw)), float(vx), float(vy)))

    def __len__(self) -> int:
        return len(self._buf)

    @property
    def latest(self) -> tuple[float, float, float, float, float, float] | None:
        return self._buf[-1] if self._buf else None

    def at(
        self,
        stamp_s: float,
        max_extrap_s: float = 0.06,
        max_gap_s: float = 0.25,
    ) -> tuple[float, float, float, float, float, float] | None:
        """Return (stamp_s, x, y, yaw, vx, vy) interpolated to exact sensor stamp_s."""
        if not self._buf:
            return None
        t = float(stamp_s)
        if len(self._buf) == 1:
            t0, x0, y0, th0, vx0, vy0 = self._buf[0]
            if abs(t - t0) <= max_extrap_s:
                return (t, x0, y0, th0, vx0, vy0)
            return None

        # Fast path: newest or slight forward extrapolation using velocity
        last = self._buf[-1]
        if t >= last[0]:
            dt = t - last[0]
            if dt > max_extrap_s:
                return None
            prev = self._buf[-2]
            step = last[0] - prev[0]
            if step > 1e-5 and step <= max_gap_s:
                vx = (last[1] - prev[1]) / step
                vy = (last[2] - prev[2]) / step
                wz = wrap_angle(last[3] - prev[3]) / step
            else:
                vx, vy, wz = last[4], last[5], 0.0
            return (t, last[1] + vx * dt, last[2] + vy * dt, wrap_angle(last[3] + wz * dt), vx, vy)

        # Too old?
        first = self._buf[0]
        if t < first[0]:
            if first[0] - t <= max_extrap_s:
                return (t, first[1], first[2], first[3], first[4], first[5])
            return None

        # Bracket interpolation (reverse scan since queries are near newest)
        items = list(self._buf)
        for i in range(len(items) - 2, -1, -1):
            a = items[i]
            b = items[i + 1]
            if a[0] <= t <= b[0]:
                dt = b[0] - a[0]
                if dt > max_gap_s:
                    return None
                alpha = 0.0 if dt <= 1e-9 else (t - a[0]) / dt
                x = a[1] + alpha * (b[1] - a[1])
                y = a[2] + alpha * (b[2] - a[2])
                yaw = interp_angle(a[3], b[3], alpha)
                vx = a[4] + alpha * (b[4] - a[4])
                vy = a[5] + alpha * (b[5] - a[5])
                return (t, x, y, yaw, vx, vy)
        return None
