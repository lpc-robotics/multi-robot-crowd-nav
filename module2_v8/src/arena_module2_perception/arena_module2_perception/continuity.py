"""Bounded re-identification using only LiDAR track motion. No dormant publications."""
from dataclasses import dataclass
import json
import math

import numpy as np

from arena_human_model.io import ROOT
from .tracker import AdaptiveKalmanTracker


@dataclass
class Anchor:
    time: float
    xy: np.ndarray
    velocity: np.ndarray
    hits: int


class ContinuityTracker(AdaptiveKalmanTracker):
    """Remap a *confirmed* return only if its best retired ID is unambiguous.

    Dormant anchors never participate in filtering, prediction or publication.
    A reappearing trajectory starts a fresh KF and fresh behaviour history. Only
    the integer ID is restored. A live measurement suppresses a nearby extrapolation,
    never another measurement. Ambiguity leaves the new ID untouched.
    """

    def __init__(self, *, memory_s=6., reach=.45, exclusion=.43, **kwargs):
        self.memory_s = float(memory_s)
        self.reach = float(reach)
        self.exclusion = float(exclusion)
        super().__init__(**dict(dict(max_coast_s=1.8, gate_grow_per_s=.70), **kwargs))

    @classmethod
    def load(cls, path=ROOT/'models/v8/tracking.json'):
        return cls(**json.loads(path.read_text())['params'])

    def reset(self):
        super().reset()
        self.anchors = {}
        self.returned = set()
        self.suppressed = set()

    def _link(self, now, snapshots):
        dormant = {i: a for i, a in self.anchors.items()
                   if i not in snapshots and a.hits >= 4}
        new = {i: tr for i, tr in snapshots.items()
               if tr.confirmed and tr.measured_this_tick and i not in self.anchors}
        if not dormant or not new:
            return
        pairs = []
        for i, tr in new.items():
            for j, a in dormant.items():
                dt = now - a.time
                if dt <= 0 or dt > self.memory_s:
                    continue
                # Search a line segment from damped extrapolation to CV. A large
                # change in direction or a long invisible interval costs extra.
                v = a.velocity
                dx = tr.xy - a.xy
                tau = np.clip((v @ dx) / max(.015, v @ v), 0., dt)
                residual = np.linalg.norm(dx - tau*v)
                budget = min(2.2, .30 + self.reach * dt)
                cost = (residual + .18*np.linalg.norm(dx - v*dt)
                        + .24*np.linalg.norm(v - tr.vel) + .025*dt)
                if cost <= budget:
                    pairs.append((cost, i, j))
        # Mutual nearest neighbours with a margin. Apply simultaneously, so the
        # label chosen never depends on the order in the detection list.
        for cost, i, j in pairs:
            if any((u == i or v == j) and (u, v) != (i, j) and c < cost + .32
                   for c, u, v in pairs):
                continue
            self._tracks[j] = self._tracks.pop(i)
            self._tracks[j].track_id = j
            snapshots[j] = snapshots.pop(i)
            snapshots[j].track_id = j
            self.returned.add(j)

    def update(self, stamp_s, detections_by_sensor):
        now = float(stamp_s)
        if self._last_t is not None and now < self._last_t:
            self.reset()
        snapshots = super().update(now, detections_by_sensor)
        self.returned.clear()
        self.suppressed.clear()
        self.anchors = {i: a for i, a in self.anchors.items()
                        if now-a.time <= self.memory_s or i in snapshots}
        if self.memory_s > 0.:
            self._link(now, snapshots)
        seen = []
        for i, tr in snapshots.items():
            if tr.confirmed and tr.measured_this_tick:
                self.anchors[i] = Anchor(now, tr.xy.copy(), tr.vel.copy(), self._tracks[i].total_hits)
                seen.append(tr.xy)
        if seen and self.exclusion > 0:
            for i, tr in snapshots.items():
                if tr.confirmed and not tr.measured_this_tick and any(
                        math.dist(p, tr.xy) < self.exclusion for p in seen):
                    self.suppressed.add(i)
        return {i: tr for i, tr in snapshots.items() if i not in self.suppressed}
