"""Tier-0 2D LaserScan pedestrian detector with known-map static filtering & peer masking."""
from __future__ import annotations

import math
import numpy as np

from .lidar3d_detector import Detection
from .static_map_filter import StaticMapFilter


class Lidar2DPedestrianDetector:
    """Map-filtered 2D planar LaserScan detector for Tier-0 degradation benchmarks."""

    def __init__(
        self,
        map_filter: StaticMapFilter,
        *,
        min_range_m: float = 0.42,
        max_range_m: float = 11.5,
        peer_mask_radius_m: float = 0.58,
    ):
        self.map_filter = map_filter
        self.min_range_m = float(min_range_m)
        self.max_range_m = float(max_range_m)
        self.peer_mask_radius_m = float(peer_mask_radius_m)

    def detect(
        self,
        ranges: np.ndarray,
        angle_min: float,
        angle_increment: float,
        range_min: float,
        range_max: float,
        robot_xy: tuple[float, float],
        robot_yaw: float,
        peer_xy: np.ndarray | None = None,
    ) -> list[Detection]:
        r = np.asarray(ranges, dtype=np.float64)
        if r.size < 3 or not math.isfinite(angle_increment) or angle_increment == 0.0:
            return []
        lo = max(float(range_min), self.min_range_m)
        hi = min(float(range_max), self.max_range_m)
        valid = np.isfinite(r) & (r >= lo) & (r <= hi)
        if not np.any(valid):
            return []

        angles = float(angle_min) + np.arange(len(r), dtype=np.float64) * float(angle_increment)
        world_angles = angles + float(robot_yaw)
        pts_map = np.column_stack(
            (
                float(robot_xy[0]) + np.where(valid, r, 0.0) * np.cos(world_angles),
                float(robot_xy[1]) + np.where(valid, r, 0.0) * np.sin(world_angles),
            )
        )

        # Mask static map walls and teammate robots BEFORE clustering so walls cannot contaminate legs
        dyn = valid & (~self.map_filter.is_static_occupied(pts_map))
        if peer_xy is not None and len(peer_xy) > 0:
            peers = np.asarray(peer_xy, dtype=np.float64).reshape(-1, 2)
            r2 = self.peer_mask_radius_m ** 2
            for px, py in peers:
                if math.isfinite(px) and math.isfinite(py):
                    dyn &= ((pts_map[:, 0] - px) ** 2 + (pts_map[:, 1] - py) ** 2) > r2

        if not np.any(dyn):
            return []

        dist_safe = np.where(dyn, r, 0.0)
        base = np.minimum(dist_safe, np.roll(dist_safe, -1))
        jump_limit = np.clip(0.10 + 1.8 * base * abs(angle_increment), 0.14, 0.28)
        step_dist = np.linalg.norm(pts_map - np.roll(pts_map, -1, axis=0), axis=1)
        connect = dyn & np.roll(dyn, -1) & (step_dist <= jump_limit)
        full_circle = abs(len(r) * abs(angle_increment) - 2.0 * math.pi) <= 1.2 * abs(angle_increment)
        groups = np.split(np.arange(len(r)), np.flatnonzero(~connect[:-1]) + 1)
        if full_circle and connect[-1] and len(groups) > 1:
            groups[0] = np.concatenate((groups[-1], groups[0]))
            groups.pop()

        ego = np.asarray(robot_xy, dtype=np.float64)
        legs: list[tuple[np.ndarray, float, int, float]] = []
        bodies: list[tuple[np.ndarray, float, int, float]] = []
        for grp in groups:
            if len(grp) < 2 or not dyn[grp[0]]:
                continue
            xy = pts_map[grp]
            d_med = float(np.median(r[grp]))
            width = float(np.linalg.norm(np.ptp(xy, axis=0)) + d_med * abs(angle_increment))
            if not (0.035 <= width <= 0.65) or float(np.ptp(r[grp])) > 0.36:
                continue
            c = np.median(xy, axis=0)
            ray = c - ego
            rn = float(np.linalg.norm(ray))
            if rn > 0.05:
                c = c + (0.065 if width < 0.25 else 0.10) * (ray / rn)
            (legs if width < 0.26 else bodies).append((c, d_med, len(grp), width))

        # Greedy closest-pair leg merging
        paired: list[tuple[np.ndarray, float, int, float]] = list(bodies)
        if len(legs) >= 2:
            pairs = []
            for i in range(len(legs)):
                for j in range(i + 1, len(legs)):
                    sep = float(np.linalg.norm(legs[i][0] - legs[j][0]))
                    if 0.12 <= sep <= 0.54 and abs(legs[i][1] - legs[j][1]) <= 0.32:
                        pairs.append((sep, i, j))
            pairs.sort(key=lambda t: t[0])
            used = set()
            for sep, i, j in pairs:
                if i in used or j in used:
                    continue
                c = 0.5 * (legs[i][0] + legs[j][0])
                d_med = 0.5 * (legs[i][1] + legs[j][1])
                paired.append((c, d_med, legs[i][2] + legs[j][2], sep + 0.10))
                used.add(i)
                used.add(j)
            for idx, item in enumerate(legs):
                if idx not in used:
                    paired.append(item)
        else:
            paired.extend(legs)

        out: list[Detection] = []
        for c, d_med, n_pts, span in paired:
            out.append(
                Detection(
                    xy=(float(c[0]), float(c[1])),
                    sigma=0.12,
                    dist=float(d_med),
                    z_top=0.35,
                    z_min=0.35,
                    n_pts=int(n_pts),
                    span=float(span),
                    source="lidar2d",
                )
            )
        return out
