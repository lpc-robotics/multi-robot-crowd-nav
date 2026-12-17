"""Module I (Eq. 1-26 V2.1): Local Perception Firewall & 24-Byte Peer Beacon.

Guarantees:
1. Physical stripping of all non-observable simulator truth (curiosity, fear, surprise,
   internal mode, profile, preferred_robot_id, hidden goals, social/direct stimuli).
2. Strict local visibility gating: Euclidean sensor range + robot FOV cone + static wall
   segment ray-casting occlusion (+ optional human-body line-of-sight occlusion).
3. Dual-tier sensor contract:
   - Tier-1 ('tier1'): position (x, y) + visible body orientation yaw within 12 m.
   - Tier-0 ('tier0'): pure 2D position centroid (x, y); body orientation forced to NaN.
4. Compact 24-byte peer robot unicast beacon M_j = (j, t_n, p_j, v_j, tau_rem_j)
   with linear peer trajectory extrapolation and age-inflated error bound (Eq. 21-26-V2).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
import struct
from typing import Any, Iterable, Sequence

import numpy as np

BEACON_STRUCT = struct.Struct("<BBHfffff")
BEACON_SIZE_BYTES = BEACON_STRUCT.size  # 1 + 1 + 2 + 5 * 4 = 24 bytes exact
assert BEACON_SIZE_BYTES == 24

FORBIDDEN_PSYCHOLOGY_KEYS = frozenset({
    "curiosity", "fear", "surprise", "variables", "compartments",
    "mode", "true_mode", "behavior", "profile", "preferred_robot_id",
    "goals", "task_goals", "return_goal", "target_point", "phase",
    "direct_c", "direct_f", "social_c", "social_f",
    "direct_C", "direct_F", "social_C", "social_F",
    "intents", "modifiers", "psychology_diagnostics", "plugin",
})


def wrap_angle_scalar(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def wrap_angle_array(angle: np.ndarray) -> np.ndarray:
    return np.arctan2(np.sin(angle), np.cos(angle))


@dataclass(frozen=True)
class PeerBeacon24B:
    """Exact 24-byte unicast peer beacon M_j(t_n) = (j, t_n, p_j, v_j, tau_rem_j) (Eq. 21-26-V2)."""
    robot_idx: int
    stamp_s: float
    px: float
    py: float
    vx: float
    vy: float
    tau_rem: float
    has_tau_rem: bool = True

    def pack(self) -> bytes:
        idx_u8 = int(self.robot_idx) & 0xFF
        flags_u8 = 0x01 if self.has_tau_rem else 0x00
        # 0.01s modular timestamp ticks in uint16 (wraps every 655.35s)
        stamp_ticks = int(round((self.stamp_s % 655.35) * 100.0)) & 0xFFFF
        tau_val = float(self.tau_rem) if self.has_tau_rem and math.isfinite(self.tau_rem) else -1.0
        raw = BEACON_STRUCT.pack(
            idx_u8, flags_u8, stamp_ticks,
            float(self.px), float(self.py),
            float(self.vx), float(self.vy),
            tau_val,
        )
        assert len(raw) == 24
        return raw

    @classmethod
    def unpack(cls, payload: bytes, *, reference_stamp_s: float | None = None) -> "PeerBeacon24B":
        if len(payload) != BEACON_SIZE_BYTES:
            raise ValueError(f"PeerBeacon24B requires exactly 24 bytes, got {len(payload)}")
        idx_u8, flags_u8, stamp_ticks, px, py, vx, vy, tau_val = BEACON_STRUCT.unpack(payload)
        has_tau = bool(flags_u8 & 0x01) and tau_val >= 0.0
        mod_s = stamp_ticks * 0.01
        if reference_stamp_s is not None:
            cycles = math.floor(reference_stamp_s / 655.35)
            stamp_s = cycles * 655.35 + mod_s
            if stamp_s - reference_stamp_s > 327.675:
                stamp_s -= 655.35
            elif reference_stamp_s - stamp_s > 327.675:
                stamp_s += 655.35
        else:
            stamp_s = mod_s
        return cls(
            robot_idx=int(idx_u8),
            stamp_s=float(stamp_s),
            px=float(px),
            py=float(py),
            vx=float(vx),
            vy=float(vy),
            tau_rem=float(tau_val) if has_tau else float("nan"),
            has_tau_rem=has_tau,
        )

    def extrapolate_positions(self, current_stamp_s: float, steps: int = 20, dt: float = 0.1) -> np.ndarray:
        """Constant-velocity peer trajectory extrapolation p_{j|i,h} (Eq. 23-V2)."""
        age = max(0.0, float(current_stamp_s - self.stamp_s))
        h_times = age + np.arange(steps, dtype=float) * dt
        p0 = np.array([self.px, self.py], dtype=float)
        v0 = np.array([self.vx, self.vy], dtype=float)
        return p0[None, :] + h_times[:, None] * v0[None, :]

    def error_bound(self, current_stamp_s: float, e_r0: float = 0.05, a_r_max: float = 1.0) -> float:
        """Age-inflated peer position error bound e_{R,ij} = e_{R,0} + 0.5*a*dt^2 / linear bound (Eq. 25-V2)."""
        age = max(0.0, float(current_stamp_s - self.stamp_s))
        return float(e_r0 + a_r_max * age)


def ray_occluded_by_walls(
    sensor_xy: np.ndarray,
    targets_xy: np.ndarray,
    wall_segments: np.ndarray | None,
    eps: float = 1e-6,
) -> np.ndarray:
    """Vectorized 2D line-segment intersection test between rays (sensor -> target) and walls.

    sensor_xy:     (2,)
    targets_xy:    (N, 2)
    wall_segments: (W, 4) array of [x1, y1, x2, y2], or None / empty.
    Returns bool mask (N,) where True indicates ray is blocked by at least one wall segment.
    """
    n_t = len(targets_xy)
    if wall_segments is None:
        return np.zeros(n_t, dtype=bool)
    walls = np.asarray(wall_segments, dtype=float).reshape(-1, 4)
    if len(walls) == 0 or n_t == 0:
        return np.zeros(n_t, dtype=bool)

    p = np.asarray(sensor_xy, dtype=float).reshape(1, 1, 2)   # (1, 1, 2)
    r = np.asarray(targets_xy, dtype=float)[:, None, :] - p    # (N, 1, 2)
    q = walls[None, :, :2]                                     # (1, W, 2)
    s = walls[None, :, 2:] - q                                 # (1, W, 2)

    r_cross_s = r[..., 0] * s[..., 1] - r[..., 1] * s[..., 0]  # (N, W)
    qp = q - p                                                 # (1, W, 2)
    qp_cross_s = qp[..., 0] * s[..., 1] - qp[..., 1] * s[..., 0]
    qp_cross_r = qp[..., 0] * r[..., 1] - qp[..., 1] * r[..., 0]

    non_parallel = np.abs(r_cross_s) > 1e-9
    denom = np.where(non_parallel, r_cross_s, 1.0)
    t = qp_cross_s / denom
    u = qp_cross_r / denom

    # Strict interior along ray (eps < t < 1 - eps) and inclusive along wall segment (-eps <= u <= 1 + eps)
    hit = non_parallel & (t > eps) & (t < 1.0 - eps) & (u >= -eps) & (u <= 1.0 + eps)
    # Mask out NaN target positions
    valid_target = np.all(np.isfinite(targets_xy), axis=-1)[:, None]
    return np.any(hit & valid_target, axis=1)


@dataclass(frozen=True)
class LocalObservationFrame:
    """Strictly sanitized causal local observation frame Z_{i,n}^{obs} for robot i."""
    stamp_s: float
    ego_robot_name: str
    tier: str
    ped_ids: tuple[int, ...]
    ped_xy: np.ndarray            # (N, 2) float, NaN where unseen/occluded
    ped_body_yaw: np.ndarray      # (N,) float, NaN in Tier-0 or where unseen/occluded/>12m
    visible_mask: np.ndarray      # (N,) bool
    occluded_mask: np.ndarray     # (N,) bool (in-range & in-FOV, but blocked by wall/body occlusion)
    ego_xy: np.ndarray            # (2,) float
    ego_yaw: float
    ego_vel: np.ndarray           # (2,) float
    peer_beacons: tuple[PeerBeacon24B, ...]


class LocalPerceptionBridge:
    """Physical perception firewall between simulator/ROS truth and online estimators/planners.

    Strictly enforces:
    - Whitelist-only geometric extraction (position x, y, and Tier-1 body heading yaw).
    - Zero leakage of simulator mental states, modes, profiles, or hidden goals.
    - Range + FOV + static wall ray-casting (+ optional human-body occlusion) + Gaussian noise.
    """

    def __init__(
        self,
        ego_robot_name: str = "robot_1",
        *,
        tier: str = "tier1",
        sensor_range_m: float = 12.0,
        body_yaw_range_m: float = 12.0,
        fov_deg: float = 360.0,
        wall_segments: np.ndarray | Sequence[Sequence[float]] | None = None,
        enable_body_occlusion: bool = False,
        person_radius_m: float = 0.4,
        pos_noise_std_m: float = 0.0,
        yaw_noise_std_rad: float = 0.0,
        seed: int = 20261207,
    ):
        if tier not in ("tier1", "tier0"):
            raise ValueError(f"tier must be 'tier1' or 'tier0', got {tier!r}")
        if sensor_range_m <= 0.0 or not (0.0 < fov_deg <= 360.0):
            raise ValueError("sensor_range_m must be > 0 and fov_deg in (0, 360]")
        self.ego_robot_name = str(ego_robot_name)
        self.tier = tier
        self.sensor_range_m = float(sensor_range_m)
        self.body_yaw_range_m = float(body_yaw_range_m)
        self.fov_deg = float(fov_deg)
        self.walls = (
            np.asarray(wall_segments, dtype=float).reshape(-1, 4)
            if wall_segments is not None and len(wall_segments) > 0
            else np.zeros((0, 4), dtype=float)
        )
        self.enable_body_occlusion = bool(enable_body_occlusion)
        self.person_radius_m = float(person_radius_m)
        self.pos_noise_std_m = float(max(0.0, pos_noise_std_m))
        self.yaw_noise_std_rad = float(max(0.0, yaw_noise_std_rad))
        self._rng = np.random.default_rng(seed)

    @staticmethod
    def _extract_whitelist_pedestrians(
        raw_people: Iterable[Any],
        ordered_ids: Sequence[int] | None = None,
    ) -> tuple[tuple[int, ...], np.ndarray, np.ndarray]:
        """Extract ONLY (id, x, y, yaw) from arbitrary dict / ROS message objects.

        Explicitly ignores all forbidden psychology / intent / goal attributes even if present.
        """
        extracted: dict[int, tuple[float, float, float]] = {}
        for idx, item in enumerate(raw_people):
            if isinstance(item, dict):
                # Whitelist-only read: NEVER touch FORBIDDEN_PSYCHOLOGY_KEYS
                pid = int(item.get("id", idx + 1))
                x = float(item["x"])
                y = float(item["y"])
                yaw_val = float(item["yaw"]) if "yaw" in item and item["yaw"] is not None else float("nan")
            elif hasattr(item, "position") and hasattr(item.position, "position"):
                # hunav_msgs/Agent
                pid = int(item.id)
                x = float(item.position.position.x)
                y = float(item.position.position.y)
                yaw_val = float(getattr(item, "yaw", float("nan")))
            elif hasattr(item, "pose") and hasattr(item.pose, "position"):
                # arena_people_msgs/Pedestrian
                pid = int(getattr(item, "id", idx + 1))
                x = float(item.pose.position.x)
                y = float(item.pose.position.y)
                q = item.pose.orientation
                yaw_val = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
            else:
                raise TypeError(f"Unsupported raw pedestrian object type: {type(item)!r}")
            extracted[pid] = (x, y, yaw_val)

        ids = tuple(ordered_ids) if ordered_ids is not None else tuple(sorted(extracted))
        n_p = len(ids)
        xy = np.full((n_p, 2), np.nan, dtype=float)
        body = np.full((n_p,), np.nan, dtype=float)
        for slot, pid in enumerate(ids):
            if pid in extracted:
                xy[slot, 0], xy[slot, 1], body[slot] = extracted[pid]
        return ids, xy, body

    def _human_body_occlusion(self, ego_xy: np.ndarray, ped_xy: np.ndarray, in_cone: np.ndarray) -> np.ndarray:
        """Check whether a closer visible pedestrian cylinder shadows a farther pedestrian."""
        n_p = len(ped_xy)
        occ = np.zeros(n_p, dtype=bool)
        if not self.enable_body_occlusion or n_p <= 1:
            return occ
        rel = ped_xy - ego_xy[None, :]
        dists = np.linalg.norm(rel, axis=-1)
        for i in range(n_p):
            if not in_cone[i] or not np.isfinite(dists[i]) or dists[i] < 1e-6:
                continue
            u_ray = rel[i] / dists[i]
            for j in range(n_p):
                if i == j or not in_cone[j] or not np.isfinite(dists[j]) or dists[j] >= dists[i]:
                    continue
                proj = float(np.dot(rel[j], u_ray))
                if 0.1 < proj < dists[i] - 0.1:
                    perp = float(np.linalg.norm(rel[j] - proj * u_ray))
                    if perp < 0.85 * self.person_radius_m:
                        occ[i] = True
                        break
        return occ

    def observe(
        self,
        stamp_s: float,
        raw_people: Iterable[Any],
        ego_xy: Sequence[float],
        ego_yaw: float,
        ego_vel: Sequence[float] = (0.0, 0.0),
        *,
        peer_beacons: Sequence[PeerBeacon24B | bytes] = (),
        ordered_ped_ids: Sequence[int] | None = None,
    ) -> LocalObservationFrame:
        """Filter raw world state through the local perception firewall."""
        ids, raw_xy, raw_body = self._extract_whitelist_pedestrians(raw_people, ordered_ped_ids)
        ego_p = np.asarray(ego_xy, dtype=float).reshape(2)
        ego_th = float(ego_yaw)
        ego_v = np.asarray(ego_vel, dtype=float).reshape(2)

        n_p = len(ids)
        if n_p == 0:
            decoded_beacons = tuple(
                PeerBeacon24B.unpack(b, reference_stamp_s=stamp_s) if isinstance(b, (bytes, bytearray)) else b
                for b in peer_beacons
            )
            return LocalObservationFrame(
                stamp_s=float(stamp_s),
                ego_robot_name=self.ego_robot_name,
                tier=self.tier,
                ped_ids=ids,
                ped_xy=np.zeros((0, 2), dtype=float),
                ped_body_yaw=np.zeros((0,), dtype=float),
                visible_mask=np.zeros((0,), dtype=bool),
                occluded_mask=np.zeros((0,), dtype=bool),
                ego_xy=ego_p.copy(),
                ego_yaw=ego_th,
                ego_vel=ego_v.copy(),
                peer_beacons=decoded_beacons,
            )

        finite_xy = np.all(np.isfinite(raw_xy), axis=-1)
        rel = np.where(finite_xy[:, None], raw_xy - ego_p[None, :], 0.0)
        dist = np.where(finite_xy, np.linalg.norm(rel, axis=-1), np.inf)
        in_range = finite_xy & (dist <= self.sensor_range_m)

        if self.fov_deg >= 360.0 - 1e-6:
            in_fov = in_range
        else:
            bearing = np.arctan2(rel[:, 1], rel[:, 0])
            rel_ang = np.abs(np.degrees(wrap_angle_array(bearing - ego_th)))
            in_fov = in_range & (rel_ang <= 0.5 * self.fov_deg)

        wall_occ = ray_occluded_by_walls(ego_p, raw_xy, self.walls) if len(self.walls) else np.zeros(n_p, dtype=bool)
        body_occ = self._human_body_occlusion(ego_p, raw_xy, in_fov & (~wall_occ))
        occluded = in_fov & (wall_occ | body_occ)
        visible = in_fov & (~occluded)

        obs_xy = np.full((n_p, 2), np.nan, dtype=float)
        if np.any(visible):
            vis_xy = raw_xy[visible].copy()
            if self.pos_noise_std_m > 0.0:
                vis_xy += self._rng.normal(0.0, self.pos_noise_std_m, size=vis_xy.shape)
            obs_xy[visible] = vis_xy

        obs_body = np.full((n_p,), np.nan, dtype=float)
        if self.tier == "tier1":
            body_vis = visible & (dist <= self.body_yaw_range_m) & np.isfinite(raw_body)
            if np.any(body_vis):
                b_vals = raw_body[body_vis].copy()
                if self.yaw_noise_std_rad > 0.0:
                    b_vals = wrap_angle_array(b_vals + self._rng.normal(0.0, self.yaw_noise_std_rad, size=b_vals.shape))
                obs_body[body_vis] = b_vals

        decoded_beacons = tuple(
            PeerBeacon24B.unpack(b, reference_stamp_s=stamp_s) if isinstance(b, (bytes, bytearray)) else b
            for b in peer_beacons
        )

        return LocalObservationFrame(
            stamp_s=float(stamp_s),
            ego_robot_name=self.ego_robot_name,
            tier=self.tier,
            ped_ids=ids,
            ped_xy=obs_xy,
            ped_body_yaw=obs_body,
            visible_mask=visible,
            occluded_mask=occluded,
            ego_xy=ego_p.copy(),
            ego_yaw=ego_th,
            ego_vel=ego_v.copy(),
            peer_beacons=decoded_beacons,
        )


def audit_zero_psychology_leakage(frame: LocalObservationFrame) -> bool:
    """Runtime / unit-test audit asserting zero forbidden fields exist on a firewall frame."""
    attrs = set(dir(frame)) | set(getattr(frame, "__dict__", {}).keys())
    leaked = attrs & FORBIDDEN_PSYCHOLOGY_KEYS
    if leaked:
        raise AssertionError(f"Perception firewall leaked forbidden attributes: {sorted(leaked)}")
    if frame.tier == "tier0" and np.any(np.isfinite(frame.ped_body_yaw)):
        raise AssertionError("Tier-0 perception contract violated: finite body yaw leaked!")
    if np.any(np.isfinite(frame.ped_xy[~frame.visible_mask])):
        raise AssertionError("Perception firewall leaked unseen or occluded pedestrian coordinates!")
    return True


class ObservationHistoryBuffer:
    """Causal 10 Hz sliding history buffer connecting LocalPerceptionBridge -> Module II."""

    def __init__(self, maxlen: int = 25, n_robots: int = 1, ego_slot: int = 0):
        self.maxlen = max(10, int(maxlen))
        self.n_robots = max(1, int(n_robots))
        self.ego_slot = int(ego_slot)
        self.reset()

    def reset(self):
        self.stamps: deque[float] = deque(maxlen=self.maxlen)
        self.P_buf: deque[np.ndarray] = deque(maxlen=self.maxlen)
        self.body_buf: deque[np.ndarray] = deque(maxlen=self.maxlen)
        self.R_buf: deque[np.ndarray] = deque(maxlen=self.maxlen)
        self.yaw_buf: deque[np.ndarray] = deque(maxlen=self.maxlen)
        self.vis_buf: deque[np.ndarray] = deque(maxlen=self.maxlen)
        self.occ_buf: deque[np.ndarray] = deque(maxlen=self.maxlen)
        self.last_seen_xy: np.ndarray | None = None
        self.last_seen_vel: np.ndarray | None = None
        self.last_seen_stamp: np.ndarray | None = None

    def push(self, frame: LocalObservationFrame, peer_slot_map: dict[int, int] | None = None):
        audit_zero_psychology_leakage(frame)
        n_p = len(frame.ped_ids)
        r_xy = np.full((self.n_robots, 2), np.nan, dtype=float)
        r_yaw = np.zeros((self.n_robots,), dtype=float)
        r_xy[self.ego_slot] = frame.ego_xy
        r_yaw[self.ego_slot] = frame.ego_yaw

        for b in frame.peer_beacons:
            slot = peer_slot_map.get(b.robot_idx) if peer_slot_map is not None else b.robot_idx
            if slot is not None and 0 <= slot < self.n_robots and slot != self.ego_slot:
                p_ext = b.extrapolate_positions(frame.stamp_s, steps=1, dt=0.1)[0]
                r_xy[slot] = p_ext
                spd = math.hypot(b.vx, b.vy)
                r_yaw[slot] = math.atan2(b.vy, b.vx) if spd >= 0.03 else (self.yaw_buf[-1][slot] if len(self.yaw_buf) else 0.0)

        if self.last_seen_xy is None or len(self.last_seen_xy) != n_p:
            self.last_seen_xy = np.full((n_p, 2), np.nan, dtype=float)
            self.last_seen_vel = np.zeros((n_p, 2), dtype=float)
            self.last_seen_stamp = np.full((n_p,), -1e9, dtype=float)

        vis = frame.visible_mask
        if len(self.P_buf) >= 1:
            prev_p = self.P_buf[-1]
            dt = max(1e-3, frame.stamp_s - self.stamps[-1])
            both_vis = vis & np.all(np.isfinite(prev_p), axis=-1)
            if np.any(both_vis):
                self.last_seen_vel[both_vis] = (frame.ped_xy[both_vis] - prev_p[both_vis]) / dt
        if np.any(vis):
            self.last_seen_xy[vis] = frame.ped_xy[vis]
            self.last_seen_stamp[vis] = frame.stamp_s

        self.stamps.append(frame.stamp_s)
        self.P_buf.append(frame.ped_xy.copy())
        self.body_buf.append(frame.ped_body_yaw.copy())
        self.R_buf.append(r_xy)
        self.yaw_buf.append(r_yaw)
        self.vis_buf.append(frame.visible_mask.copy())
        self.occ_buf.append(frame.occluded_mask.copy())

    def as_obs_prefix(self, short_hold_s: float = 0.4) -> dict[str, np.ndarray]:
        """Build causal obs_prefix {'P', 'R', 'yaw', 'body'} with optional <=0.4s short occlusion hold."""
        P = np.stack(self.P_buf, axis=0)
        if short_hold_s > 0.0 and len(P) >= 2:
            P = P.copy()
            max_hold_steps = int(round(short_hold_s / 0.1))
            for idx_p in range(P.shape[1]):
                hold = 0
                for t in range(1, len(P)):
                    if not np.all(np.isfinite(P[t, idx_p])) and np.all(np.isfinite(P[t - 1, idx_p])) and hold < max_hold_steps:
                        P[t, idx_p] = P[t - 1, idx_p]
                        hold += 1
                    elif np.all(np.isfinite(P[t, idx_p])):
                        hold = 0
        R = np.stack(self.R_buf, axis=0)
        # Replace unseen peer robots with distant finite sentinel outside 8m FOV only if build_origin_state needs finite R
        R_clean = np.where(np.isfinite(R), R, -1000.0)
        yaw = np.stack(self.yaw_buf, axis=0)
        body = np.stack(self.body_buf, axis=0)
        return dict(P=P, R=R_clean, yaw=yaw, body=body)
