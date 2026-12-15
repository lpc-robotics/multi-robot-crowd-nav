"""Action-conditional 5-mode second-order SDE predictor for safe active crowd shaping.

Design principles:
1. Unified 5-mode taxonomy matching the online 5-mode estimator:
   MODES_5 = ('Pass', 'Surprised', 'Curious', 'Scared', 'Threatening').
2. Default stable baseline promoted to the Round 4 2nd-order SDE (5-mode unified),
   preserved alongside the new Antigravity bounded velocity-tracking action-conditional SDE.
3. Exact Ornstein-Uhlenbeck (underdamped Langevin) discrete-time integration with
   closed-form (position, velocity) joint Gaussian covariance and Taylor fallback as lambda -> 0.
4. Explicit support for candidate robot action plans (`RobotPlan`) and Common Random
   Numbers (CRN) counterfactual comparison for downstream active shaping planners.
5. Strict causality: origin state depends ONLY on observations at or before origin time t;
   candidate robot plans are externally proposed robot trajectories (never future human truth).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import hashlib
import math
import numpy as np

from .. import MODES_5, to_mode_5
from ..io import read_json
from ..model import SharedParameters, interaction_fields
from . import DEFAULT_SDE_BASELINE_PATH
from .kinetic_forecast import DT, SLOPE, arc, direction, visible

DEFAULT_FOV = (8.0, 270.0, 0.0, 0.5)
WORLD_BOUNDS = (0.0, 30.0, 0.0, 23.0)
PERSON_RADIUS = 0.4
ROBOT_RADIUS = 0.35
SHARED_LEGACY = SharedParameters()


@dataclass(frozen=True)
class RobotPlan:
    """Candidate multi-robot future trajectory over H left endpoints (step DT=0.1s).

    positions:  (H, R, 2) finite world coordinates at t + k*DT, k=0..H-1.
    yaws:       (H, R)    robot heading radians at t + k*DT.
    velocities: (H, R, 2) optional world velocity vectors (m/s); derived from
                finite differences along the plan if omitted.
    """
    positions: np.ndarray
    yaws: np.ndarray
    velocities: np.ndarray

    @classmethod
    def from_trajectory(cls, positions, yaws, velocities=None, dt=DT):
        pos = np.asarray(positions, dtype=float)
        yaw = np.asarray(yaws, dtype=float)
        if pos.ndim != 3 or pos.shape[-1] != 2 or yaw.shape != pos.shape[:2]:
            raise ValueError(f"invalid RobotPlan shapes: pos={pos.shape}, yaw={yaw.shape}")
        if not (np.all(np.isfinite(pos)) and np.all(np.isfinite(yaw))):
            raise ValueError("RobotPlan positions and yaws must be finite")
        if velocities is None:
            vel = np.zeros_like(pos)
            if len(pos) > 1:
                vel[:-1] = (pos[1:] - pos[:-1]) / dt
                vel[-1] = vel[-2]
        else:
            vel = np.asarray(velocities, dtype=float)
            if vel.shape != pos.shape or not np.all(np.isfinite(vel)):
                raise ValueError("invalid RobotPlan velocities")
        return cls(positions=pos, yaws=yaw, velocities=vel)

    @classmethod
    def from_arc_controls(cls, start_positions, start_yaws, speeds, omegas, steps=20, dt=DT):
        """Construct a candidate plan from constant-(v, omega) differential-drive controls."""
        r0 = np.asarray(start_positions, dtype=float)
        th0 = np.asarray(start_yaws, dtype=float)
        spd = np.asarray(speeds, dtype=float)
        omg = np.asarray(omegas, dtype=float)
        if r0.ndim != 2 or r0.shape[-1] != 2:
            raise ValueError("start_positions must be (R, 2)")
        n_r = len(r0)
        pos = np.empty((steps, n_r, 2), dtype=float)
        yaw = np.empty((steps, n_r), dtype=float)
        vel = np.empty((steps, n_r, 2), dtype=float)
        for k in range(steps):
            t = k * dt
            pos[k] = arc(r0, th0, spd, omg, t)
            yaw[k] = th0 + omg * t
            vel[k] = spd[:, None] * direction(yaw[k])
        return cls(positions=pos, yaws=yaw, velocities=vel)


def build_origin_state(obs_prefix, fov=DEFAULT_FOV, person=0, bounds=WORLD_BOUNDS):
    """Build strictly causal origin state from observations at ticks <= t.

    obs_prefix keys:
      'P':    (T, N, 2) observed pedestrian positions (NaN if missing)
      'R':    (T, R, 2) robot telemetry positions
      'yaw':  (T, R)    robot telemetry headings
      'body': (T, N)    pedestrian body heading (optional; falls back to velocity heading)
    """
    p = np.asarray(obs_prefix["P"], dtype=float)
    r_all = np.asarray(obs_prefix["R"], dtype=float)
    yaw_all = np.asarray(obs_prefix["yaw"], dtype=float)
    n_t = len(p)
    if n_t < 9:
        raise ValueError("at least 0.8s (9 frames at 10 Hz) of history required")
    if not np.all(np.isfinite(p[-9:, person])):
        raise ValueError("focal pedestrian must have finite 0.8s trailing history")

    speeds = np.einsum("t,tjd->jd", SLOPE, p[-6:])
    u0 = SLOPE @ p[-9:-3, person]
    v = speeds[person].copy()
    v_inst = (p[-1, person] - p[-3, person]) / 0.2
    v_prev = (p[-3, person] - p[-5, person]) / 0.2
    v_norm = float(np.linalg.norm(v))
    u0_norm = float(np.linalg.norm(u0))

    # Causal turn rate from trailing 0.3s velocity rotation + 0.2s recent turn rate
    if min(u0_norm, v_norm) >= 0.1:
        cross = float(u0[0] * v[1] - u0[1] * v[0])
        ct = float(np.arctan2(cross, float(u0 @ v)) / 0.3)
    else:
        ct = 0.0
    if min(float(np.linalg.norm(v_prev)), float(np.linalg.norm(v_inst))) >= 0.1:
        cross_s = float(v_prev[0] * v_inst[1] - v_prev[1] * v_inst[0])
        ct_short = float(np.arctan2(cross_s, float(v_prev @ v_inst)) / 0.2)
    else:
        ct_short = ct

    # Body yaw (fallback to velocity heading if body unavailable/NaN)
    if "body" in obs_prefix and np.isfinite(obs_prefix["body"][-1, person]):
        body_hist = np.asarray(obs_prefix["body"], dtype=float)
        body_now = float(body_hist[-1, person])
    else:
        body_hist = np.full(p.shape[:2], np.nan)
        heading_fallback = math.atan2(v[1], v[0]) if v_norm >= 0.05 else 0.0
        body_hist[:, person] = heading_fallback
        body_now = heading_fallback

    # Pedestrian perception & 0.5s memory of robots (strictly causal)
    span = min(n_t, int(math.ceil(fov[3] / DT)) + 3)
    r_win = r_all[-span:]
    yaw_win = yaw_all[-span:]
    b_win = body_hist[-span:, person]
    b_win = np.where(np.isfinite(b_win), b_win, body_now)
    seen_win = visible(p[-span:, person], b_win, r_win, fov)

    n_r = r_win.shape[1]
    r_pos = np.full((n_r, 2), np.nan, dtype=float)
    r_theta = np.full((n_r,), np.nan, dtype=float)
    r_speed = np.zeros((n_r,), dtype=float)
    r_omega = np.zeros((n_r,), dtype=float)
    r_known = np.zeros((n_r,), dtype=bool)
    for j in range(n_r):
        avail = np.flatnonzero(seen_win[:, j])
        if not len(avail):
            continue
        k = int(avail[-1])
        age = (len(r_win) - 1 - k) * DT
        if age > fov[3] + 1e-9:
            continue
        th = float(yaw_win[k, j])
        if k > 0 and seen_win[k - 1, j]:
            delta_th = th - float(yaw_win[k - 1, j])
            r_omega[j] = float(np.arctan2(np.sin(delta_th), np.cos(delta_th)) / DT)
            r_speed[j] = float(np.linalg.norm(r_win[k, j] - r_win[k - 1, j]) / DT)
        r_pos[j] = arc(r_win[k, j], th, r_speed[j], r_omega[j], age)
        r_theta[j] = th + r_omega[j] * age
        r_known[j] = True

    other = np.delete(p[-1], person, axis=0)
    other_v = np.delete(speeds, person, axis=0)
    # Mask neighbors without valid velocity so they don't inject NaN into CPA
    bad_other = ~np.all(np.isfinite(other), axis=-1)
    other = np.where(bad_other[:, None], np.nan, other)
    other_v = np.where(np.isfinite(other_v), other_v, 0.0)

    return dict(
        p=p[-1, person].copy(),
        v=v,
        v_inst=v_inst.copy(),
        u0=u0.copy(),
        body=body_now,
        ct=ct,
        ct_short=ct_short,
        r=r_pos,
        theta=r_theta,
        speed=r_speed,
        omega=r_omega,
        seen=seen_win[-1].copy(),
        known=r_known,
        r_raw=r_all[-1].copy(),
        yaw_raw=yaw_all[-1].copy(),
        other=other,
        other_v=other_v,
        n=int(p.shape[1]),
        bounds=np.asarray(bounds, dtype=float),
    )


def stack_states(states):
    """Stack list of homogeneous origin state dicts into batched arrays.

    Pads robot and neighbor dimensions with NaN if scenes in a batch have
    different numbers of robots or pedestrians (e.g., 1 vs 2 vs 3 robots,
    1 vs 6 pedestrians).
    """
    n_b = len(states)
    max_r = max(s["r"].shape[0] for s in states)
    max_h = max(s["other"].shape[0] for s in states)

    def pad2(arr, target, fill=np.nan):
        out = np.full((target, 2), fill, dtype=float)
        if len(arr):
            out[:len(arr)] = arr
        return out

    def pad1(arr, target, fill=np.nan, dtype=float):
        out = np.full((target,), fill, dtype=dtype)
        if len(arr):
            out[:len(arr)] = arr
        return out

    return dict(
        p=np.stack([s["p"] for s in states]),
        v=np.stack([s["v"] for s in states]),
        v_inst=np.stack([s.get("v_inst", s["v"]) for s in states]),
        u0=np.stack([s["u0"] for s in states]),
        body=np.array([s["body"] for s in states], dtype=float),
        ct=np.array([s["ct"] for s in states], dtype=float),
        ct_short=np.array([s.get("ct_short", s["ct"]) for s in states], dtype=float),
        r=np.stack([pad2(s["r"], max_r, np.nan) for s in states]),
        theta=np.stack([pad1(s["theta"], max_r, np.nan) for s in states]),
        speed=np.stack([pad1(s["speed"], max_r, 0.0) for s in states]),
        omega=np.stack([pad1(s["omega"], max_r, 0.0) for s in states]),
        seen=np.stack([pad1(s["seen"], max_r, False, bool) for s in states]),
        known=np.stack([pad1(s["known"], max_r, False, bool) for s in states]),
        other=np.stack([pad2(s["other"], max_h, np.nan) for s in states]),
        other_v=np.stack([pad2(s["other_v"], max_h, 0.0) for s in states]),
        n=np.array([s["n"] for s in states], dtype=float),
        bounds=np.stack([s["bounds"] for s in states]),
    )


def stack_robot_plans(plans, max_r, steps):
    """Stack optional per-origin RobotPlans into (N, steps, max_r, ...)."""
    n_b = len(plans)
    pos = np.full((n_b, steps, max_r, 2), np.nan, dtype=float)
    yaw = np.full((n_b, steps, max_r), np.nan, dtype=float)
    vel = np.zeros((n_b, steps, max_r, 2), dtype=float)
    has_plan = np.zeros((n_b, max_r), dtype=bool)
    for i, pl in enumerate(plans):
        if pl is None:
            continue
        r_i = pl.positions.shape[1]
        pos[i, :, :r_i] = pl.positions[:steps]
        yaw[i, :, :r_i] = pl.yaws[:steps]
        vel[i, :, :r_i] = pl.velocities[:steps]
        has_plan[i, :r_i] = True
    return dict(positions=pos, yaws=yaw, velocities=vel, has_plan=has_plan)


def ou_step_coeffs(lam, dt=DT):
    """Exact Ornstein-Uhlenbeck / Langevin coefficients for dv = (-lam*v + f)dt + sigma dW.

    Returns (psi1, psi2, c_vv, c_pv, c_pp) where:
      E[v(t+dt)] = v + psi1 * a,   a = f - lam * v
      E[p(t+dt)] = p + dt * v + psi2 * a
      Var(xi_v) = Q * c_vv, Cov(xi_p, xi_v) = Q * c_pv, Var(xi_p) = Q * c_pp.
    Smoothly falls back to exact Taylor series as lam * dt -> 0.
    """
    lam = max(0.0, float(lam))
    lh = lam * dt
    if lh < 2e-2:
        # 5-term Taylor expansion avoids catastrophic cancellation in (2*lh - 3 + 4e^-lh - e^-2lh)/lh^3
        psi1 = dt * (1.0 - 0.5 * lh + (lh ** 2) / 6.0 - (lh ** 3) / 24.0 + (lh ** 4) / 120.0)
        psi2 = (dt ** 2) * (0.5 - lh / 6.0 + (lh ** 2) / 24.0 - (lh ** 3) / 120.0 + (lh ** 4) / 720.0)
        c_vv = dt * (1.0 - lh + (2.0 / 3.0) * (lh ** 2) - (1.0 / 3.0) * (lh ** 3) + (2.0 / 15.0) * (lh ** 4))
        c_pv = (dt ** 2) * (0.5 - 0.5 * lh + (7.0 / 24.0) * (lh ** 2) - (1.0 / 8.0) * (lh ** 3) + (31.0 / 720.0) * (lh ** 4))
        c_pp = (dt ** 3) * (1.0 / 3.0 - 0.25 * lh + (7.0 / 60.0) * (lh ** 2) - (1.0 / 24.0) * (lh ** 3) + (31.0 / 2520.0) * (lh ** 4))
        return psi1, psi2, c_vv, c_pv, c_pp

    e1 = math.exp(-lh)
    e2 = math.exp(-2.0 * lh)
    psi1 = (1.0 - e1) / lam
    psi2 = (dt - psi1) / lam
    c_vv = (1.0 - e2) / (2.0 * lam)
    c_pv = ((1.0 - e1) ** 2) / (2.0 * lam * lam)
    c_pp = (2.0 * lh - 3.0 + 4.0 * e1 - e2) / (2.0 * lam ** 3)
    return psi1, psi2, max(1e-18, c_vv), c_pv, max(1e-18, c_pp)


def _sample_anisotropic_ou_noise(z_step, v, lam, q_par, q_perp, dt=DT):
    """Exact correlated (dp, dv) Gaussian increments with Frenet-aligned (q_par, q_perp)."""
    _, _, c_vv, c_pv, c_pp = ou_step_coeffs(lam, dt)
    sv_u = math.sqrt(c_vv)
    rho_u = c_pv / sv_u
    sp_cond_u = math.sqrt(max(0.0, c_pp - rho_u * rho_u))

    s_par = math.sqrt(max(1e-12, float(q_par)))
    s_perp = math.sqrt(max(1e-12, float(q_perp)))
    s_iso = math.sqrt(0.5 * (max(1e-12, float(q_par)) + max(1e-12, float(q_perp))))

    # z_step shape: (B, 2, 2): axis 1 = (z1, z2), axis 2 = (par/x, perp/y)
    z1 = z_step[:, 0, :]
    z2 = z_step[:, 1, :]

    speed = np.linalg.norm(v, axis=-1)
    moving = speed >= 0.1
    scale0 = np.where(moving, s_par, s_iso)
    scale1 = np.where(moving, s_perp, s_iso)
    scale = np.stack([scale0, scale1], axis=-1)

    dv_loc = scale * (sv_u * z1)
    dp_loc = scale * (rho_u * z1 + sp_cond_u * z2)

    tx = np.where(moving, v[:, 0] / np.maximum(speed, 1e-9), 1.0)
    ty = np.where(moving, v[:, 1] / np.maximum(speed, 1e-9), 0.0)
    # Rotate local (par, perp) -> world (x, y): t=(tx,ty), n=(-ty,tx)
    dv_x = tx * dv_loc[:, 0] - ty * dv_loc[:, 1]
    dv_y = ty * dv_loc[:, 0] + tx * dv_loc[:, 1]
    dp_x = tx * dp_loc[:, 0] - ty * dp_loc[:, 1]
    dp_y = ty * dp_loc[:, 0] + tx * dp_loc[:, 1]
    return np.stack([dp_x, dp_y], axis=-1), np.stack([dv_x, dv_y], axis=-1)


def _robot_state_at_step(s, step_idx, time_s, stacked_plan=None, lookahead=0.0):
    """Return (r_pos, r_yaw, r_vel, r_speed, r_valid) at step_idx for batched state s.

    When a RobotPlan is supplied, future positions/yaws/velocities follow the plan
    ONLY for robots that are currently known/visible to the pedestrian (strict FOV/memory
    gating prevents reacting to unseen robots behind walls or >8m away), while
    updated dynamic visibility can activate a planned robot that enters the 8m FOV.
    """
    if stacked_plan is not None:
        r_pos = stacked_plan["positions"][:, step_idx]
        r_yaw = stacked_plan["yaws"][:, step_idx]
        r_vel = stacked_plan["velocities"][:, step_idx]
        r_speed = np.linalg.norm(r_vel, axis=-1)
        # Mask robots not in plan or not known at origin
        known_mask = s["known"] & stacked_plan["has_plan"]
        r_pos = np.where(known_mask[..., None], r_pos, np.nan)
        r_yaw = np.where(known_mask, r_yaw, np.nan)
        r_vel = np.where(known_mask[..., None], r_vel, 0.0)
        r_speed = np.where(known_mask, r_speed, 0.0)
        if lookahead > 0.0:
            # Look ahead along the plan by round(lookahead/DT) steps if within plan
            h_steps = stacked_plan["positions"].shape[1]
            k_la = min(h_steps - 1, step_idx + int(round(lookahead / DT)))
            r_pos_la = np.where(known_mask[..., None], stacked_plan["positions"][:, k_la], np.nan)
            r_yaw_la = np.where(known_mask, stacked_plan["yaws"][:, k_la], np.nan)
            return r_pos, r_yaw, r_vel, r_speed, known_mask, r_pos_la, r_yaw_la
        return r_pos, r_yaw, r_vel, r_speed, known_mask, r_pos, r_yaw

    w = s["omega"]
    theta = s["theta"]
    speed = s["speed"]
    r_pos = arc(s["r"], theta, speed, w, time_s)
    r_yaw = theta + w * time_s
    r_vel = speed[..., None] * direction(r_yaw)
    known_mask = s["known"] & np.all(np.isfinite(r_pos), axis=-1)
    r_pos = np.where(known_mask[..., None], r_pos, np.nan)
    r_yaw = np.where(known_mask, r_yaw, np.nan)
    r_vel = np.where(known_mask[..., None], r_vel, 0.0)
    if lookahead > 0.0:
        r_pos_la = arc(r_pos, r_yaw, speed, w, lookahead)
        r_yaw_la = r_yaw + w * lookahead
        return r_pos, r_yaw, r_vel, speed, known_mask, r_pos_la, r_yaw_la
    return r_pos, r_yaw, r_vel, speed, known_mask, r_pos, r_yaw


def _compute_origin_attention(s, front_gap=1.75, front_vel_gain=1.0,
                              sigma_dist=2.5, gamma_vel=1.8, gamma_body=1.2,
                              use_front=False):
    """Strictly causal soft attention weights w_j over origin-known robots (shape: B x R)."""
    r0 = s["r"]
    known = s["known"] & np.all(np.isfinite(r0), axis=-1)
    if r0.shape[1] == 0:
        return np.zeros_like(known, dtype=float)
    th0 = np.nan_to_num(s["theta"])
    spd0 = s["speed"]
    target_pt = np.nan_to_num(r0)
    if use_front:
        offset = front_gap + front_vel_gain * spd0
        target_pt = target_pt + offset[..., None] * direction(th0)
    delta_t = target_pt - s["p"][:, None, :]
    dist_t = np.linalg.norm(delta_t, axis=-1)
    delta_r = np.nan_to_num(r0) - s["p"][:, None, :]
    dist_r = np.linalg.norm(delta_r, axis=-1)

    v0 = s["v"]
    v_norm = np.linalg.norm(v0, axis=-1)
    v_hat = v0 / np.maximum(v_norm[:, None], 1e-9)
    moving = (v_norm >= 0.1)[:, None]
    cos_v = np.sum(v_hat[:, None, :] * delta_t, axis=-1) / np.maximum(dist_t, 1e-9)
    cos_v = np.where(moving, cos_v, 0.0)

    b_hat = direction(s["body"])
    cos_b = np.sum(b_hat[:, None, :] * delta_r, axis=-1) / np.maximum(dist_r, 1e-9)

    logits = -dist_r / max(0.3, sigma_dist) + gamma_vel * cos_v + gamma_body * cos_b
    logits = np.where(known, logits, -1e9)
    max_l = np.max(logits, axis=-1, keepdims=True)
    ex = np.where(known, np.exp(np.clip(logits - max_l, -40.0, 0.0)), 0.0)
    denom = np.sum(ex, axis=-1, keepdims=True)
    return np.where(denom > 1e-12, ex / np.maximum(denom, 1e-12), 0.0)


def _cpa_avoidance_field(pos, vel, obs_pos, obs_vel, obs_valid,
                         t_horizon=1.6, sigma_cpa=0.95, tau_cpa=0.9, min_gap=0.75):
    """Closest-Point-of-Approach (CPA) tangential avoidance vector (shape: B x 2)."""
    if obs_pos.shape[1] == 0:
        return np.zeros_like(pos)
    rel_p = pos[:, None, :] - np.nan_to_num(obs_pos)
    rel_v = vel[:, None, :] - np.nan_to_num(obs_vel)
    v2 = np.sum(rel_v * rel_v, axis=-1)
    dot = np.sum(rel_p * rel_v, axis=-1)
    # Time to CPA in [0, t_horizon]; only active when objects are closing (dot < 0)
    t_cpa = np.clip(-dot / np.maximum(v2, 1e-6), 0.0, t_horizon)
    closing = (dot < -1e-4) & obs_valid
    r_cpa = rel_p + t_cpa[..., None] * rel_v
    d_cpa = np.linalg.norm(r_cpa, axis=-1)

    # If head-on collinear (d_cpa near 0), pick consistent right-hand passing normal
    rel_v_norm = np.linalg.norm(rel_v, axis=-1)
    perp = np.stack([rel_v[..., 1], -rel_v[..., 0]], axis=-1) / np.maximum(rel_v_norm[..., None], 1e-9)
    dir_cpa = np.where(
        (d_cpa > 0.05)[..., None],
        r_cpa / np.maximum(d_cpa[..., None], 1e-9),
        perp,
    )
    # Effective clearance at CPA
    gap_cpa = np.maximum(0.0, d_cpa - min_gap)
    weight = (
        np.exp(-0.5 * (gap_cpa / sigma_cpa) ** 2 - t_cpa / tau_cpa)
        * np.clip(-dot / np.maximum(np.linalg.norm(rel_p, axis=-1), 0.2), 0.0, 2.0)
        * closing
    )
    return np.sum(weight[..., None] * dir_cpa, axis=1)


def _wall_and_body_fields(pos, r_pos, r_valid, neighbors, n_pop, bounds):
    """Dimensionally clean short-range wall, robot-body, and neighbor repulsion (unitless force kernels)."""
    # Wall repulsion (4 rectangular boundaries)
    ds = np.column_stack([
        pos[:, 0] - bounds[:, 0],
        bounds[:, 1] - pos[:, 0],
        pos[:, 1] - bounds[:, 2],
        bounds[:, 3] - pos[:, 1],
    ])
    normals = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
    nearest = np.argmin(ds, axis=1)
    d_wall = ds[np.arange(len(pos)), nearest]
    wall = np.exp(np.clip(-(d_wall - PERSON_RADIUS) / 0.35, -30.0, 4.0))[:, None] * normals[nearest]

    # Short-range robot body + social clearance repulsion
    if r_pos.shape[1] > 0:
        dr = pos[:, None, :] - np.nan_to_num(r_pos)
        dist_r = np.linalg.norm(dr, axis=-1)
        away_r = dr / np.maximum(dist_r[..., None], 1e-9)
        gap_r = dist_r - (PERSON_RADIUS + ROBOT_RADIUS)
        # Near physical safety kernel (core.cpp: exp((0.1 - gap)/0.2))
        body_r = np.sum(
            (np.exp(np.clip((0.15 - gap_r) / 0.22, -30.0, 3.0)) * r_valid)[..., None] * away_r,
            axis=1,
        )
    else:
        body_r = np.zeros_like(pos)

    # Short-range neighbor repulsion
    if neighbors.shape[1] > 0:
        nh_valid = np.all(np.isfinite(neighbors), axis=-1)
        dh = pos[:, None, :] - np.nan_to_num(neighbors)
        dist_h = np.linalg.norm(dh, axis=-1)
        away_h = dh / np.maximum(dist_h[..., None], 1e-9)
        gap_h = dist_h - 2.0 * PERSON_RADIUS
        human_f = np.sum(
            (np.exp(np.clip(-gap_h / 0.55, -30.0, 3.0)) * nh_valid)[..., None] * away_h,
            axis=1,
        ) / np.maximum(np.sqrt(n_pop), 1.0)[:, None]
    else:
        human_f = np.zeros_like(pos)

    return wall, body_r, human_f


def _clip_vec(v, max_norm):
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    scale = np.minimum(1.0, max_norm / np.maximum(norm, 1e-12))
    return v * scale


def _project_bounds(p, bounds):
    px = np.clip(p[:, 0], bounds[:, 0] + PERSON_RADIUS, bounds[:, 1] - PERSON_RADIUS)
    py = np.clip(p[:, 1], bounds[:, 2] + PERSON_RADIUS, bounds[:, 3] - PERSON_RADIUS)
    return np.stack([px, py], axis=-1)


def default_action_sde_params():
    """Physically grounded initial parameters for the 5-mode Action-Conditional 2nd-Order SDE.

    Every parameter has explicit physical units and bounds:
      lam:       velocity relaxation rate 1/tau (s^-1), bounded [0.4, 6.0]
      beta_v:    continuation velocity weight (dimensionless), bounded [0.0, 1.1]
      turn_gain: decaying causal turn-rate continuation gain (dimensionless), [0.0, 1.0]
      turn_tau:  turn-rate decay time constant (s), [0.15, 2.0]
      g_main:    mode-specific primary robot interaction gain (m/s or s^-1), >= 0
      d_ref:     mode-specific standoff / front-offset / safe distance (m)
      k_slow:    approaching-robot speed reduction gain (Pass) or alignment gate (Threatening)
      a_cpa_r:   robot CPA sidestep acceleration gain (m/s^2), >= 0
      a_cpa_h:   neighbor CPA sidestep acceleration gain (m/s^2), >= 0
      a_body:    short-range robot body repulsion acceleration (m/s^2), >= 0
      a_human:   short-range neighbor repulsion acceleration (m/s^2), >= 0
      a_wall:    wall repulsion acceleration (m/s^2), >= 0
      q_par:     longitudinal velocity diffusion (m^2/s^3)
      q_perp:    lateral velocity diffusion (m^2/s^3)
      q_scale:   validation-calibrated diffusion multiplier
      conformal_r90 / conformal_r95: 20-step split-conformal 2D safety radii (m)
    """
    return {
        "Pass": dict(
            lam=1.8, alpha_v=0.75, beta_v=0.98, turn_gain=0.25, turn_tau=0.45,
            g_main=0.0, d_ref=2.5, k_slow=0.35,
            a_cpa_r=0.45, a_cpa_h=0.35, a_body=0.9, a_human=0.4, a_wall=0.8,
            q_par=0.015, q_perp=0.015, q_scale=1.0,
        ),
        "Surprised": dict(
            lam=2.4, alpha_v=0.85, beta_v=0.15, turn_gain=0.0, turn_tau=0.30,
            g_main=0.0, d_ref=1.5, k_slow=0.85,
            a_cpa_r=0.15, a_cpa_h=0.15, a_body=0.9, a_human=0.25, a_wall=0.8,
            q_par=0.012, q_perp=0.012, q_scale=1.0,
        ),
        "Curious": dict(
            lam=2.0, alpha_v=0.75, beta_v=0.25, turn_gain=0.20, turn_tau=0.45,
            g_main=0.65, d_ref=1.35, k_slow=0.55,
            a_cpa_r=0.15, a_cpa_h=0.45, a_body=0.9, a_human=0.45, a_wall=0.8,
            q_par=0.008, q_perp=0.008, q_scale=1.0,
        ),
        "Scared": dict(
            lam=2.2, alpha_v=0.80, beta_v=0.20, turn_gain=0.10, turn_tau=0.35,
            g_main=0.80, d_ref=4.0, k_slow=0.90,
            a_cpa_r=0.20, a_cpa_h=0.25, a_body=1.2, a_human=0.35, a_wall=0.8,
            q_par=0.010, q_perp=0.010, q_scale=1.0,
        ),
        "Threatening": dict(
            lam=2.4, alpha_v=0.80, beta_v=0.15, turn_gain=0.15, turn_tau=0.40,
            g_main=0.85, d_ref=1.75, k_slow=0.65,
            a_cpa_r=0.10, a_cpa_h=0.30, a_body=0.8, a_human=0.35, a_wall=0.8,
            q_par=0.030, q_perp=0.030, q_scale=1.0,
        ),
    }


def _desired_velocity_and_env(mode_name, s, pos, vel, step_idx, time_s, params,
                              stacked_plan, attn_weights, origin_align_gate):
    """Compute physically bounded desired velocity v* and recalibrated env acceleration."""
    r_pos, r_yaw, r_vel, r_speed, r_valid, _, _ = _robot_state_at_step(
        s, step_idx, time_s, stacked_plan=stacked_plan, lookahead=0.0
    )
    neighbors = s["other"] + s["other_v"] * time_s
    nh_valid = np.all(np.isfinite(neighbors), axis=-1)

    # Decaying-turn-rate velocity continuation using phase-lag-compensated causal velocity
    turn_gain = params["turn_gain"]
    turn_tau = max(0.08, params["turn_tau"])
    alpha_v = float(np.clip(params.get("alpha_v", 0.75), 0.0, 1.0))
    v0 = alpha_v * s["v_inst"] + (1.0 - alpha_v) * s["v"]
    v0_spd = np.linalg.norm(v0, axis=-1)
    v0_ang = np.arctan2(v0[:, 1], v0[:, 0])
    # Use recent 0.2s turn rate (less stale on S-bends / turn completion)
    ct_eff = 0.65 * s["ct_short"] + 0.35 * s["ct"]
    ct_clamped = np.clip(ct_eff, -2.2, 2.2)
    delta_ang = turn_gain * ct_clamped * turn_tau * (1.0 - np.exp(-time_s / turn_tau))
    delta_ang = np.where(v0_spd >= 0.1, delta_ang, 0.0)
    v_cont = v0_spd[:, None] * direction(v0_ang + delta_ang)

    any_robot = np.any(r_valid, axis=-1)
    beta_v = params["beta_v"]
    g_main = params["g_main"]
    d_ref = params["d_ref"]
    k_slow = params["k_slow"]

    if mode_name == "Pass":
        # Regular/Impassive: continue free velocity, slow down moderately if a robot approaches closely
        slow_factor = np.ones(len(pos), dtype=float)
        if r_pos.shape[1] > 0:
            dr = pos[:, None, :] - np.nan_to_num(r_pos)
            dist = np.linalg.norm(dr, axis=-1)
            # Closing rate > 0 means robot is approaching pedestrian
            closing = np.sum(dr * (r_vel - vel[:, None, :]), axis=-1) / np.maximum(dist, 0.1)
            threat_gain = (
                np.clip(closing / 0.45, 0.0, 1.0)
                * np.clip((4.0 - dist) / 2.2, 0.0, 1.0)
                * r_valid
            )
            max_gain = np.max(threat_gain, axis=-1)
            slow_factor = np.clip(1.0 - k_slow * max_gain, 0.25, 1.0)
        v_star = (beta_v * slow_factor)[:, None] * v_cont

    elif mode_name == "Surprised":
        # Observed robot causes braking toward zero; no visible robot falls back to velocity continuation
        has_close = np.zeros(len(pos), dtype=bool)
        if r_pos.shape[1] > 0:
            dist = np.linalg.norm(pos[:, None, :] - np.nan_to_num(r_pos), axis=-1)
            has_close = np.any(r_valid & (dist < 8.0), axis=-1)
        # k_slow controls stop decay when robot visible
        v_star = np.where(has_close[:, None], beta_v * v0, 0.92 * v_cont)

    elif mode_name == "Curious":
        # Approach attended robot until standoff gap d_ref; zero-crossing speed prevents sign flip!
        v_rob = np.zeros_like(pos)
        if r_pos.shape[1] > 0:
            to_r = np.nan_to_num(r_pos) - pos[:, None, :]
            dist = np.linalg.norm(to_r, axis=-1)
            u_to = to_r / np.maximum(dist[..., None], 1e-9)
            gap = dist - (PERSON_RADIUS + ROBOT_RADIUS)
            # Positive g_main approaches when gap > d_ref, mildly retreats when gap < d_ref
            spd_des = np.clip(g_main * (gap - d_ref), -0.35, k_slow)
            w = np.where(r_valid, attn_weights, 0.0)
            w_sum = np.sum(w, axis=-1, keepdims=True)
            w = np.where(w_sum > 1e-9, w / np.maximum(w_sum, 1e-9), 0.0)
            v_rob = np.sum((w * spd_des)[..., None] * u_to, axis=1)
        v_star = np.where(any_robot[:, None], v_rob + beta_v * v_cont, 0.95 * v_cont)

    elif mode_name == "Scared":
        # Multi-threat outward retreat up to safe standoff d_ref; stops cleanly beyond d_ref!
        v_esc = np.zeros_like(pos)
        if r_pos.shape[1] > 0:
            away = pos[:, None, :] - np.nan_to_num(r_pos)
            dist = np.linalg.norm(away, axis=-1)
            u_away = away / np.maximum(dist[..., None], 1e-9)
            gap = dist - (PERSON_RADIUS + ROBOT_RADIUS)
            # Active threat weight decays smoothly beyond d_ref
            deficit = np.maximum(0.0, d_ref - gap)
            w_threat = np.exp(-0.5 * (np.maximum(0.0, gap) / 2.8) ** 2) * (deficit > 0.0) * r_valid
            agg = np.sum(w_threat[..., None] * u_away, axis=1)
            agg_norm = np.linalg.norm(agg, axis=-1, keepdims=True)
            agg_dir = agg / np.maximum(agg_norm, 1e-9)
            max_spd = np.max(np.clip(g_main * deficit, 0.0, k_slow) * r_valid, axis=-1)
            v_esc = np.where(agg_norm > 1e-6, max_spd[:, None] * agg_dir, 0.0)
        # Beyond safe standoff, person stops cleanly (no phantom drift on stop/slow!)
        v_star = np.where(any_robot[:, None], v_esc + beta_v * v_cont, 0.90 * v_cont)

    elif mode_name == "Threatening":
        # Strictly positive bounded pursuit toward speed-adaptive robot front point q_f(t)
        v_thr = np.zeros_like(pos)
        if r_pos.shape[1] > 0:
            # Speed-adaptive front offset: d_ref + 1.0 * r_speed (matches interaction_v2.front_point)
            offset = d_ref + 1.0 * r_speed
            qf = np.nan_to_num(r_pos) + offset[..., None] * direction(np.nan_to_num(r_yaw))
            to_f = qf - pos[:, None, :]
            dist_f = np.linalg.norm(to_f, axis=-1)
            u_f = to_f / np.maximum(dist_f[..., None], 1e-9)
            # Bounded tanh attraction: far -> speed g_main toward qf; at qf -> 0 (automatic OU braking!)
            # Also track robot translational velocity when already close to qf (occupy/follow)
            spd_f = g_main * np.tanh(dist_f / 0.75)
            w = np.where(r_valid, attn_weights, 0.0)
            w_sum = np.sum(w, axis=-1, keepdims=True)
            w = np.where(w_sum > 1e-9, w / np.maximum(w_sum, 1e-9), 0.0)
            v_chase = np.sum((w * spd_f)[..., None] * u_f, axis=1)
            # Soft robot-velocity feedforward when already close to front point
            near_f = np.exp(-0.5 * (dist_f / 1.2) ** 2)
            v_ff = np.sum((w * near_f)[..., None] * r_vel, axis=1)
            v_front = _clip_vec(v_chase + 0.35 * v_ff, 1.35)
            # Causal alignment gate: if at origin person was already moving rapidly away (yield),
            # smoothly blend with velocity continuation instead of yanking backward
            g_gate = origin_align_gate[:, None]
            v_thr = g_gate * v_front + (1.0 - g_gate) * v_cont
        v_star = np.where(any_robot[:, None], v_thr + beta_v * v_cont, 0.92 * v_cont)
    else:
        raise ValueError(f"unknown 5-mode name: {mode_name}")

    v_star = _clip_vec(v_star, 1.55)

    # Recalibrated acceleration-unit environmental & CPA avoidance forces
    cpa_r = _cpa_avoidance_field(pos, vel, r_pos, r_vel, r_valid, t_horizon=1.6, sigma_cpa=0.95, tau_cpa=0.9, min_gap=PERSON_RADIUS + ROBOT_RADIUS)
    cpa_h = _cpa_avoidance_field(pos, vel, neighbors, s["other_v"], nh_valid, t_horizon=1.4, sigma_cpa=0.80, tau_cpa=0.8, min_gap=2.0 * PERSON_RADIUS)
    wall, body_r, human_f = _wall_and_body_fields(pos, r_pos, r_valid, neighbors, s["n"], s["bounds"])

    a_env = (
        params["a_cpa_r"] * cpa_r
        + params["a_cpa_h"] * cpa_h
        + params["a_body"] * body_r
        + params["a_human"] * human_f
        + params["a_wall"] * wall
    )
    return v_star, a_env


def rollout_action_sde(states, mode_name, params, noise=None, robot_plans=None,
                       steps=20, deterministic=False, _prestacked_b=None, _prestacked_plan=None):
    """Roll out the 5-mode Action-Conditional Bounded 2nd-Order SDE.

    states: list of OriginState dicts (length N).
    noise:  (steps, N, M, 2, 2) standard normal draws (ignored if deterministic=True).
    robot_plans: optional list of RobotPlan (length N) or None (causal extrapolation).
    Returns paths (N, M, steps, 2) and velocities (N, M, steps, 2).
    """
    b = _prestacked_b if _prestacked_b is not None else stack_states(states)
    n_b = len(b["p"])
    if deterministic:
        m = 1
        s = b
    else:
        if noise is None:
            raise ValueError("noise required for stochastic rollout")
        if noise.shape[0] != steps or noise.shape[1] != n_b or noise.shape[3:] != (2, 2):
            raise ValueError(f"unexpected noise shape {noise.shape}")
        m = noise.shape[2]
        s = {k: np.repeat(v, m, axis=0) for k, v in b.items()}

    stacked_plan = None
    if _prestacked_plan is not None:
        stacked_plan = _prestacked_plan if m == 1 else {k: np.repeat(v, m, axis=0) for k, v in _prestacked_plan.items()}
    elif robot_plans is not None:
        raw_plan = stack_robot_plans(robot_plans, b["r"].shape[1], steps)
        if m == 1:
            stacked_plan = raw_plan
        else:
            stacked_plan = {k: np.repeat(v, m, axis=0) for k, v in raw_plan.items()}

    use_front_attn = (mode_name == "Threatening")
    attn = _compute_origin_attention(s, front_gap=params["d_ref"], use_front=use_front_attn)

    # Causal origin alignment gate for Threatening (1.0 when chasing/holding near front, lower when fleeing/yielding)
    if mode_name == "Threatening" and s["r"].shape[1] > 0:
        r0 = np.nan_to_num(s["r"])
        th0 = np.nan_to_num(s["theta"])
        qf0 = r0 + (params["d_ref"] + 1.0 * s["speed"])[..., None] * direction(th0)
        to_f0 = np.sum(attn[..., None] * (qf0 - s["p"][:, None, :]), axis=1)
        dist_f0 = np.linalg.norm(to_f0, axis=-1)
        v0_spd = np.linalg.norm(s["v"], axis=-1)
        cos_f0 = np.sum(s["v"] * to_f0, axis=-1) / np.maximum(v0_spd * dist_f0, 1e-6)
        # Only attenuate when moving briskly (>0.25 m/s) sharply away from front point (cos < -0.2)
        yielding_cue = (v0_spd > 0.25) & (dist_f0 > 0.5) & (cos_f0 < -0.15)
        gate_floor = float(np.clip(params["k_slow"], 0.15, 1.0))
        origin_gate = np.where(yielding_cue, gate_floor, 1.0)
    else:
        origin_gate = np.ones(len(s["p"]), dtype=float)

    lam = max(0.05, float(params["lam"]))
    psi1, psi2, _, _, _ = ou_step_coeffs(lam, DT)
    q_scale = float(params.get("q_scale", 1.0))
    q_par = max(1e-10, float(params["q_par"]) * (q_scale ** 2))
    q_perp = max(1e-10, float(params["q_perp"]) * (q_scale ** 2))

    alpha_v = float(np.clip(params.get("alpha_v", 0.75), 0.0, 1.0))
    v_init = alpha_v * s["v_inst"] + (1.0 - alpha_v) * s["v"]
    pos = s["p"].copy()
    vel = _clip_vec(v_init.copy(), 1.6)
    paths = np.empty((n_b, m, steps, 2), dtype=float)
    vels = np.empty((n_b, m, steps, 2), dtype=float)

    for k in range(steps):
        time_s = k * DT
        v_star, a_env = _desired_velocity_and_env(
            mode_name, s, pos, vel, k, time_s, params, stacked_plan, attn, origin_gate
        )
        acc = _clip_vec(lam * (v_star - vel) + a_env, 3.0)
        pos_next = pos + DT * vel + psi2 * acc
        vel_next = vel + psi1 * acc

        if not deterministic:
            z_k = noise[k].reshape(-1, 2, 2)
            dp_n, dv_n = _sample_anisotropic_ou_noise(z_k, vel, lam, q_par, q_perp, DT)
            pos_next = pos_next + dp_n
            vel_next = vel_next + dv_n

        vel = _clip_vec(vel_next, 1.6)
        pos = _project_bounds(pos_next, s["bounds"])
        paths[:, :, k, :] = pos.reshape(n_b, m, 2)
        vels[:, :, k, :] = vel.reshape(n_b, m, 2)

    return paths, vels


def rollout_r4_baseline(states, params_entry, noise, robot_plans=None, steps=20):
    """Exact Round 4 2nd-order SDE baseline (for 5-mode default baseline & fair comparison).

    Supports optional `robot_plans` so the baseline can also be tested under action plans.
    """
    b = stack_states(states)
    n_b = len(states)
    m = noise.shape[2]
    s = {k: np.repeat(v, m, axis=0) for k, v in b.items()}
    stacked_plan = None
    if robot_plans is not None:
        raw_plan = stack_robot_plans(robot_plans, b["r"].shape[1], steps)
        stacked_plan = {k: np.repeat(v, m, axis=0) for k, v in raw_plan.items()}

    coef = np.asarray(params_entry["coef"], dtype=float)
    q_val = float(params_entry["Q"])
    pos = s["p"].copy()
    vel = s["v"].copy()
    paths = np.empty((n_b, m, steps, 2), dtype=float)
    vels = np.empty((n_b, m, steps, 2), dtype=float)

    for k in range(steps):
        time_s = k * DT
        r_pos, r_yaw, _, _, _, r_pos_la, r_yaw_la = _robot_state_at_step(
            s, k, time_s, stacked_plan=stacked_plan, lookahead=0.6
        )
        point = r_pos_la + SHARED_LEGACY.front_offset * direction(r_yaw_la)
        neighbors = s["other"] + s["other_v"] * time_s
        f = interaction_fields(
            dict(
                position=pos,
                robots=r_pos,
                robot_directions=direction(r_yaw),
                front_points=point,
                neighbors=neighbors,
                normalization=s["n"],
                bounds=s["bounds"],
            ),
            SHARED_LEGACY,
        )
        near = s["other"] + s["other_v"] * (time_s + 0.6) - (pos + vel * 0.6)[:, None]
        dist = np.linalg.norm(near, axis=-1)
        advance = np.nansum(
            -near / np.maximum(dist, 0.1)[..., None] * np.exp(-0.5 * (dist / 1.25) ** 2)[..., None],
            axis=1,
        )
        rot = np.stack([-vel[:, 1], vel[:, 0]], axis=1) * np.clip(s["ct"], -2.5, 2.5)[:, None] * math.exp(-time_s / 0.65)
        rot = np.where((np.linalg.norm(vel, axis=1) >= 0.1)[:, None], rot, 0.0)
        x = np.stack([s["u0"] - vel, f["radial"], f["front"], rot, advance], axis=-1)
        env = f["human"] + f["wall"] + f["body"]
        a = env + x @ coef

        z_k = noise[k].reshape(-1, 2, 2)
        dv = math.sqrt(DT * q_val) * z_k[:, 0]
        pos = pos + DT * vel + 0.5 * (DT ** 2) * a + 0.5 * DT * dv + math.sqrt(q_val * (DT ** 3) / 12.0) * z_k[:, 1]
        vel = vel + DT * a + dv
        paths[:, :, k, :] = pos.reshape(n_b, m, 2)
        vels[:, :, k, :] = vel.reshape(n_b, m, 2)
    return paths, vels


def rollout_cv_calibrated(states, q_val, noise, steps=20):
    """Fair probabilistic Constant-Velocity baseline with calibrated velocity/position diffusion."""
    b = stack_states(states)
    n_b = len(states)
    m = noise.shape[2]
    s = {k: np.repeat(v, m, axis=0) for k, v in b.items()}
    pos = s["p"].copy()
    vel = s["v"].copy()
    paths = np.empty((n_b, m, steps, 2), dtype=float)
    vels = np.empty((n_b, m, steps, 2), dtype=float)
    sq_v = math.sqrt(DT * max(0.0, float(q_val)))
    sq_p = math.sqrt(max(0.0, float(q_val)) * (DT ** 3) / 12.0)
    for k in range(steps):
        z_k = noise[k].reshape(-1, 2, 2)
        dv = sq_v * z_k[:, 0]
        pos = pos + DT * vel + 0.5 * DT * dv + sq_p * z_k[:, 1]
        vel = vel + dv
        paths[:, :, k, :] = pos.reshape(n_b, m, 2)
        vels[:, :, k, :] = vel.reshape(n_b, m, 2)
    return paths, vels


def rollout_ct_damped(states, turn_tau, q_val, noise, steps=20):
    """Damped constant-turn-rate baseline (A0): omega(t) = ct * exp(-t / turn_tau)."""
    b = stack_states(states)
    n_b = len(states)
    m = noise.shape[2]
    s = {k: np.repeat(v, m, axis=0) for k, v in b.items()}
    pos = s["p"].copy()
    v0 = s["v"]
    spd = np.linalg.norm(v0, axis=-1)
    ang = np.arctan2(v0[:, 1], v0[:, 0])
    ct = np.where(spd >= 0.1, np.clip(s["ct"], -2.5, 2.5), 0.0)
    tau = max(0.05, float(turn_tau))
    paths = np.empty((n_b, m, steps, 2), dtype=float)
    vels = np.empty((n_b, m, steps, 2), dtype=float)
    vel = v0.copy()
    sq_v = math.sqrt(DT * max(0.0, float(q_val)))
    sq_p = math.sqrt(max(0.0, float(q_val)) * (DT ** 3) / 12.0)
    noise_p = np.zeros_like(pos)
    noise_v = np.zeros_like(vel)
    for k in range(steps):
        t_mid = (k + 0.5) * DT
        d_ang = ct * tau * (1.0 - math.exp(-t_mid / tau))
        v_det = spd[:, None] * direction(ang + d_ang)
        z_k = noise[k].reshape(-1, 2, 2)
        dv = sq_v * z_k[:, 0]
        noise_p = noise_p + DT * noise_v + 0.5 * DT * dv + sq_p * z_k[:, 1]
        noise_v = noise_v + dv
        pos = pos + DT * v_det
        p_out = _project_bounds(pos + noise_p, s["bounds"])
        paths[:, :, k, :] = p_out.reshape(n_b, m, 2)
        vels[:, :, k, :] = (v_det + noise_v).reshape(n_b, m, 2)
    return paths, vels


def crn_noise(tag, steps=20, particles=64):
    """Deterministic Common Random Numbers (CRN) noise tensor (steps, 1, particles, 2, 2)."""
    seed = int.from_bytes(hashlib.sha256(str(tag).encode()).digest()[:8], "little")
    return np.random.default_rng(seed).normal(size=(steps, 1, particles, 2, 2))


class ActionConditionalSDE:
    """Deployable 5-mode Action-Conditional 2nd-Order SDE predictor.

    Supports both:
    - family == 'r4_5mode_baseline' (promoted Round 4 default stable baseline)
    - family == 'ag_r1_action_sde'  (Antigravity Round 1 bounded velocity-tracking action SDE)

    Provides single-mode or 5-mode posterior mixture predictions, calibrated 90%/95%
    safety envelopes, and CRN counterfactual comparison across candidate robot actions.
    """

    def __init__(self, document):
        self.document = document
        self.family = document["family"]
        if self.family not in ("r4_5mode_baseline", "ag_r1_action_sde"):
            raise ValueError(f"unsupported SDE model family: {self.family}")
        self.modes = document["modes"]
        for m in MODES_5:
            if m not in self.modes:
                raise ValueError(f"missing 5-mode entry: {m}")
        self.conformal = document.get("conformal_radii", {})

    @classmethod
    def from_file(cls, path=None):
        p = DEFAULT_SDE_BASELINE_PATH if path is None else Path(path)
        return cls(read_json(p))

    def _normalize_belief(self, mode_or_belief):
        if isinstance(mode_or_belief, (str, int)):
            m5 = to_mode_5(mode_or_belief)
            b = np.zeros(5, dtype=float)
            b[MODES_5.index(m5)] = 1.0
            return b
        b = np.asarray(mode_or_belief, dtype=float)
        if b.shape == (6,):
            b = np.array([b[0] + b[1], b[2], b[3], b[4], b[5]], dtype=float)
        if b.shape != (5,) or not np.all(np.isfinite(b)) or np.any(b < -1e-9):
            raise ValueError(f"invalid 5-mode belief: {mode_or_belief}")
        b = np.clip(b, 0.0, None)
        s = float(b.sum())
        if s <= 0.0:
            raise ValueError("belief must have positive sum")
        return b / s

    def predict(self, origin_state, mode_or_belief, *, robot_plan=None, steps=20,
                particles=64, seed=0, noise=None):
        """Predict 2s pedestrian trajectory distribution under optional candidate robot plan."""
        belief = self._normalize_belief(mode_or_belief)
        if noise is None:
            noise = np.random.default_rng(seed).normal(size=(steps, 1, particles, 2, 2))
        elif noise.shape != (steps, 1, particles, 2, 2):
            raise ValueError(f"noise shape mismatch: {noise.shape}")

        plans_arg = None if robot_plan is None else [robot_plan]
        # Allocate particles stratified across active modes (exact CRN per mode when single mode)
        active = [i for i, w in enumerate(belief) if w > 1e-6]
        if len(active) == 1:
            k = active[0]
            mode_name = MODES_5[k]
            if self.family == "r4_5mode_baseline":
                paths, vels = rollout_r4_baseline([origin_state], self.modes[mode_name], noise, plans_arg, steps)
            else:
                paths, vels = rollout_action_sde([origin_state], mode_name, self.modes[mode_name], noise, plans_arg, steps)
            paths = paths[0]
            vels = vels[0]
            mean = paths.mean(axis=0)
            r90 = np.asarray(self.conformal.get("r90", {}).get(mode_name, np.zeros(steps)), dtype=float)[:steps]
            r95 = np.asarray(self.conformal.get("r95", {}).get(mode_name, np.zeros(steps)), dtype=float)[:steps]
        else:
            # Mixture rollout: evaluate all active modes with shared CRN and weight moments + stratified samples
            per_mode_paths = {}
            per_mode_vels = {}
            counts = np.floor(belief * particles).astype(int)
            rem = particles - int(counts.sum())
            if rem > 0:
                order = np.argsort(-(belief * particles - counts))
                for idx in order[:rem]:
                    counts[idx] += 1
            sampled_p = []
            sampled_v = []
            cursor = 0
            mean = np.zeros((steps, 2), dtype=float)
            r90 = np.zeros(steps, dtype=float)
            r95 = np.zeros(steps, dtype=float)
            for k in active:
                mode_name = MODES_5[k]
                if self.family == "r4_5mode_baseline":
                    pk, vk = rollout_r4_baseline([origin_state], self.modes[mode_name], noise, plans_arg, steps)
                else:
                    pk, vk = rollout_action_sde([origin_state], mode_name, self.modes[mode_name], noise, plans_arg, steps)
                per_mode_paths[k] = pk[0]
                per_mode_vels[k] = vk[0]
                mean += belief[k] * pk[0].mean(axis=0)
                if mode_name in self.conformal.get("r90", {}):
                    r90 += belief[k] * np.asarray(self.conformal["r90"][mode_name], dtype=float)[:steps]
                    r95 += belief[k] * np.asarray(self.conformal["r95"][mode_name], dtype=float)[:steps]
                cnt = int(counts[k])
                if cnt > 0:
                    sampled_p.append(pk[0, cursor:cursor + cnt])
                    sampled_v.append(vk[0, cursor:cursor + cnt])
                    cursor += cnt
            paths = np.concatenate(sampled_p, axis=0)
            vels = np.concatenate(sampled_v, axis=0)

        q05 = np.quantile(paths, 0.05, axis=0)
        q95 = np.quantile(paths, 0.95, axis=0)

        # Compute predicted pedestrian-robot clearance over horizon if robot plan supplied
        clearance = None
        if robot_plan is not None and robot_plan.positions.shape[1] > 0:
            # paths: (M, H, 2), robot_plan.positions: (H, R, 2)
            diff = paths[:, :, None, :] - robot_plan.positions[None, :steps, :, :]
            gaps = np.linalg.norm(diff, axis=-1) - (PERSON_RADIUS + ROBOT_RADIUS)  # (M, H, R)
            min_gap_per_particle = gaps.min(axis=(1, 2))  # (M,)
            clearance = dict(
                expected_min_gap_m=float(min_gap_per_particle.mean()),
                p05_min_gap_m=float(np.quantile(min_gap_per_particle, 0.05)),
                violation_prob_02m=float(np.mean(min_gap_per_particle < 0.2)),
                violation_prob_00m=float(np.mean(min_gap_per_particle < 0.0)),
            )

        return dict(
            family=self.family,
            mode_belief=dict(zip(MODES_5, map(float, belief))),
            mean=mean,
            paths=paths,
            velocities=vels,
            q05=q05,
            q95=q95,
            conformal_r90=r90,
            conformal_r95=r95,
            clearance=clearance,
            robot_input="candidate_plan" if robot_plan is not None else "causal_arc_extrapolation",
        )

    def compare_candidate_actions(self, origin_state, mode_or_belief, candidate_plans,
                                  *, steps=20, particles=64, seed=0):
        """Compare multiple candidate RobotPlans from the identical origin using Common Random Numbers.

        Returns per-action forecasts, safety metrics, and pairwise counterfactual displacement
        differences Delta_p(A - B) with 90% CRN confidence intervals.
        """
        if not candidate_plans:
            raise ValueError("candidate_plans must be non-empty")
        shared_noise = np.random.default_rng(seed).normal(size=(steps, 1, particles, 2, 2))
        results = {}
        for name, plan in candidate_plans.items():
            results[name] = self.predict(
                origin_state, mode_or_belief, robot_plan=plan,
                steps=steps, particles=particles, noise=shared_noise,
            )

        names = list(candidate_plans.keys())
        pairwise = {}
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a, b = names[i], names[j]
                dp = results[a]["paths"] - results[b]["paths"]  # (M, H, 2)
                pairwise[f"{a}_minus_{b}"] = dict(
                    mean_delta=dp.mean(axis=0),
                    q05_delta=np.quantile(dp, 0.05, axis=0),
                    q95_delta=np.quantile(dp, 0.95, axis=0),
                    endpoint_norm_m=float(np.linalg.norm(dp[:, -1, :].mean(axis=0))),
                )
        return dict(actions=results, pairwise=pairwise)


def load_default_sde_predictor(path=None):
    """Load the project's default 5-mode 2nd-order SDE baseline (or an explicit model JSON)."""
    return ActionConditionalSDE.from_file(path)


def build_origin_state_from_kalman(
    p_xy,
    v_xy,
    turn_rate,
    *,
    other_xy,
    other_v,
    robot_xy,
    robot_yaw,
    robot_vel,
    bounds=WORLD_BOUNDS,
    fov=DEFAULT_FOV,
):
    """Build strictly causal AG-R1 origin state directly from Kalman tracker states.

    Avoids noisy 0.2 s finite-difference velocity/turn-rate amplification on real
    LiDAR tracks while preserving full multi-robot (24B peer beacon) and neighbor
    CPA interaction geometry.
    """
    p = np.asarray(p_xy, dtype=float).reshape(2)
    v = np.asarray(v_xy, dtype=float).reshape(2)
    v_norm = float(np.linalg.norm(v))
    # Suppress turn-rate continuation noise when pedestrian is slow/stationary
    ct = float(np.clip(turn_rate, -2.0, 2.0)) if v_norm >= 0.18 else 0.0
    body_now = math.atan2(v[1], v[0]) if v_norm >= 0.12 else 0.0

    r_pos = np.asarray(robot_xy, dtype=float).reshape(-1, 2)
    r_th = np.asarray(robot_yaw, dtype=float).reshape(-1)
    r_vel = np.asarray(robot_vel, dtype=float).reshape(-1, 2)
    n_r = len(r_pos)
    r_spd = np.linalg.norm(r_vel, axis=-1) if n_r > 0 else np.zeros((0,), dtype=float)
    r_omg = np.zeros((n_r,), dtype=float)

    # Pedestrian FOV visibility: when moving use 270 deg FOV around travel heading;
    # when nearly stationary (Tier-0 without body_yaw), treat robots within 8 m as visible.
    if n_r > 0:
        rel = r_pos - p[None, :]
        dist = np.linalg.norm(rel, axis=-1)
        in_range = np.isfinite(dist) & (dist <= float(fov[0]))
        if v_norm >= 0.18:
            ang = np.arctan2(rel[:, 1], rel[:, 0])
            diff = np.abs(np.arctan2(np.sin(ang - body_now), np.cos(ang - body_now)))
            seen = in_range & (diff <= 0.5 * math.radians(float(fov[1])))
        else:
            seen = in_range
        known = seen.copy()
    else:
        seen = np.zeros((0,), dtype=bool)
        known = np.zeros((0,), dtype=bool)

    other = np.asarray(other_xy, dtype=float).reshape(-1, 2)
    other_vel = np.asarray(other_v, dtype=float).reshape(-1, 2)
    if len(other):
        bad = ~np.all(np.isfinite(other), axis=-1)
        other = np.where(bad[:, None], np.nan, other)
        other_vel = np.where(np.isfinite(other_vel), other_vel, 0.0)

    b_arr = np.asarray(bounds if bounds is not None else (-1e4, 1e4, -1e4, 1e4), dtype=float)
    return dict(
        p=p.copy(),
        v=v.copy(),
        v_inst=v.copy(),
        u0=v.copy(),
        body=body_now,
        ct=ct,
        ct_short=ct,
        r=r_pos.copy(),
        theta=r_th.copy(),
        speed=r_spd,
        omega=r_omg,
        seen=seen,
        known=known,
        r_raw=r_pos.copy(),
        yaw_raw=r_th.copy(),
        other=other,
        other_v=other_vel,
        n=int(1 + len(other)),
        bounds=b_arr,
    )


class OnlineVectorizedSDE:
    """Fast batched 10 Hz AG-R1 wrapper for live real-sensor tracks + 24B peer beacons.

    Pre-stacks all visible tracked pedestrians once per tick and executes mode-mixture
    rollouts with shared CRN draws (typically < 5 ms for 16 pedestrians on CPU).
    """

    DEFAULT_AG_R1_PATH = (
        Path(__file__).resolve().parents[4]
        / "models/baseline/ag_r1_action_sde.json"
    )

    def __init__(
        self,
        sde: ActionConditionalSDE,
        *,
        world_bounds=WORLD_BOUNDS,
        steps: int = 20,
        particles: int = 1,
        deterministic: bool = True,
        mode_weight_cutoff: float = 0.02,
    ):
        self.sde = sde
        self.world_bounds = world_bounds
        self.steps = int(steps)
        self.particles = int(particles)
        self.deterministic = bool(deterministic)
        self.mode_weight_cutoff = float(mode_weight_cutoff)
        self._fixed_rng = np.random.default_rng(42)
        self._r90_mat = np.stack(
            [
                np.asarray(sde.conformal.get("r90", {}).get(m, np.full(self.steps, 0.6)), dtype=float)[: self.steps]
                for m in MODES_5
            ],
            axis=0,
        )  # (5, steps)

    @classmethod
    def from_file(cls, path=None, **kwargs) -> "OnlineVectorizedSDE":
        p = cls.DEFAULT_AG_R1_PATH if path is None else Path(path)
        return cls(ActionConditionalSDE.from_file(p), **kwargs)

    def _build_robot_plan_arrays(self, robot_xy, robot_yaw, robot_vel, ego_cmd_vw=None):
        """Vectorized (steps, R, 2) robot plan construction (no inner Python step loop)."""
        r_xy = np.asarray(robot_xy, dtype=float).reshape(-1, 2)
        r_yaw = np.asarray(robot_yaw, dtype=float).reshape(-1)
        r_vel = np.asarray(robot_vel, dtype=float).reshape(-1, 2)
        n_r = len(r_xy)
        if n_r == 0:
            return None, None, None
        spd = np.linalg.norm(r_vel, axis=-1)
        omg = np.zeros((n_r,), dtype=float)
        if ego_cmd_vw is not None:
            spd[0] = float(ego_cmd_vw[0])
            omg[0] = float(ego_cmd_vw[1])
        ts = np.arange(self.steps, dtype=float)[:, None] * DT  # (H, 1)
        th0 = r_yaw[None, :]  # (1, R)
        yaw = th0 + omg[None, :] * ts  # (H, R)
        small = np.abs(omg) < 1e-6  # (R,)
        # Straight motion
        dx_s = (spd[None, :] * ts) * np.cos(th0)
        dy_s = (spd[None, :] * ts) * np.sin(th0)
        # Circular arc motion
        inv_w = np.where(small, 0.0, 1.0 / np.where(small, 1.0, omg))[None, :]
        rad = spd[None, :] * inv_w
        dx_a = rad * (np.sin(yaw) - np.sin(th0))
        dy_a = rad * (np.cos(th0) - np.cos(yaw))
        pos = np.empty((self.steps, n_r, 2), dtype=float)
        pos[:, :, 0] = r_xy[None, :, 0] + np.where(small[None, :], dx_s, dx_a)
        pos[:, :, 1] = r_xy[None, :, 1] + np.where(small[None, :], dy_s, dy_a)
        vel = np.empty((self.steps, n_r, 2), dtype=float)
        vel[:, :, 0] = spd[None, :] * np.cos(yaw)
        vel[:, :, 1] = spd[None, :] * np.sin(yaw)
        return pos, yaw, vel

    def _rollout_all_modes_fast(
        self,
        all_xy: np.ndarray,
        all_vel: np.ndarray,
        all_turn: np.ndarray,
        weights: np.ndarray,
        robot_xy: np.ndarray,
        robot_yaw: np.ndarray,
        robot_vel: np.ndarray,
        ego_cmd_vw: tuple[float, float] | None,
    ) -> np.ndarray:
        """Fused single-loop vectorized rollout over all (N_people, active_modes) in < 10 ms.

        Mathematically identical to deterministic `rollout_action_sde` per mode, eliminating
        per-mode Python loop & duplicate neighbor/robot array overhead.
        """
        n_p = len(all_xy)
        active_modes = [k for k in range(5) if float(weights[:, k].max()) >= self.mode_weight_cutoff]
        if not active_modes:
            active_modes = [0]
        n_k = len(active_modes)
        B = n_p * n_k  # flat batch index: b = m_idx * n_p + p_idx

        # Precompute shared robot plan trajectories (H, R, 2)
        r_plan_pos, r_plan_yaw, r_plan_vel = self._build_robot_plan_arrays(
            robot_xy, robot_yaw, robot_vel, ego_cmd_vw=ego_cmd_vw
        )
        n_r = len(robot_xy)
        # Precompute per-person visibility (N, R)
        v_norm = np.linalg.norm(all_vel, axis=-1)
        body_now = np.where(v_norm >= 0.12, np.arctan2(all_vel[:, 1], all_vel[:, 0]), 0.0)
        if n_r > 0:
            rel0 = robot_xy[None, :, :] - all_xy[:, None, :]
            dist0 = np.linalg.norm(rel0, axis=-1)
            in_r0 = np.isfinite(dist0) & (dist0 <= float(DEFAULT_FOV[0]))
            ang0 = np.arctan2(rel0[..., 1], rel0[..., 0])
            adiff = np.abs(np.arctan2(np.sin(ang0 - body_now[:, None]), np.cos(ang0 - body_now[:, None])))
            seen0 = np.where((v_norm >= 0.18)[:, None], in_r0 & (adiff <= 0.5 * math.radians(float(DEFAULT_FOV[1]))), in_r0)
            r_spd0 = np.linalg.norm(robot_vel, axis=-1)
        else:
            seen0 = np.zeros((n_p, 0), dtype=bool)
            r_spd0 = np.zeros((0,), dtype=float)

        # Build tiled (B, ...) arrays
        p0 = np.tile(all_xy, (n_k, 1))
        v0 = np.tile(all_vel, (n_k, 1))
        ct0 = np.tile(np.where(v_norm >= 0.18, np.clip(all_turn, -2.0, 2.0), 0.0), n_k)
        seen_b = np.tile(seen0, (n_k, 1))
        any_rob = np.any(seen_b, axis=-1)
        b_arr = np.asarray(self.world_bounds if self.world_bounds is not None else (-1e4, 1e4, -1e4, 1e4), dtype=float)
        bounds_b = np.broadcast_to(b_arr, (B, 4))

        # Mode parameter vectors aligned to B
        m_ids = np.repeat(np.asarray(active_modes, dtype=int), n_p)
        p_dicts = [self.sde.modes[MODES_5[k]] for k in active_modes]
        lam_v = np.repeat([max(0.05, float(d["lam"])) for d in p_dicts], n_p)
        beta_v = np.repeat([float(d["beta_v"]) for d in p_dicts], n_p)
        tg_v = np.repeat([float(d["turn_gain"]) for d in p_dicts], n_p)
        tt_v = np.repeat([max(0.08, float(d["turn_tau"])) for d in p_dicts], n_p)
        gm_v = np.repeat([float(d["g_main"]) for d in p_dicts], n_p)
        dr_v = np.repeat([float(d["d_ref"]) for d in p_dicts], n_p)
        ks_v = np.repeat([float(d["k_slow"]) for d in p_dicts], n_p)
        acpar_v = np.repeat([float(d["a_cpa_r"]) for d in p_dicts], n_p)
        acpah_v = np.repeat([float(d["a_cpa_h"]) for d in p_dicts], n_p)
        abody_v = np.repeat([float(d["a_body"]) for d in p_dicts], n_p)
        ahum_v = np.repeat([float(d["a_human"]) for d in p_dicts], n_p)
        awall_v = np.repeat([float(d["a_wall"]) for d in p_dicts], n_p)
        psi1_v = np.repeat([ou_step_coeffs(max(0.05, float(d["lam"])), DT)[0] for d in p_dicts], n_p)
        psi2_v = np.repeat([ou_step_coeffs(max(0.05, float(d["lam"])), DT)[1] for d in p_dicts], n_p)

        # Precompute attention weights (B, R) & Threatening yield gate (B,)
        if n_r > 0:
            is_thr = m_ids == 4
            th_dir = direction(robot_yaw)
            t_pt = np.broadcast_to(robot_xy[None, :, :], (B, n_r, 2)).copy()
            if np.any(is_thr):
                off = dr_v[is_thr, None] + 1.0 * r_spd0[None, :]
                t_pt[is_thr] = robot_xy[None, :, :] + off[..., None] * th_dir[None, :, :]
            dt_vec = t_pt - p0[:, None, :]
            dt_d = np.linalg.norm(dt_vec, axis=-1)
            dr_vec = robot_xy[None, :, :] - p0[:, None, :]
            dr_d = np.linalg.norm(dr_vec, axis=-1)
            v0_n = np.linalg.norm(v0, axis=-1)
            v0_hat = v0 / np.maximum(v0_n[:, None], 1e-9)
            cos_v = np.where((v0_n >= 0.1)[:, None], np.sum(v0_hat[:, None, :] * dt_vec, axis=-1) / np.maximum(dt_d, 1e-9), 0.0)
            b_hat = direction(np.tile(body_now, n_k))
            cos_b = np.sum(b_hat[:, None, :] * dr_vec, axis=-1) / np.maximum(dr_d, 1e-9)
            logits = np.where(seen_b, -dr_d / 2.5 + 1.8 * cos_v + 1.2 * cos_b, -1e9)
            ex = np.where(seen_b, np.exp(np.clip(logits - logits.max(axis=-1, keepdims=True), -40.0, 0.0)), 0.0)
            attn = ex / np.maximum(ex.sum(axis=-1, keepdims=True), 1e-12)

            origin_gate = np.ones(B, dtype=float)
            if np.any(is_thr):
                to_f0 = np.sum(attn[is_thr, :, None] * dt_vec[is_thr], axis=1)
                df0 = np.linalg.norm(to_f0, axis=-1)
                vt_n = v0_n[is_thr]
                cos_f0 = np.sum(v0[is_thr] * to_f0, axis=-1) / np.maximum(vt_n * df0, 1e-6)
                y_cue = (vt_n > 0.25) & (df0 > 0.5) & (cos_f0 < -0.15)
                origin_gate[is_thr] = np.where(y_cue, np.clip(ks_v[is_thr], 0.15, 1.0), 1.0)
        else:
            attn = np.zeros((B, 0), dtype=float)
            origin_gate = np.ones(B, dtype=float)

        # Neighbor tensor: each person sees the other (n_p - 1) people
        has_nh = n_p > 1
        if has_nh:
            nh_idx = np.array([[j for j in range(n_p) if j != i] for i in range(n_p)], dtype=int)
            nh_p0 = np.tile(all_xy[nh_idx], (n_k, 1, 1))     # (B, n_p-1, 2)
            nh_v0 = np.tile(all_vel[nh_idx], (n_k, 1, 1))
        else:
            nh_p0 = np.empty((B, 0, 2), dtype=float)
            nh_v0 = np.empty((B, 0, 2), dtype=float)
        sqrt_n = math.sqrt(max(1.0, float(n_p)))

        v0_spd = np.linalg.norm(v0, axis=-1)
        v0_ang = np.arctan2(v0[:, 1], v0[:, 0])
        m_pass = m_ids == 0
        m_sur = m_ids == 1
        m_cur = m_ids == 2
        m_sca = m_ids == 3
        m_thr = m_ids == 4
        normals = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])

        def _norm2(arr):
            return np.sqrt(arr[..., 0] * arr[..., 0] + arr[..., 1] * arr[..., 1])

        pos = p0.copy()
        vel = _clip_vec(v0.copy(), 1.6)
        paths = np.empty((n_k, n_p, self.steps, 2), dtype=float)
        idx_B = np.arange(B)
        # Precompute static neighbor trajectory offsets over all steps? Even simpler: pre-scale nh_v0 * DT
        nh_p = nh_p0.copy() if has_nh else None
        nh_dv = nh_v0 * DT if has_nh else None
        r_plan_dir = direction(r_plan_yaw) if n_r > 0 else None
        r_plan_spd = _norm2(r_plan_vel) if n_r > 0 else None

        for k in range(self.steps):
            t_s = k * DT
            # Velocity continuation
            d_ang = np.where(v0_spd >= 0.1, tg_v * ct0 * tt_v * (1.0 - np.exp(-t_s / tt_v)), 0.0)
            ang_c = v0_ang + d_ang
            v_cont = np.empty((B, 2), dtype=float)
            v_cont[:, 0] = v0_spd * np.cos(ang_c)
            v_cont[:, 1] = v0_spd * np.sin(ang_c)

            v_star = np.zeros((B, 2), dtype=float)
            if n_r > 0:
                rp = r_plan_pos[k]
                rv = r_plan_vel[k]
                rs = r_plan_spd[k]
                rdir = r_plan_dir[k]
                dr = pos[:, None, :] - rp[None, :, :]
                dist_r = _norm2(dr)
                inv_dr = 1.0 / np.maximum(dist_r, 1e-9)
                away_r = dr * inv_dr[..., None]
                gap_r = dist_r - (PERSON_RADIUS + ROBOT_RADIUS)
            else:
                rp = rv = dr = away_r = dist_r = gap_r = rs = rdir = None

            if np.any(m_pass):
                idx = m_pass
                slow = np.ones(int(idx.sum()), dtype=float)
                if n_r > 0:
                    cl = (dr[idx, :, 0] * (rv[None, :, 0] - vel[idx, None, 0]) + dr[idx, :, 1] * (rv[None, :, 1] - vel[idx, None, 1])) / np.maximum(dist_r[idx], 0.1)
                    tg = np.clip(cl / 0.45, 0.0, 1.0) * np.clip((4.0 - dist_r[idx]) / 2.2, 0.0, 1.0) * seen_b[idx]
                    slow = np.clip(1.0 - ks_v[idx] * tg.max(axis=-1), 0.25, 1.0)
                v_star[idx] = (beta_v[idx] * slow)[:, None] * v_cont[idx]

            if np.any(m_sur):
                idx = m_sur
                has_c = np.any(seen_b[idx] & (dist_r[idx] < 8.0), axis=-1) if n_r > 0 else np.zeros(int(idx.sum()), dtype=bool)
                v_star[idx] = np.where(has_c[:, None], beta_v[idx, None] * v0[idx], 0.92 * v_cont[idx])

            if np.any(m_cur):
                idx = m_cur
                v_rob = np.zeros((int(idx.sum()), 2), dtype=float)
                if n_r > 0:
                    spd_d = np.clip(gm_v[idx, None] * (gap_r[idx] - dr_v[idx, None]), -0.35, ks_v[idx, None])
                    v_rob = np.sum((attn[idx] * spd_d)[..., None] * (-away_r[idx]), axis=1)
                v_star[idx] = np.where(any_rob[idx, None], v_rob + beta_v[idx, None] * v_cont[idx], 0.95 * v_cont[idx])

            if np.any(m_sca):
                idx = m_sca
                v_esc = np.zeros((int(idx.sum()), 2), dtype=float)
                if n_r > 0:
                    defi = np.maximum(0.0, dr_v[idx, None] - gap_r[idx])
                    wt = np.exp(-0.5 * (np.maximum(0.0, gap_r[idx]) / 2.8) ** 2) * (defi > 0.0) * seen_b[idx]
                    agg = np.sum(wt[..., None] * away_r[idx], axis=1)
                    an = _norm2(agg)[:, None]
                    mspd = np.max(np.clip(gm_v[idx, None] * defi, 0.0, ks_v[idx, None]) * seen_b[idx], axis=-1)
                    v_esc = np.where(an > 1e-6, mspd[:, None] * (agg / np.maximum(an, 1e-9)), 0.0)
                v_star[idx] = np.where(any_rob[idx, None], v_esc + beta_v[idx, None] * v_cont[idx], 0.90 * v_cont[idx])

            if np.any(m_thr):
                idx = m_thr
                v_thr = np.zeros((int(idx.sum()), 2), dtype=float)
                if n_r > 0:
                    off = dr_v[idx, None] + 1.0 * rs[None, :]
                    qf = rp[None, :, :] + off[..., None] * rdir[None, :, :]
                    tof = qf - pos[idx, None, :]
                    df = _norm2(tof)
                    uf = tof / np.maximum(df[..., None], 1e-9)
                    v_ch = np.sum((attn[idx] * (gm_v[idx, None] * np.tanh(df / 0.75)))[..., None] * uf, axis=1)
                    v_ff = np.sum((attn[idx] * np.exp(-0.5 * (df / 1.2) ** 2))[..., None] * rv[None, :, :], axis=1)
                    v_fr = _clip_vec(v_ch + 0.35 * v_ff, 1.35)
                    gg = origin_gate[idx, None]
                    v_thr = gg * v_fr + (1.0 - gg) * v_cont[idx]
                v_star[idx] = np.where(any_rob[idx, None], v_thr + beta_v[idx, None] * v_cont[idx], 0.92 * v_cont[idx])

            v_star = _clip_vec(v_star, 1.55)

            a_env = np.zeros((B, 2), dtype=float)
            if n_r > 0:
                body_r = np.sum((np.exp(np.clip((0.15 - gap_r) / 0.22, -30.0, 3.0)) * seen_b)[..., None] * away_r, axis=1)
                rv_rel = vel[:, None, :] - rv[None, :, :]
                v2 = rv_rel[..., 0] * rv_rel[..., 0] + rv_rel[..., 1] * rv_rel[..., 1]
                dot = dr[..., 0] * rv_rel[..., 0] + dr[..., 1] * rv_rel[..., 1]
                tcpa = np.clip(-dot / np.maximum(v2, 1e-6), 0.0, 1.6)
                cl = (dot < -1e-4) & seen_b
                rcpa = dr + tcpa[..., None] * rv_rel
                dcpa = _norm2(rcpa)
                rvn = np.sqrt(np.maximum(v2, 1e-18))
                dc_x = np.where(dcpa > 0.05, rcpa[..., 0] / np.maximum(dcpa, 1e-9), rv_rel[..., 1] / rvn)
                dc_y = np.where(dcpa > 0.05, rcpa[..., 1] / np.maximum(dcpa, 1e-9), -rv_rel[..., 0] / rvn)
                wc = np.exp(-0.5 * (np.maximum(0.0, dcpa - 0.75) / 0.95) ** 2 - tcpa / 0.9) * np.clip(-dot / np.maximum(dist_r, 0.2), 0.0, 2.0) * cl
                a_env[:, 0] += abody_v * body_r[:, 0] + acpar_v * np.sum(wc * dc_x, axis=1)
                a_env[:, 1] += abody_v * body_r[:, 1] + acpar_v * np.sum(wc * dc_y, axis=1)

            if has_nh:
                dh = pos[:, None, :] - nh_p
                dist_h = _norm2(dh)
                inv_dh = 1.0 / np.maximum(dist_h, 1e-9)
                hw_rep = np.exp(np.clip(-(dist_h - 0.80) / 0.55, -30.0, 3.0)) * inv_dh
                hum_x = np.sum(hw_rep * dh[..., 0], axis=1) / sqrt_n
                hum_y = np.sum(hw_rep * dh[..., 1], axis=1) / sqrt_n
                hv_rel = vel[:, None, :] - nh_v0
                hv2 = hv_rel[..., 0] * hv_rel[..., 0] + hv_rel[..., 1] * hv_rel[..., 1]
                hdot = dh[..., 0] * hv_rel[..., 0] + dh[..., 1] * hv_rel[..., 1]
                htcpa = np.clip(-hdot / np.maximum(hv2, 1e-6), 0.0, 1.4)
                hcl = hdot < -1e-4
                hrcpa_x = dh[..., 0] + htcpa * hv_rel[..., 0]
                hrcpa_y = dh[..., 1] + htcpa * hv_rel[..., 1]
                hdcpa = np.sqrt(hrcpa_x * hrcpa_x + hrcpa_y * hrcpa_y)
                hrvn = np.sqrt(np.maximum(hv2, 1e-18))
                hdc_x = np.where(hdcpa > 0.05, hrcpa_x / np.maximum(hdcpa, 1e-9), hv_rel[..., 1] / hrvn)
                hdc_y = np.where(hdcpa > 0.05, hrcpa_y / np.maximum(hdcpa, 1e-9), -hv_rel[..., 0] / hrvn)
                hwc = np.exp(-0.5 * (np.maximum(0.0, hdcpa - 0.80) / 0.80) ** 2 - htcpa / 0.8) * np.clip(-hdot / np.maximum(dist_h, 0.2), 0.0, 2.0) * hcl
                a_env[:, 0] += ahum_v * hum_x + acpah_v * np.sum(hwc * hdc_x, axis=1)
                a_env[:, 1] += ahum_v * hum_y + acpah_v * np.sum(hwc * hdc_y, axis=1)
                nh_p += nh_dv

            ds_w = np.empty((B, 4), dtype=float)
            ds_w[:, 0] = pos[:, 0] - b_arr[0]
            ds_w[:, 1] = b_arr[1] - pos[:, 0]
            ds_w[:, 2] = pos[:, 1] - b_arr[2]
            ds_w[:, 3] = b_arr[3] - pos[:, 1]
            near_w = np.argmin(ds_w, axis=1)
            d_wall = ds_w[idx_B, near_w]
            w_mag = awall_v * np.exp(np.clip(-(d_wall - PERSON_RADIUS) / 0.35, -30.0, 4.0))
            a_env[:, 0] += w_mag * normals[near_w, 0]
            a_env[:, 1] += w_mag * normals[near_w, 1]

            acc = _clip_vec(lam_v[:, None] * (v_star - vel) + a_env, 3.0)
            pos[:, 0] = np.clip(pos[:, 0] + DT * vel[:, 0] + psi2_v * acc[:, 0], b_arr[0] + PERSON_RADIUS, b_arr[1] - PERSON_RADIUS)
            pos[:, 1] = np.clip(pos[:, 1] + DT * vel[:, 1] + psi2_v * acc[:, 1], b_arr[2] + PERSON_RADIUS, b_arr[3] - PERSON_RADIUS)
            vel = _clip_vec(vel + psi1_v[:, None] * acc, 1.6)
            paths[:, :, k, :] = pos.reshape(n_k, n_p, 2)

        # Posterior-weighted mixture mean across active modes -> (n_p, steps, 2)
        w_act = weights[:, active_modes].T[:, :, None, None]  # (n_k, n_p, 1, 1)
        w_norm = np.maximum(w_act.sum(axis=0, keepdims=True), 1e-12)
        return np.sum((w_act / w_norm) * paths, axis=0)

    def predict_tracks(
        self,
        confirmed_tracks: dict,
        mode_probs: dict[int, list[float]],
        robot_xy: np.ndarray,
        robot_yaw: np.ndarray,
        robot_vel: np.ndarray,
        *,
        ego_cmd_vw: tuple[float, float] | None = None,
    ) -> dict[int, dict]:
        """Batch-rollout all confirmed tracks with posterior mixture weights & 2D Conformal r90."""
        tids = sorted(confirmed_tracks.keys())
        n_p = len(tids)
        if n_p == 0:
            return {}

        all_xy = np.asarray([confirmed_tracks[tid].xy for tid in tids], dtype=float)
        all_vel = np.asarray([confirmed_tracks[tid].vel for tid in tids], dtype=float)
        all_turn = np.asarray([confirmed_tracks[tid].turn_rate for tid in tids], dtype=float)
        all_std = np.asarray([confirmed_tracks[tid].pos_std for tid in tids], dtype=float)

        weights = np.zeros((n_p, 5), dtype=float)
        for idx, tid in enumerate(tids):
            q = mode_probs.get(tid)
            if q is not None and len(q) == 5 and np.all(np.isfinite(q)) and float(np.sum(q)) > 0:
                q_arr = np.clip(np.asarray(q, dtype=float), 0.0, None)
                weights[idx] = q_arr / float(q_arr.sum())
            else:
                weights[idx, 0] = 1.0

        r_xy = np.asarray(robot_xy, dtype=float).reshape(-1, 2)
        r_yaw = np.asarray(robot_yaw, dtype=float).reshape(-1)
        r_vel = np.asarray(robot_vel, dtype=float).reshape(-1, 2)

        if self.deterministic:
            mean_all = self._rollout_all_modes_fast(
                all_xy, all_vel, all_turn, weights, r_xy, r_yaw, r_vel, ego_cmd_vw
            )
        else:
            states = []
            for idx, tid in enumerate(tids):
                tr = confirmed_tracks[tid]
                states.append(
                    build_origin_state_from_kalman(
                        tr.xy, tr.vel, tr.turn_rate,
                        other_xy=np.delete(all_xy, idx, axis=0),
                        other_v=np.delete(all_vel, idx, axis=0),
                        robot_xy=r_xy, robot_yaw=r_yaw, robot_vel=r_vel,
                        bounds=self.world_bounds,
                    )
                )
            pre_b = stack_states(states)
            rp, ry, rv = self._build_robot_plan_arrays(r_xy, r_yaw, r_vel, ego_cmd_vw=ego_cmd_vw)
            pre_plan = (
                stack_robot_plans([RobotPlan(rp, ry, rv)] * n_p, pre_b["r"].shape[1], self.steps)
                if rp is not None
                else None
            )
            noise = np.random.default_rng(42).normal(size=(self.steps, n_p, self.particles, 2, 2))
            mean_all = np.zeros((n_p, self.steps, 2), dtype=float)
            for k, mode_name in enumerate(MODES_5):
                if float(weights[:, k].max()) < self.mode_weight_cutoff:
                    continue
                paths_k, _ = rollout_action_sde(
                    states, mode_name, self.sde.modes[mode_name],
                    noise=noise, steps=self.steps, deterministic=False,
                    _prestacked_b=pre_b, _prestacked_plan=pre_plan,
                )
                mean_all += weights[:, k, None, None] * paths_k.mean(axis=1)

        # Posterior-weighted 2D Conformal r90 inflated in quadrature by sensor tracking std
        base_r90 = weights @ self._r90_mat  # (n_p, steps)
        inflated_r90 = np.hypot(base_r90, 1.65 * all_std[:, None])

        out: dict[int, dict] = {}
        for idx, tid in enumerate(tids):
            out[tid] = dict(
                mean_xy=np.round(mean_all[idx], 4).tolist(),
                r90=np.round(inflated_r90[idx], 4).tolist(),
            )
        return out
