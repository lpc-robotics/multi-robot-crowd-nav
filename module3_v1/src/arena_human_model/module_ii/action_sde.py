"""Action-conditional 5-mode 2nd-order OU-SDE predictor with M2-Stage2 4D Batch Tensor Kernel.

Supports:
1. Exact numerical alignment (< 1e-13) with frozen AG-R1 (`ag_r1_action_sde.json`).
2. M2-Stage2 4D vectorized batch tensor kernel `(K_actions, 5_modes, N_peds, M_particles)`
   with zero Python loops over actions or modes (< 15 ms for 16-32 candidate actions,
   pure NumPy / C-contiguous arrays with zero PyTorch dependency for Jetson Orin NX / Nano).
3. M2-Stage2 `Scared` dynamic approaching long-tail potential (Eq. 39c-V2, `g_tail`, `sigma_sca`),
   strictly backward-compatible (`g_tail=0.0` in frozen AG-R1).
4. Optional two-stage deterministic-screen -> stochastic-CRN-refine pipeline for 4 GB Jetson Nano.
"""
from __future__ import annotations

from dataclasses import dataclass
import ctypes as C
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from .. import MODES_5, to_mode_5
from . import MODEL_DIR

_CPP_SDE_LIB = None


def _get_cpp_sde_kernel():
    global _CPP_SDE_LIB
    if _CPP_SDE_LIB is not None:
        return _CPP_SDE_LIB
    kernel = os.environ.get("ARENA_M3_KERNEL")
    candidates = [Path(kernel)] if kernel else []
    for cand in candidates:
        if cand.is_file():
            lib = C.CDLL(str(cand))
            if lib.sde_batch_kernel_version() == 2:
                lib.rollout_sde_batch_f64.argtypes = [
                    C.c_int, C.c_int, C.c_int, C.c_int, C.c_int, C.c_int, C.c_int, C.c_int,
                    C.c_void_p, C.c_void_p,
                    C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p,
                    C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p,
                    C.c_void_p, C.c_void_p, C.c_void_p,
                    C.c_void_p, C.c_void_p, C.c_void_p,
                ]
                lib.rollout_sde_batch_f64.restype = C.c_int
                _CPP_SDE_LIB = lib
                return _CPP_SDE_LIB
    _CPP_SDE_LIB = False
    return _CPP_SDE_LIB

DT = 0.1
SLOPE = (np.arange(6) - 2.5) / 1.75
DEFAULT_FOV = (8.0, 270.0, 0.0, 0.5)
WORLD_BOUNDS = (0.0, 30.0, 0.0, 23.0)
PERSON_RADIUS = 0.4
ROBOT_RADIUS = 0.35


def direction(theta):
    return np.stack([np.cos(theta), np.sin(theta)], axis=-1)


def arc(position, theta, speed, omega, seconds):
    half = 0.5 * omega * seconds
    return position + (speed * seconds * np.sinc(half / np.pi))[..., None] * direction(theta + half)


def visible(p, body, r, fov):
    delta = r - p[..., None, :]
    angle = np.arctan2(delta[..., 1], delta[..., 0]) - body[..., None]
    angle = np.abs(np.degrees(np.arctan2(np.sin(angle), np.cos(angle))))
    return (np.linalg.norm(delta, axis=-1) < fov[0]) & ((angle < fov[1] / 2.0) | (fov[1] >= 360.0))


def crn_noise(tag, steps=20, n_peds=1, particles=64):
    """Deterministic Common Random Numbers (CRN) tensor (steps, n_peds, particles, 2, 2)."""
    seed = int.from_bytes(hashlib.sha256(str(tag).encode()).digest()[:8], "little")
    return np.random.default_rng(seed).normal(size=(steps, n_peds, particles, 2, 2))


@dataclass(frozen=True)
class RobotPlan:
    """Candidate multi-robot future trajectory over H left endpoints (step DT=0.1s).

    positions:     (H, R, 2) finite world coordinates at t + k*DT, k=0..H-1.
    yaws:          (H, R)    robot heading radians at t + k*DT.
    velocities:    (H, R, 2) world velocity vectors (m/s).
    end_positions: optional (R, 2) positions at t + H*DT for final clearance.
    """
    positions: np.ndarray
    yaws: np.ndarray
    velocities: np.ndarray
    end_positions: np.ndarray | None = None

    @classmethod
    def from_trajectory(cls, positions, yaws, velocities=None, dt=DT, *, end_positions=None):
        if not math.isclose(dt, DT):
            raise ValueError("Robot plans must use the model's 0.1 s step")
        pos = np.asarray(positions, dtype=float)
        yaw = np.asarray(yaws, dtype=float)
        if pos.ndim != 3 or not len(pos) or pos.shape[-1] != 2 or yaw.shape != pos.shape[:2]:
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
        if end_positions is not None:
            end_positions = np.asarray(end_positions, dtype=float)
            if end_positions.shape != pos.shape[1:] or not np.all(np.isfinite(end_positions)):
                raise ValueError("Invalid robot positions at the end of the plan")
        return cls(positions=pos, yaws=yaw, velocities=vel, end_positions=end_positions)

    @classmethod
    def from_arc_controls(cls, start_positions, start_yaws, speeds, omegas, steps=20, dt=DT):
        """Vectorized construction of a candidate plan from constant-(v, omega) controls."""
        r0 = np.asarray(start_positions, dtype=float)
        th0 = np.asarray(start_yaws, dtype=float)
        spd = np.asarray(speeds, dtype=float)
        omg = np.asarray(omegas, dtype=float)
        if r0.ndim != 2 or r0.shape[-1] != 2:
            raise ValueError("start_positions must be (R, 2)")
        t_vec = (np.arange(steps, dtype=float) * dt)[:, None]  # (steps, 1)
        pos = arc(r0[None, :, :], th0[None, :], spd[None, :], omg[None, :], t_vec)
        yaw = th0[None, :] + omg[None, :] * t_vec
        vel = spd[None, :, None] * direction(yaw)
        end = arc(r0, th0, spd, omg, steps * dt)
        return cls(positions=pos, yaws=yaw, velocities=vel, end_positions=end)

    @classmethod
    def from_control_sequence(cls, start_positions, start_yaws, controls_vw, dt=DT):
        """Construct plan from time-varying control sequence controls_vw of shape (H, R, 2)."""
        r0 = np.asarray(start_positions, dtype=float)
        th0 = np.asarray(start_yaws, dtype=float)
        u = np.asarray(controls_vw, dtype=float)
        if u.ndim != 3 or u.shape[1] != len(r0) or u.shape[2] != 2:
            raise ValueError(f"controls_vw must be (H, R, 2), got {u.shape}")
        steps, n_r, _ = u.shape
        pos = np.empty((steps, n_r, 2), dtype=float)
        yaw = np.empty((steps, n_r), dtype=float)
        vel = np.empty((steps, n_r, 2), dtype=float)
        cur_p = r0.copy()
        cur_th = th0.copy()
        for k in range(steps):
            pos[k] = cur_p
            yaw[k] = cur_th
            v_k = u[k, :, 0]
            w_k = u[k, :, 1]
            vel[k] = v_k[:, None] * direction(cur_th)
            cur_p = arc(cur_p, cur_th, v_k, w_k, dt)
            cur_th = cur_th + w_k * dt
        return cls(positions=pos, yaws=yaw, velocities=vel, end_positions=cur_p)

    def right_endpoints(self, steps):
        """Robot positions at the pedestrian forecast ticks 1..steps, if supplied."""
        if len(self.positions) > steps:
            return self.positions[1:steps + 1]
        if len(self.positions) == steps and self.end_positions is not None:
            return np.concatenate((self.positions[1:], self.end_positions[None]), axis=0)
        return None


def build_origin_state(obs_prefix, fov=DEFAULT_FOV, person=0, bounds=WORLD_BOUNDS, _precomputed=None):
    """Build strictly causal origin state from observations at ticks <= t."""
    p = np.asarray(obs_prefix["P"], dtype=float)
    r_all = np.asarray(obs_prefix["R"], dtype=float)
    yaw_all = np.asarray(obs_prefix["yaw"], dtype=float)
    n_t = len(p)
    if n_t < 9:
        raise ValueError("at least 0.8s (9 frames at 10 Hz) of history required")
    if not np.all(np.isfinite(p[-9:, person])):
        raise ValueError("focal pedestrian must have finite 0.8s trailing history")

    speeds = _precomputed["speeds"] if _precomputed is not None else np.einsum("t,tjd->jd", SLOPE, p[-6:])
    u0 = SLOPE @ p[-9:-3, person]
    v = speeds[person].copy()
    v_inst = (p[-1, person] - p[-3, person]) / 0.2
    v_prev = (p[-3, person] - p[-5, person]) / 0.2
    v_norm = math.hypot(float(v[0]), float(v[1]))
    u0_norm = math.hypot(float(u0[0]), float(u0[1]))

    if min(u0_norm, v_norm) >= 0.1:
        cross = float(u0[0] * v[1] - u0[1] * v[0])
        ct = math.atan2(cross, float(u0[0] * v[0] + u0[1] * v[1])) / 0.3
    else:
        ct = 0.0
    vp_norm = math.hypot(float(v_prev[0]), float(v_prev[1]))
    vi_norm = math.hypot(float(v_inst[0]), float(v_inst[1]))
    if min(vp_norm, vi_norm) >= 0.1:
        cross_s = float(v_prev[0] * v_inst[1] - v_prev[1] * v_inst[0])
        ct_short = math.atan2(cross_s, float(v_prev[0] * v_inst[0] + v_prev[1] * v_inst[1])) / 0.2
    else:
        ct_short = ct

    if "body" in obs_prefix and np.isfinite(obs_prefix["body"][-1, person]):
        body_hist = np.asarray(obs_prefix["body"], dtype=float)
        body_now = float(body_hist[-1, person])
    else:
        body_hist = np.full(p.shape[:2], np.nan)
        heading_fallback = math.atan2(float(v[1]), float(v[0])) if v_norm >= 0.05 else 0.0
        body_hist[:, person] = heading_fallback
        body_now = heading_fallback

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
    last_idx = len(r_win) - 1
    for j in range(n_r):
        if seen_win[last_idx, j]:
            k = last_idx
        else:
            avail = np.flatnonzero(seen_win[:, j])
            if not len(avail):
                continue
            k = int(avail[-1])
        age = (last_idx - k) * DT
        if age > fov[3] + 1e-9:
            continue
        th = float(yaw_win[k, j])
        if k > 0 and seen_win[k - 1, j]:
            delta_th = th - float(yaw_win[k - 1, j])
            r_omega[j] = math.atan2(math.sin(delta_th), math.cos(delta_th)) / DT
            dx_r = float(r_win[k, j, 0] - r_win[k - 1, j, 0])
            dy_r = float(r_win[k, j, 1] - r_win[k - 1, j, 1])
            r_speed[j] = math.hypot(dx_r, dy_r) / DT
        if age == 0.0:
            r_pos[j] = r_win[k, j]
            r_theta[j] = th
        else:
            r_pos[j] = arc(r_win[k, j], th, r_speed[j], r_omega[j], age)
            r_theta[j] = th + r_omega[j] * age
        r_known[j] = True

    if _precomputed is not None:
        r_speed_raw = _precomputed["r_speed_raw"].copy()
        r_omega_raw = _precomputed["r_omega_raw"].copy()
    else:
        r_speed_raw = np.zeros((n_r,), dtype=float)
        r_omega_raw = np.zeros((n_r,), dtype=float)
        if len(r_win) >= 2:
            dth_raw = yaw_win[-1] - yaw_win[-2]
            r_omega_raw = np.where(np.isfinite(dth_raw), np.arctan2(np.sin(dth_raw), np.cos(dth_raw)) / DT, 0.0)
            dr_raw = r_win[-1] - r_win[-2]
            r_speed_raw = np.where(np.all(np.isfinite(dr_raw), axis=-1), np.linalg.norm(dr_raw, axis=-1) / DT, 0.0)

    other = np.delete(p[-1], person, axis=0)
    other_v = np.delete(speeds, person, axis=0)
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
        speed_raw=r_speed_raw,
        omega_raw=r_omega_raw,
        other=other,
        other_v=other_v,
        n=int(p.shape[1]),
        bounds=np.asarray(bounds, dtype=float),
    )


def build_all_origin_states(obs_prefix, fov=DEFAULT_FOV, bounds=WORLD_BOUNDS):
    """Build origin states for all pedestrians with finite 9-frame trailing history."""
    p = np.asarray(obs_prefix["P"], dtype=float)
    if len(p) < 9:
        return [], []
    valid_indices = [
        idx for idx in range(p.shape[1])
        if np.all(np.isfinite(p[-9:, idx]))
    ]
    if not valid_indices:
        return [], []
    r_all = np.asarray(obs_prefix["R"], dtype=float)
    yaw_all = np.asarray(obs_prefix["yaw"], dtype=float)
    speeds = np.einsum("t,tjd->jd", SLOPE, p[-6:])
    n_r = r_all.shape[1]
    if len(r_all) >= 2:
        dth_raw = yaw_all[-1] - yaw_all[-2]
        r_omega_raw = np.where(np.isfinite(dth_raw), np.arctan2(np.sin(dth_raw), np.cos(dth_raw)) / DT, 0.0)
        dr_raw = r_all[-1] - r_all[-2]
        r_speed_raw = np.where(np.all(np.isfinite(dr_raw), axis=-1), np.linalg.norm(dr_raw, axis=-1) / DT, 0.0)
    else:
        r_speed_raw = np.zeros((n_r,), dtype=float)
        r_omega_raw = np.zeros((n_r,), dtype=float)
    pre = dict(speeds=speeds, r_speed_raw=r_speed_raw, r_omega_raw=r_omega_raw)
    states = [build_origin_state(obs_prefix, fov=fov, person=idx, bounds=bounds, _precomputed=pre) for idx in valid_indices]
    return valid_indices, states


def stack_states(states):
    """Stack list of homogeneous origin state dicts into batched arrays."""
    max_r = max(s["r"].shape[0] for s in states)
    max_h = max(s["other"].shape[0] for s in states)

    if all(s["r"].shape[0] == max_r and s["other"].shape[0] == max_h for s in states):
        return dict(
            p=np.array([s["p"] for s in states], dtype=float),
            v=np.array([s["v"] for s in states], dtype=float),
            v_inst=np.array([s.get("v_inst", s["v"]) for s in states], dtype=float),
            u0=np.array([s["u0"] for s in states], dtype=float),
            body=np.array([s["body"] for s in states], dtype=float),
            ct=np.array([s["ct"] for s in states], dtype=float),
            ct_short=np.array([s.get("ct_short", s["ct"]) for s in states], dtype=float),
            r=np.array([s["r"] for s in states], dtype=float),
            theta=np.array([s["theta"] for s in states], dtype=float),
            speed=np.array([s["speed"] for s in states], dtype=float),
            omega=np.array([s["omega"] for s in states], dtype=float),
            seen=np.array([s["seen"] for s in states], dtype=bool),
            known=np.array([s["known"] for s in states], dtype=bool),
            r_raw=np.array([s.get("r_raw", s["r"]) for s in states], dtype=float),
            yaw_raw=np.array([s.get("yaw_raw", s["theta"]) for s in states], dtype=float),
            speed_raw=np.array([s.get("speed_raw", s["speed"]) for s in states], dtype=float),
            omega_raw=np.array([s.get("omega_raw", s["omega"]) for s in states], dtype=float),
            other=np.array([s["other"] for s in states], dtype=float),
            other_v=np.array([s["other_v"] for s in states], dtype=float),
            n=np.array([s["n"] for s in states], dtype=float),
            bounds=np.array([s["bounds"] for s in states], dtype=float),
        )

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
        r_raw=np.stack([pad2(s.get("r_raw", s["r"]), max_r, np.nan) for s in states]),
        yaw_raw=np.stack([pad1(s.get("yaw_raw", s["theta"]), max_r, np.nan) for s in states]),
        speed_raw=np.stack([pad1(s.get("speed_raw", s["speed"]), max_r, 0.0) for s in states]),
        omega_raw=np.stack([pad1(s.get("omega_raw", s["omega"]), max_r, 0.0) for s in states]),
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
        if len(pl.positions) < steps or r_i > max_r:
            raise ValueError("Robot plan must cover the forecast horizon and match observed robot slots")
        pos[i, :, :r_i] = pl.positions[:steps]
        yaw[i, :, :r_i] = pl.yaws[:steps]
        vel[i, :, :r_i] = pl.velocities[:steps]
        has_plan[i, :r_i] = True
    return dict(positions=pos, yaws=yaw, velocities=vel, has_plan=has_plan)


def ou_step_coeffs(lam, dt=DT):
    """Exact Ornstein-Uhlenbeck / Langevin coefficients for dv = (-lam*v + f)dt + sigma dW."""
    lam = max(0.0, float(lam))
    lh = lam * dt
    if lh < 2e-2:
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
    dv_x = tx * dv_loc[:, 0] - ty * dv_loc[:, 1]
    dv_y = ty * dv_loc[:, 0] + tx * dv_loc[:, 1]
    dp_x = tx * dp_loc[:, 0] - ty * dp_loc[:, 1]
    dp_y = ty * dp_loc[:, 0] + tx * dp_loc[:, 1]
    return np.stack([dp_x, dp_y], axis=-1), np.stack([dv_x, dv_y], axis=-1)


def _robot_state_at_step(s, step_idx, time_s, stacked_plan=None, lookahead=0.0):
    if stacked_plan is not None:
        r_pos = stacked_plan["positions"][:, step_idx]
        r_yaw = stacked_plan["yaws"][:, step_idx]
        r_vel = stacked_plan["velocities"][:, step_idx]
        r_speed = np.linalg.norm(r_vel, axis=-1)
        known_mask = s["known"] & stacked_plan["has_plan"]
        r_pos = np.where(known_mask[..., None], r_pos, np.nan)
        r_yaw = np.where(known_mask, r_yaw, np.nan)
        r_vel = np.where(known_mask[..., None], r_vel, 0.0)
        r_speed = np.where(known_mask, r_speed, 0.0)
        if lookahead > 0.0:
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
    if obs_pos.shape[1] == 0:
        return np.zeros_like(pos)
    rel_p = pos[:, None, :] - np.nan_to_num(obs_pos)
    rel_v = vel[:, None, :] - np.nan_to_num(obs_vel)
    v2 = np.sum(rel_v * rel_v, axis=-1)
    dot = np.sum(rel_p * rel_v, axis=-1)
    t_cpa = np.clip(-dot / np.maximum(v2, 1e-6), 0.0, t_horizon)
    closing = (dot < -1e-4) & obs_valid
    r_cpa = rel_p + t_cpa[..., None] * rel_v
    d_cpa = np.linalg.norm(r_cpa, axis=-1)

    rel_v_norm = np.linalg.norm(rel_v, axis=-1)
    perp = np.stack([rel_v[..., 1], -rel_v[..., 0]], axis=-1) / np.maximum(rel_v_norm[..., None], 1e-9)
    dir_cpa = np.where(
        (d_cpa > 0.05)[..., None],
        r_cpa / np.maximum(d_cpa[..., None], 1e-9),
        perp,
    )
    gap_cpa = np.maximum(0.0, d_cpa - min_gap)
    weight = (
        np.exp(-0.5 * (gap_cpa / sigma_cpa) ** 2 - t_cpa / tau_cpa)
        * np.clip(-dot / np.maximum(np.linalg.norm(rel_p, axis=-1), 0.2), 0.0, 2.0)
        * closing
    )
    return np.sum(weight[..., None] * dir_cpa, axis=1)


def _wall_and_body_fields(pos, r_pos, r_valid, neighbors, n_pop, bounds):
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

    if r_pos.shape[1] > 0:
        dr = pos[:, None, :] - np.nan_to_num(r_pos)
        dist_r = np.linalg.norm(dr, axis=-1)
        away_r = dr / np.maximum(dist_r[..., None], 1e-9)
        gap_r = dist_r - (PERSON_RADIUS + ROBOT_RADIUS)
        body_r = np.sum(
            (np.exp(np.clip((0.15 - gap_r) / 0.22, -30.0, 3.0)) * r_valid)[..., None] * away_r,
            axis=1,
        )
    else:
        body_r = np.zeros_like(pos)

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
    px = np.clip(p[..., 0], bounds[..., 0] + PERSON_RADIUS, bounds[..., 1] - PERSON_RADIUS)
    py = np.clip(p[..., 1], bounds[..., 2] + PERSON_RADIUS, bounds[..., 3] - PERSON_RADIUS)
    return np.stack([px, py], axis=-1)


def _desired_velocity_and_env(mode_name, s, pos, vel, step_idx, time_s, params,
                              stacked_plan, attn_weights, origin_align_gate):
    """Single-mode reference desired velocity v* and env acceleration (supports Scared g_tail)."""
    r_pos, r_yaw, r_vel, r_speed, r_valid, _, _ = _robot_state_at_step(
        s, step_idx, time_s, stacked_plan=stacked_plan, lookahead=0.0
    )
    neighbors = s["other"] + s["other_v"] * time_s
    nh_valid = np.all(np.isfinite(neighbors), axis=-1)

    turn_gain = params["turn_gain"]
    turn_tau = max(0.08, params["turn_tau"])
    alpha_v = float(np.clip(params.get("alpha_v", 0.75), 0.0, 1.0))
    v0 = alpha_v * s["v_inst"] + (1.0 - alpha_v) * s["v"]
    v0_spd = np.linalg.norm(v0, axis=-1)
    v0_ang = np.arctan2(v0[:, 1], v0[:, 0])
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
        slow_factor = np.ones(len(pos), dtype=float)
        if r_pos.shape[1] > 0:
            dr = pos[:, None, :] - np.nan_to_num(r_pos)
            dist = np.linalg.norm(dr, axis=-1)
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
        has_close = np.zeros(len(pos), dtype=bool)
        if r_pos.shape[1] > 0:
            dist = np.linalg.norm(pos[:, None, :] - np.nan_to_num(r_pos), axis=-1)
            has_close = np.any(r_valid & (dist < 8.0), axis=-1)
        v_star = np.where(has_close[:, None], beta_v * v0, 0.92 * v_cont)

    elif mode_name == "Curious":
        v_rob = np.zeros_like(pos)
        if r_pos.shape[1] > 0:
            to_r = np.nan_to_num(r_pos) - pos[:, None, :]
            dist = np.linalg.norm(to_r, axis=-1)
            u_to = to_r / np.maximum(dist[..., None], 1e-9)
            gap = dist - (PERSON_RADIUS + ROBOT_RADIUS)
            spd_des = np.clip(g_main * (gap - d_ref), -0.35, k_slow)
            w = np.where(r_valid, attn_weights, 0.0)
            w_sum = np.sum(w, axis=-1, keepdims=True)
            w = np.where(w_sum > 1e-9, w / np.maximum(w_sum, 1e-9), 0.0)
            v_rob = np.sum((w * spd_des)[..., None] * u_to, axis=1)
        v_star = np.where(any_robot[:, None], v_rob + beta_v * v_cont, 0.95 * v_cont)

    elif mode_name == "Scared":
        v_esc = np.zeros_like(pos)
        if r_pos.shape[1] > 0:
            away = pos[:, None, :] - np.nan_to_num(r_pos)
            dist = np.linalg.norm(away, axis=-1)
            u_away = away / np.maximum(dist[..., None], 1e-9)
            gap = dist - (PERSON_RADIUS + ROBOT_RADIUS)
            tail_only = s.get("scared_tail_only", np.zeros_like(r_valid, dtype=bool))
            direct_valid = r_valid & (~tail_only)
            deficit = np.where(direct_valid, np.maximum(0.0, d_ref - gap), 0.0)
            g_tail = float(params.get("g_tail", 0.0))
            if g_tail > 0.0:
                sigma_sca = max(0.3, float(params.get("sigma_sca", 3.2)))
                rob_close = np.sum(away * r_vel, axis=-1) / np.maximum(dist, 0.1)
                rel_close = np.sum(away * (r_vel - vel[:, None, :]), axis=-1) / np.maximum(dist, 0.1)
                d_close = np.where(tail_only, np.maximum(rob_close, rel_close), rel_close)
                tail_spd = np.where(
                    d_close > 0.02,
                    g_tail * np.exp(-np.maximum(0.0, gap) / sigma_sca) * d_close,
                    0.0,
                ) * r_valid
                w_base = np.exp(-0.5 * (np.maximum(0.0, gap) / 2.8) ** 2) * (deficit > 0.0) * direct_valid
                w_threat = np.maximum(w_base, tail_spd / max(k_slow, 1e-6))
                agg = np.sum(w_threat[..., None] * u_away, axis=1)
                agg_norm = np.linalg.norm(agg, axis=-1, keepdims=True)
                agg_dir = agg / np.maximum(agg_norm, 1e-9)
                max_spd = np.max(np.clip(g_main * deficit + tail_spd, 0.0, k_slow) * r_valid, axis=-1)
                v_esc = np.where(agg_norm > 1e-6, max_spd[:, None] * agg_dir, 0.0)
            else:
                w_threat = np.exp(-0.5 * (np.maximum(0.0, gap) / 2.8) ** 2) * (deficit > 0.0) * direct_valid
                agg = np.sum(w_threat[..., None] * u_away, axis=1)
                agg_norm = np.linalg.norm(agg, axis=-1, keepdims=True)
                agg_dir = agg / np.maximum(agg_norm, 1e-9)
                max_spd = np.max(np.clip(g_main * deficit, 0.0, k_slow) * direct_valid, axis=-1)
                v_esc = np.where(agg_norm > 1e-6, max_spd[:, None] * agg_dir, 0.0)
        v_star = np.where(any_robot[:, None], v_esc + beta_v * v_cont, 0.90 * v_cont)

    elif mode_name == "Threatening":
        v_thr = np.zeros_like(pos)
        if r_pos.shape[1] > 0:
            offset = d_ref + 1.0 * r_speed
            qf = np.nan_to_num(r_pos) + offset[..., None] * direction(np.nan_to_num(r_yaw))
            to_f = qf - pos[:, None, :]
            dist_f = np.linalg.norm(to_f, axis=-1)
            u_f = to_f / np.maximum(dist_f[..., None], 1e-9)
            spd_f = g_main * np.tanh(dist_f / 0.75)
            w = np.where(r_valid, attn_weights, 0.0)
            w_sum = np.sum(w, axis=-1, keepdims=True)
            w = np.where(w_sum > 1e-9, w / np.maximum(w_sum, 1e-9), 0.0)
            v_chase = np.sum((w * spd_f)[..., None] * u_f, axis=1)
            near_f = np.exp(-0.5 * (dist_f / 1.2) ** 2)
            v_ff = np.sum((w * near_f)[..., None] * r_vel, axis=1)
            v_front = _clip_vec(v_chase + 0.35 * v_ff, 1.35)
            g_gate = origin_align_gate[:, None]
            v_thr = g_gate * v_front + (1.0 - g_gate) * v_cont
        v_star = np.where(any_robot[:, None], v_thr + beta_v * v_cont, 0.92 * v_cont)
    else:
        raise ValueError(f"unknown 5-mode name: {mode_name}")

    v_star = _clip_vec(v_star, 1.55)

    if "scared_tail_only" in s and r_pos.shape[1] > 0:
        tail_only = s["scared_tail_only"]
        cpa_valid = r_valid & (~tail_only)
        gap_now = np.linalg.norm(pos[:, None, :] - np.nan_to_num(r_pos), axis=-1) - (PERSON_RADIUS + ROBOT_RADIUS)
        body_valid = r_valid & ((~tail_only) | (gap_now < 0.35))
    else:
        cpa_valid = r_valid
        body_valid = r_valid

    cpa_r = _cpa_avoidance_field(pos, vel, r_pos, r_vel, cpa_valid, t_horizon=1.6, sigma_cpa=0.95, tau_cpa=0.9, min_gap=PERSON_RADIUS + ROBOT_RADIUS)
    cpa_h = _cpa_avoidance_field(pos, vel, neighbors, s["other_v"], nh_valid, t_horizon=1.4, sigma_cpa=0.80, tau_cpa=0.8, min_gap=2.0 * PERSON_RADIUS)
    wall, body_r, human_f = _wall_and_body_fields(pos, r_pos, body_valid, neighbors, s["n"], s["bounds"])

    a_env = (
        params["a_cpa_r"] * cpa_r
        + params["a_cpa_h"] * cpa_h
        + params["a_body"] * body_r
        + params["a_human"] * human_f
        + params["a_wall"] * wall
    )
    return v_star, a_env


def _apply_scared_threat_memory(b_dict, scared_attn_range: float):
    """When scared_attn_range > 0, augment Scared robot awareness with 360-deg dynamic-closing tail flag."""
    if scared_attn_range <= 0.0 or b_dict["r"].shape[1] == 0:
        return b_dict
    r_raw = b_dict.get("r_raw", b_dict["r"])
    raw_valid = np.all(np.isfinite(r_raw), axis=-1)
    dist_raw = np.where(raw_valid, np.linalg.norm(np.nan_to_num(r_raw) - b_dict["p"][:, None, :], axis=-1), np.inf)
    extra = (~b_dict["known"]) & raw_valid & (dist_raw <= scared_attn_range)
    if not np.any(extra):
        return b_dict
    out = dict(b_dict)
    out["known"] = b_dict["known"] | extra
    out["scared_tail_only"] = extra
    out["r"] = np.where(extra[..., None], r_raw, b_dict["r"])
    out["theta"] = np.where(extra, b_dict.get("yaw_raw", b_dict["theta"]), b_dict["theta"])
    out["speed"] = np.where(extra, b_dict.get("speed_raw", b_dict["speed"]), b_dict["speed"])
    out["omega"] = np.where(extra, b_dict.get("omega_raw", b_dict["omega"]), b_dict["omega"])
    return out


def rollout_action_sde(states, mode_name, params, noise=None, robot_plans=None,
                       steps=20, deterministic=False, _prestacked_b=None, _prestacked_plan=None):
    """Single-mode rollout (preserved for exact API compatibility)."""
    b = _prestacked_b if _prestacked_b is not None else stack_states(states)
    if mode_name == "Scared":
        b = _apply_scared_threat_memory(b, float(params.get("scared_attn_range", 0.0)))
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
        stacked_plan = raw_plan if m == 1 else {k: np.repeat(v, m, axis=0) for k, v in raw_plan.items()}

    use_front_attn = (mode_name == "Threatening")
    attn = _compute_origin_attention(s, front_gap=params["d_ref"], use_front=use_front_attn)

    if mode_name == "Threatening" and s["r"].shape[1] > 0:
        r0 = np.nan_to_num(s["r"])
        th0 = np.nan_to_num(s["theta"])
        qf0 = r0 + (params["d_ref"] + 1.0 * s["speed"])[..., None] * direction(th0)
        to_f0 = np.sum(attn[..., None] * (qf0 - s["p"][:, None, :]), axis=1)
        dist_f0 = np.linalg.norm(to_f0, axis=-1)
        v0_spd = np.linalg.norm(s["v"], axis=-1)
        cos_f0 = np.sum(s["v"] * to_f0, axis=-1) / np.maximum(v0_spd * dist_f0, 1e-6)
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


def _build_mode_tables(modes_params: Mapping[str, Mapping[str, float]]) -> dict[str, np.ndarray]:
    """Precompute the 23 per-mode OU/drift parameter arrays once (reused across 10 Hz planning calls)."""
    tbl = {
        k: np.empty(5, dtype=float)
        for k in (
            "lam", "psi1", "psi2", "sv", "rho", "sp_cond",
            "s_par", "s_perp", "s_iso", "alpha_v", "turn_gain", "turn_tau",
            "beta_v", "g_main", "d_ref", "k_slow", "g_tail", "sigma_sca",
            "a_cpa_r", "a_cpa_h", "a_body", "a_human", "a_wall",
        )
    }
    for m_id, m_name in enumerate(MODES_5):
        pm = modes_params[m_name]
        lam = max(0.05, float(pm["lam"]))
        p1, p2, cvv, cpv, cpp = ou_step_coeffs(lam, DT)
        sv = math.sqrt(cvv)
        rho = cpv / sv
        spc = math.sqrt(max(0.0, cpp - rho * rho))
        qs = float(pm.get("q_scale", 1.0))
        qp = max(1e-10, float(pm["q_par"]) * (qs ** 2))
        qn = max(1e-10, float(pm["q_perp"]) * (qs ** 2))
        tbl["lam"][m_id] = lam
        tbl["psi1"][m_id] = p1
        tbl["psi2"][m_id] = p2
        tbl["sv"][m_id] = sv
        tbl["rho"][m_id] = rho
        tbl["sp_cond"][m_id] = spc
        tbl["s_par"][m_id] = math.sqrt(max(1e-12, qp))
        tbl["s_perp"][m_id] = math.sqrt(max(1e-12, qn))
        tbl["s_iso"][m_id] = math.sqrt(0.5 * (max(1e-12, qp) + max(1e-12, qn)))
        tbl["alpha_v"][m_id] = float(np.clip(pm.get("alpha_v", 0.75), 0.0, 1.0))
        tbl["turn_gain"][m_id] = float(pm["turn_gain"])
        tbl["turn_tau"][m_id] = max(0.08, float(pm["turn_tau"]))
        tbl["beta_v"][m_id] = float(pm["beta_v"])
        tbl["g_main"][m_id] = float(pm["g_main"])
        tbl["d_ref"][m_id] = float(pm["d_ref"])
        tbl["k_slow"][m_id] = float(pm["k_slow"])
        tbl["g_tail"][m_id] = float(pm.get("g_tail", 0.0))
        tbl["sigma_sca"][m_id] = max(0.3, float(pm.get("sigma_sca", 3.2)))
        tbl["a_cpa_r"][m_id] = float(pm["a_cpa_r"])
        tbl["a_cpa_h"][m_id] = float(pm["a_cpa_h"])
        tbl["a_body"][m_id] = float(pm["a_body"])
        tbl["a_human"][m_id] = float(pm["a_human"])
        tbl["a_wall"][m_id] = float(pm["a_wall"])
    return tbl


def rollout_action_sde_batch_tensor(
    states: Sequence[dict],
    candidate_plans: Sequence[RobotPlan | None],
    modes_params: Mapping[str, Mapping[str, float]],
    *,
    noise: np.ndarray | None = None,
    steps: int = 20,
    particles: int = 16,
    deterministic: bool = False,
    active_mode_mask: np.ndarray | None = None,
    use_cpp_kernel: bool = True,
    _mode_tables: dict[str, np.ndarray] | None = None,
):
    """M2-Stage2 Vectorized 4D Batch Tensor Kernel over (K_actions, 5_modes, N_peds, M_particles).

    Zero Python loops over K_actions or 5_modes or N_peds or M_particles inside the 20-step integrator.

    Args:
      states:           length-N list of origin_state dicts.
      candidate_plans:  length-K sequence of RobotPlan (or None for causal extrapolation).
      modes_params:     dict mapping MODES_5 names -> parameter dict.
      noise:            standard normal CRN tensor (steps, N, M_particles, 2, 2) or (steps, 1, M_particles, 2, 2).
      steps:            forecast horizon H (default 20 = 2.0 s).
      particles:        M_p particles (ignored and set to 1 if deterministic=True).
      deterministic:    if True, runs deterministic mean rollout (M_p = 1).
      active_mode_mask: optional (5, N) boolean mask; when None, rolls out the full dense
                        (K, 5, N, M_p, steps, 2) tensor. When supplied, rolls out only active
                        (mode, ped) slots and scatters into (K, 5, N, M_p, steps, 2) (zeros on inactive).

    Returns:
      paths: (K, 5, N, M_p, steps, 2)
      vels:  (K, 5, N, M_p, steps, 2)
    """
    n_peds = len(states)
    k_actions = len(candidate_plans)
    if n_peds == 0 or k_actions == 0:
        m_out = 1 if deterministic else particles
        empty = np.zeros((k_actions, 5, n_peds, m_out, steps, 2), dtype=float)
        return empty, empty.copy()

    b = stack_states(states)  # per-pedestrian stacked arrays (N, ...)
    n_r = b["r"].shape[1]
    n_h = b["other"].shape[1]
    m_p = 1 if deterministic else (particles if noise is None else int(noise.shape[2]))

    if not deterministic:
        if noise is None:
            noise = np.random.default_rng(0).normal(size=(steps, n_peds, m_p, 2, 2))
        elif noise.shape == (steps, 1, m_p, 2, 2) and n_peds > 1:
            noise = np.broadcast_to(noise, (steps, n_peds, m_p, 2, 2))
        elif noise.shape != (steps, n_peds, m_p, 2, 2):
            raise ValueError(f"Expected noise shape ({steps}, {n_peds}|1, {m_p}, 2, 2), got {noise.shape}")

    # Precompute origin soft attention once on (N, R): standard vs front-point (Threatening)
    attn_std_n = _compute_origin_attention(b, front_gap=modes_params["Curious"]["d_ref"], use_front=False)
    thr_dref = float(modes_params["Threatening"]["d_ref"])
    attn_thr_n = _compute_origin_attention(b, front_gap=thr_dref, use_front=True)

    # Threatening causal origin gate on (N,)
    if n_r > 0:
        r0_n = np.nan_to_num(b["r"])
        th0_n = np.nan_to_num(b["theta"])
        qf0_n = r0_n + (thr_dref + 1.0 * b["speed"])[..., None] * direction(th0_n)
        to_f0 = np.sum(attn_thr_n[..., None] * (qf0_n - b["p"][:, None, :]), axis=1)
        dist_f0 = np.linalg.norm(to_f0, axis=-1)
        v0_spd_raw = np.linalg.norm(b["v"], axis=-1)
        cos_f0 = np.sum(b["v"] * to_f0, axis=-1) / np.maximum(v0_spd_raw * dist_f0, 1e-6)
        yielding_cue = (v0_spd_raw > 0.25) & (dist_f0 > 0.5) & (cos_f0 < -0.15)
        gate_floor = float(np.clip(modes_params["Threatening"]["k_slow"], 0.15, 1.0))
        origin_gate_n = np.where(yielding_cue, gate_floor, 1.0)
    else:
        origin_gate_n = np.ones(n_peds, dtype=float)

    # Precompute robot kinematics across (steps, K, N, R) BEFORE time loop (fully vectorized when all plans valid)
    t_grid = np.arange(steps, dtype=float) * DT  # (steps,)
    if n_r > 0 and all(pl is not None and pl.positions.shape[1] == n_r and len(pl.positions) >= steps for pl in candidate_plans):
        # Fast path: 100% vectorized stacking across all K candidate plans without per-plan Python broadcasting!
        p_all = np.stack([pl.positions[:steps] for pl in candidate_plans], axis=1)   # (steps, K, R, 2)
        y_all = np.stack([pl.yaws[:steps] for pl in candidate_plans], axis=1)        # (steps, K, R)
        v_all = np.stack([pl.velocities[:steps] for pl in candidate_plans], axis=1)  # (steps, K, R, 2)
        s_all = np.sqrt(np.sum(v_all * v_all, axis=-1))                              # (steps, K, R)
        d_all = np.stack([np.cos(y_all), np.sin(y_all)], axis=-1)                    # (steps, K, R, 2)
        r_val_kn = np.broadcast_to(b["known"][None, :, :], (k_actions, n_peds, n_r)).copy()
        vm = b["known"][None, None, :, :]                                            # (1, 1, N, R)
        r_pos_kn = np.where(vm[..., None], p_all[:, :, None, :, :], 0.0)
        r_vel_kn = np.where(vm[..., None], v_all[:, :, None, :, :], 0.0)
        r_spd_kn = np.where(vm, s_all[:, :, None, :], 0.0)
        r_dir_kn = np.where(vm[..., None], d_all[:, :, None, :, :], 0.0)
    else:
        r_pos_kn = np.zeros((steps, k_actions, n_peds, n_r, 2), dtype=float)
        r_vel_kn = np.zeros((steps, k_actions, n_peds, n_r, 2), dtype=float)
        r_spd_kn = np.zeros((steps, k_actions, n_peds, n_r), dtype=float)
        r_dir_kn = np.zeros((steps, k_actions, n_peds, n_r, 2), dtype=float)
        r_val_kn = np.zeros((k_actions, n_peds, n_r), dtype=bool)
        if n_r > 0:
            need_causal = any(pl is None for pl in candidate_plans)
            if need_causal:
                t_col = t_grid[:, None, None]
                c_pos = arc(b["r"][None], b["theta"][None], b["speed"][None], b["omega"][None], t_col)
                c_yaw = b["theta"][None] + b["omega"][None] * t_col
                c_dir = direction(c_yaw)
                c_vel = b["speed"][None, ..., None] * c_dir
                c_valid = b["known"] & np.all(np.isfinite(b["r"]), axis=-1)
            for k_idx, pl in enumerate(candidate_plans):
                if pl is None:
                    valid_mask = c_valid
                    r_val_kn[k_idx] = valid_mask
                    r_pos_kn[:, k_idx] = np.where(valid_mask[None, ..., None], np.nan_to_num(c_pos), 0.0)
                    r_vel_kn[:, k_idx] = np.where(valid_mask[None, ..., None], c_vel, 0.0)
                    r_spd_kn[:, k_idx] = np.where(valid_mask[None, ...], b["speed"][None], 0.0)
                    r_dir_kn[:, k_idx] = np.where(valid_mask[None, ..., None], np.nan_to_num(c_dir), 0.0)
                else:
                    r_i = pl.positions.shape[1]
                    if len(pl.positions) < steps or r_i > n_r:
                        raise ValueError("Robot plan must cover the forecast horizon and match observed robot slots")
                    has_pl = np.zeros((n_peds, n_r), dtype=bool)
                    has_pl[:, :r_i] = True
                    valid_mask = b["known"] & has_pl
                    r_val_kn[k_idx] = valid_mask
                    p_slice = pl.positions[:steps]
                    y_slice = pl.yaws[:steps]
                    v_slice = pl.velocities[:steps]
                    s_slice = np.linalg.norm(v_slice, axis=-1)
                    d_slice = direction(y_slice)
                    vm = valid_mask[:, :r_i]
                    r_pos_kn[:, k_idx, :, :r_i, :] = np.where(vm[None, :, :, None], p_slice[:, None, :, :], 0.0)
                    r_vel_kn[:, k_idx, :, :r_i, :] = np.where(vm[None, :, :, None], v_slice[:, None, :, :], 0.0)
                    r_spd_kn[:, k_idx, :, :r_i] = np.where(vm[None, :, :], s_slice[:, None, :], 0.0)
                    r_dir_kn[:, k_idx, :, :r_i, :] = np.where(vm[None, :, :, None], d_slice[:, None, :, :], 0.0)

    # Determine active (mode, ped) slots: ordered by mode m_id in 0..4, ped n_id in 0..N-1
    if active_mode_mask is None:
        dense_slots = True
        slot_modes = np.repeat(np.arange(5, dtype=int), n_peds)
        slot_peds = np.tile(np.arange(n_peds, dtype=int), 5)
    else:
        mask = np.asarray(active_mode_mask, dtype=bool)
        if mask.shape != (5, n_peds):
            raise ValueError(f"active_mode_mask must be (5, {n_peds}), got {mask.shape}")
        dense_slots = bool(np.all(mask))
        slot_modes, slot_peds = np.nonzero(mask)

    n_slots = len(slot_modes)
    if n_slots == 0:
        out = np.zeros((k_actions, 5, n_peds, m_p, steps, 2), dtype=float)
        return out, out.copy()

    # Contiguous mode slice indices in [0, n_slots) because slot_modes is sorted 0..4!
    mode_slices = []
    cursor = 0
    for m_id in range(5):
        cnt = int(np.sum(slot_modes == m_id))
        mode_slices.append(slice(cursor, cursor + cnt))
        cursor += cnt

    # Per-mode scalar arrays (length 5) -> cached or freshly extracted
    tbl = _mode_tables if _mode_tables is not None else _build_mode_tables(modes_params)
    lam_5 = tbl["lam"]
    psi1_5 = tbl["psi1"]
    psi2_5 = tbl["psi2"]
    sv_5 = tbl["sv"]
    rho_5 = tbl["rho"]
    sp_cond_5 = tbl["sp_cond"]
    s_par_5 = tbl["s_par"]
    s_perp_5 = tbl["s_perp"]
    s_iso_5 = tbl["s_iso"]
    alpha_v_5 = tbl["alpha_v"]
    turn_gain_5 = tbl["turn_gain"]
    turn_tau_5 = tbl["turn_tau"]
    beta_v_5 = tbl["beta_v"]
    g_main_5 = tbl["g_main"]
    d_ref_5 = tbl["d_ref"]
    k_slow_5 = tbl["k_slow"]
    g_tail_5 = tbl["g_tail"]
    sigma_sca_5 = tbl["sigma_sca"]
    a_cpa_r_5 = tbl["a_cpa_r"]
    a_cpa_h_5 = tbl["a_cpa_h"]
    a_body_5 = tbl["a_body"]
    a_human_5 = tbl["a_human"]
    a_wall_5 = tbl["a_wall"]

    # Slot-aligned tensors (shape (1, B, 1, 1) or (1, B, 1))
    lam_s = lam_5[slot_modes][None, :, None, None]
    psi1_s = psi1_5[slot_modes][None, :, None, None]
    psi2_s = psi2_5[slot_modes][None, :, None, None]
    sv_s = sv_5[slot_modes][None, :, None, None]
    rho_s = rho_5[slot_modes][None, :, None, None]
    spc_s = sp_cond_5[slot_modes][None, :, None, None]
    spar_s = s_par_5[slot_modes][None, :, None]
    sperp_s = s_perp_5[slot_modes][None, :, None]
    siso_s = s_iso_5[slot_modes][None, :, None]

    cpa_r_gain_s = a_cpa_r_5[slot_modes][None, :, None, None]
    cpa_h_gain_s = a_cpa_h_5[slot_modes][None, :, None, None]
    body_gain_s = a_body_5[slot_modes][None, :, None, None]
    human_gain_s = (a_human_5[slot_modes] / np.maximum(np.sqrt(b["n"][slot_peds]), 1.0))[None, :, None, None]
    wall_gain_s = a_wall_5[slot_modes][None, :, None, None]
    bounds_s = b["bounds"][slot_peds][None, :, None, :]  # (1, B, 1, 4)

    # Precompute v0 and v_cont across all 20 steps on (steps, 1, B, 1, 2)
    alpha_s = alpha_v_5[slot_modes][:, None]
    v0_b = alpha_s * b["v_inst"][slot_peds] + (1.0 - alpha_s) * b["v"][slot_peds]  # (B, 2)
    v0_spd = np.linalg.norm(v0_b, axis=-1)  # (B,)
    v0_ang = np.arctan2(v0_b[:, 1], v0_b[:, 0])
    ct_eff = np.clip(0.65 * b["ct_short"][slot_peds] + 0.35 * b["ct"][slot_peds], -2.2, 2.2)
    tg_b = turn_gain_5[slot_modes]
    tt_b = turn_tau_5[slot_modes]
    delta_ang_tb = (tg_b * ct_eff * tt_b)[None, :] * (1.0 - np.exp(-t_grid[:, None] / tt_b[None, :]))
    delta_ang_tb = np.where((v0_spd >= 0.1)[None, :], delta_ang_tb, 0.0)
    v_cont_tb = (v0_spd[None, :, None] * direction(v0_ang[None, :] + delta_ang_tb))[:, None, :, None, :]  # (steps, 1, B, 1, 2)

    # Pre-slice robot & neighbor arrays onto slot_peds (r_flag_kb: 0=unseen, 1=direct FOV/0.5s mem, 2=Scared 360-deg dynamic tail only)
    scared_attn_range = float(modes_params["Scared"].get("scared_attn_range", 0.0))
    sl_pass, sl_sur, sl_cur, sl_sca, sl_thr = mode_slices
    need_sca_copy = bool(scared_attn_range > 0.0 and sl_sca.stop > sl_sca.start and n_r > 0)
    r_flag_kb = r_val_kn[:, slot_peds, :][:, :, None, :].astype(np.uint8)  # (K, B, 1, R)
    if need_sca_copy:
        r_pos_tkb = r_pos_kn[:, :, slot_peds, :, :][:, :, :, None].copy()
        r_vel_tkb = r_vel_kn[:, :, slot_peds, :, :][:, :, :, None].copy()
        r_spd_tkb = r_spd_kn[:, :, slot_peds, :][:, :, :, None].copy()
        r_dir_tkb = r_dir_kn[:, :, slot_peds, :, :][:, :, :, None].copy()
    else:
        r_pos_tkb = r_pos_kn[:, :, slot_peds, :, :][:, :, :, None]
        r_vel_tkb = r_vel_kn[:, :, slot_peds, :, :][:, :, :, None]
        r_spd_tkb = r_spd_kn[:, :, slot_peds, :][:, :, :, None]
        r_dir_tkb = r_dir_kn[:, :, slot_peds, :, :][:, :, :, None]
    if scared_attn_range > 0.0 and sl_sca.stop > sl_sca.start and n_r > 0:
        b_sca = _apply_scared_threat_memory(b, scared_attn_range)
        if "scared_tail_only" in b_sca:
            sca_peds = slot_peds[sl_sca]
            direct_sca = b["known"][sca_peds]
            tail_sca = b_sca["scared_tail_only"][sca_peds]
            known_sca = direct_sca | tail_sca
            for k_idx, pl in enumerate(candidate_plans):
                if pl is None:
                    t_col = t_grid[:, None, None]
                    c_pos = arc(b_sca["r"][sca_peds][None], b_sca["theta"][sca_peds][None],
                                b_sca["speed"][sca_peds][None], b_sca["omega"][sca_peds][None], t_col)
                    c_yaw = b_sca["theta"][sca_peds][None] + b_sca["omega"][sca_peds][None] * t_col
                    c_dir = direction(c_yaw)
                    c_vel = b_sca["speed"][sca_peds][None, ..., None] * c_dir
                    fin = np.all(np.isfinite(b_sca["r"][sca_peds]), axis=-1)
                    vm = known_sca & fin
                    r_flag_kb[k_idx, sl_sca, 0, :] = np.where(direct_sca & fin, 1, np.where(tail_sca & fin, 2, 0)).astype(np.uint8)
                    r_pos_tkb[:, k_idx, sl_sca, 0, :, :] = np.where(vm[None, ..., None], np.nan_to_num(c_pos), 0.0)
                    r_vel_tkb[:, k_idx, sl_sca, 0, :, :] = np.where(vm[None, ..., None], c_vel, 0.0)
                    r_spd_tkb[:, k_idx, sl_sca, 0, :] = np.where(vm[None, ...], b_sca["speed"][sca_peds][None], 0.0)
                    r_dir_tkb[:, k_idx, sl_sca, 0, :, :] = np.where(vm[None, ..., None], np.nan_to_num(c_dir), 0.0)
                else:
                    r_i = pl.positions.shape[1]
                    has_pl = np.zeros((len(sca_peds), n_r), dtype=bool)
                    has_pl[:, :r_i] = True
                    vm = known_sca & has_pl
                    r_flag_kb[k_idx, sl_sca, 0, :] = np.where(direct_sca & has_pl, 1, np.where(tail_sca & has_pl, 2, 0)).astype(np.uint8)
                    vm_i = vm[:, :r_i]
                    p_sl = pl.positions[:steps]
                    v_sl = pl.velocities[:steps]
                    s_sl = np.sqrt(np.sum(v_sl * v_sl, axis=-1))
                    d_sl = direction(pl.yaws[:steps])
                    r_pos_tkb[:, k_idx, sl_sca, 0, :r_i, :] = np.where(vm_i[None, :, :, None], p_sl[:, None, :, :], 0.0)
                    r_vel_tkb[:, k_idx, sl_sca, 0, :r_i, :] = np.where(vm_i[None, :, :, None], v_sl[:, None, :, :], 0.0)
                    r_spd_tkb[:, k_idx, sl_sca, 0, :r_i] = np.where(vm_i[None, :, :], s_sl[:, None, :], 0.0)
                    r_dir_tkb[:, k_idx, sl_sca, 0, :r_i, :] = np.where(vm_i[None, :, :, None], d_sl[:, None, :, :], 0.0)

    r_val_kb = r_flag_kb > 0
    any_rob_kb = np.any(r_val_kb, axis=-1, keepdims=True)      # (K, B, 1, 1)

    if n_h > 0:
        nh_valid_b = np.all(np.isfinite(b["other"][slot_peds]), axis=-1)[None, :, None, :]  # (1, B, 1, H_nbr)
        other_clean = np.nan_to_num(b["other"][slot_peds])
        other_v_b = b["other_v"][slot_peds]
        nb_pos_tb = (other_clean[None, :, :, :] + t_grid[:, None, None, None] * other_v_b[None, :, :, :])[:, None, :, None, :, :]
        nb_vel_b = other_v_b[None, :, None, :, :]  # (1, B, 1, H_nbr, 2)
    else:
        nh_valid_b = None
        nb_pos_tb = None
        nb_vel_b = None

    # Precompute normalized attention weights for Curious (slice 2) and Threatening (slice 4)
    if sl_cur.stop > sl_cur.start and n_r > 0:
        w_cur_raw = np.where(r_val_kb[:, sl_cur], attn_std_n[slot_peds[sl_cur]][None, :, None, :], 0.0)
        w_cur_sum = np.sum(w_cur_raw, axis=-1, keepdims=True)
        w_cur_norm = np.where(w_cur_sum > 1e-9, w_cur_raw / np.maximum(w_cur_sum, 1e-9), 0.0)
    else:
        w_cur_norm = None

    if sl_thr.stop > sl_thr.start and n_r > 0:
        w_thr_raw = np.where(r_val_kb[:, sl_thr], attn_thr_n[slot_peds[sl_thr]][None, :, None, :], 0.0)
        w_thr_sum = np.sum(w_thr_raw, axis=-1, keepdims=True)
        w_thr_norm = np.where(w_thr_sum > 1e-9, w_thr_raw / np.maximum(w_thr_sum, 1e-9), 0.0)
        gate_thr = origin_gate_n[slot_peds[sl_thr]][None, :, None, None]
    else:
        w_thr_norm = None
        gate_thr = None

    wall_normals = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]], dtype=float)
    min_gap_r = PERSON_RADIUS + ROBOT_RADIUS
    min_gap_h = 2.0 * PERSON_RADIUS

    cpp_lib = _get_cpp_sde_kernel() if use_cpp_kernel else False
    if cpp_lib:
        slot_modes_i32 = np.ascontiguousarray(slot_modes, dtype=np.int32)
        slot_peds_i32 = np.ascontiguousarray(slot_peds, dtype=np.int32)
        p0_c = np.ascontiguousarray(b["p"][slot_peds], dtype=np.float64)
        v0_init_c = np.ascontiguousarray(_clip_vec(v0_b, 1.6), dtype=np.float64)
        v0_raw_c = np.ascontiguousarray(v0_b, dtype=np.float64)
        v_cont_c = np.ascontiguousarray(v_cont_tb[:, 0, :, 0, :], dtype=np.float64)  # (steps, B, 2)
        bounds_c = np.ascontiguousarray(b["bounds"][slot_peds], dtype=np.float64)    # (B, 4)

        params_c = np.zeros((n_slots, 21), dtype=np.float64)
        params_c[:, 0] = lam_5[slot_modes]
        params_c[:, 1] = psi1_5[slot_modes]
        params_c[:, 2] = psi2_5[slot_modes]
        params_c[:, 3] = sv_5[slot_modes]
        params_c[:, 4] = rho_5[slot_modes]
        params_c[:, 5] = sp_cond_5[slot_modes]
        params_c[:, 6] = s_par_5[slot_modes]
        params_c[:, 7] = s_perp_5[slot_modes]
        params_c[:, 8] = s_iso_5[slot_modes]
        params_c[:, 9] = beta_v_5[slot_modes]
        params_c[:, 10] = g_main_5[slot_modes]
        params_c[:, 11] = d_ref_5[slot_modes]
        params_c[:, 12] = k_slow_5[slot_modes]
        params_c[:, 13] = g_tail_5[slot_modes]
        params_c[:, 14] = sigma_sca_5[slot_modes]
        params_c[:, 15] = a_cpa_r_5[slot_modes]
        params_c[:, 16] = a_cpa_h_5[slot_modes]
        params_c[:, 17] = a_body_5[slot_modes]
        params_c[:, 18] = a_human_5[slot_modes] / np.maximum(np.sqrt(b["n"][slot_peds]), 1.0)
        params_c[:, 19] = a_wall_5[slot_modes]
        origin_gate_c = np.ascontiguousarray(origin_gate_n[slot_peds], dtype=np.float64)

        if n_r > 0:
            r_val_c = np.ascontiguousarray(r_flag_kb[:, :, 0, :], dtype=np.uint8)      # (K, B, R): 0/1/2
            r_pos_c = np.ascontiguousarray(r_pos_tkb[:, :, :, 0, :, :], dtype=np.float64)
            r_vel_c = np.ascontiguousarray(r_vel_tkb[:, :, :, 0, :, :], dtype=np.float64)
            r_spd_c = np.ascontiguousarray(r_spd_tkb[:, :, :, 0, :], dtype=np.float64)
            r_dir_c = np.ascontiguousarray(r_dir_tkb[:, :, :, 0, :, :], dtype=np.float64)
            w_attn_c = np.zeros((k_actions, n_slots, n_r), dtype=np.float64)
            if w_cur_norm is not None:
                w_attn_c[:, sl_cur, :] = w_cur_norm[:, :, 0, :]
            if w_thr_norm is not None:
                w_attn_c[:, sl_thr, :] = w_thr_norm[:, :, 0, :]
        else:
            r_val_c = r_pos_c = r_vel_c = r_spd_c = r_dir_c = w_attn_c = None

        if n_h > 0:
            nh_val_c = np.ascontiguousarray(nh_valid_b[0, :, 0, :], dtype=np.uint8)    # (B, H_nbr)
            nb_pos_c = np.ascontiguousarray(nb_pos_tb[:, 0, :, 0, :, :], dtype=np.float64)
            nb_vel_c = np.ascontiguousarray(nb_vel_b[0, :, 0, :, :], dtype=np.float64)
        else:
            nh_val_c = nb_pos_c = nb_vel_c = None

        noise_c = None if deterministic else np.ascontiguousarray(noise, dtype=np.float64)
        paths_slot = np.empty((k_actions, n_slots, m_p, steps, 2), dtype=np.float64)
        vels_slot = np.empty((k_actions, n_slots, m_p, steps, 2), dtype=np.float64)

        rc = cpp_lib.rollout_sde_batch_f64(
            int(k_actions), int(n_slots), int(n_peds), int(m_p), int(steps), int(n_r), int(n_h),
            int(1 if deterministic else 0),
            slot_modes_i32.ctypes.data, slot_peds_i32.ctypes.data,
            p0_c.ctypes.data, v0_init_c.ctypes.data, v0_raw_c.ctypes.data,
            v_cont_c.ctypes.data, bounds_c.ctypes.data, params_c.ctypes.data, origin_gate_c.ctypes.data,
            0 if r_val_c is None else r_val_c.ctypes.data,
            0 if r_pos_c is None else r_pos_c.ctypes.data,
            0 if r_vel_c is None else r_vel_c.ctypes.data,
            0 if r_spd_c is None else r_spd_c.ctypes.data,
            0 if r_dir_c is None else r_dir_c.ctypes.data,
            0 if w_attn_c is None else w_attn_c.ctypes.data,
            0 if nh_val_c is None else nh_val_c.ctypes.data,
            0 if nb_pos_c is None else nb_pos_c.ctypes.data,
            0 if nb_vel_c is None else nb_vel_c.ctypes.data,
            0 if noise_c is None else noise_c.ctypes.data,
            paths_slot.ctypes.data, vels_slot.ctypes.data,
        )
        if rc != 0:
            raise RuntimeError(f"C++ SDE batch kernel returned status {rc}")

        if dense_slots:
            return (
                paths_slot.reshape(k_actions, 5, n_peds, m_p, steps, 2),
                vels_slot.reshape(k_actions, 5, n_peds, m_p, steps, 2),
            )
        paths_out = np.zeros((k_actions, 5, n_peds, m_p, steps, 2), dtype=float)
        vels_out = np.zeros((k_actions, 5, n_peds, m_p, steps, 2), dtype=float)
        paths_out[:, slot_modes, slot_peds] = paths_slot
        vels_out[:, slot_modes, slot_peds] = vels_slot
        return paths_out, vels_out

    # Initialize state tensors: (K, B, M_p, 2)
    pos = np.broadcast_to(b["p"][slot_peds][None, :, None, :], (k_actions, n_slots, m_p, 2)).copy()
    vel = np.broadcast_to(_clip_vec(v0_b, 1.6)[None, :, None, :], (k_actions, n_slots, m_p, 2)).copy()
    paths_slot = np.empty((k_actions, n_slots, m_p, steps, 2), dtype=float)
    vels_slot = np.empty((k_actions, n_slots, m_p, steps, 2), dtype=float)
    v_star = np.empty_like(pos)

    for step_idx in range(steps):
        vc_t = v_cont_tb[step_idx]  # (1, B, 1, 2)

        # Shared robot relative geometry (computed ONCE per step for v_star, cpa_r, and body_r!)
        if n_r > 0:
            rp_t = r_pos_tkb[step_idx]  # (K, B, 1, R, 2)
            rv_t = r_vel_tkb[step_idx]  # (K, B, 1, R, 2)
            dr = pos[..., None, :] - rp_t
            dist_r = np.linalg.norm(dr, axis=-1)  # (K, B, M_p, R)
            u_away_r = dr / np.maximum(dist_r[..., None], 1e-9)
            gap_r = dist_r - min_gap_r
        else:
            dr = dist_r = u_away_r = gap_r = rp_t = rv_t = None

        # 1) Mode-sliced desired velocity v_star (zero wasted ops on non-matching modes!)
        if sl_pass.stop > sl_pass.start:
            vc_p = vc_t[:, sl_pass]
            bv_p = beta_v_5[0]
            if n_r > 0:
                dr_p = dr[:, sl_pass]
                dist_p = dist_r[:, sl_pass]
                rv_p = rv_t[:, sl_pass]
                rval_p = r_val_kb[:, sl_pass]
                closing_p = np.sum(dr_p * (rv_p - vel[:, sl_pass, :, None, :]), axis=-1) / np.maximum(dist_p, 0.1)
                tg_p = np.clip(closing_p / 0.45, 0.0, 1.0) * np.clip((4.0 - dist_p) / 2.2, 0.0, 1.0) * rval_p
                sf_p = np.clip(1.0 - k_slow_5[0] * np.max(tg_p, axis=-1), 0.25, 1.0)
                v_star[:, sl_pass] = (bv_p * sf_p)[..., None] * vc_p
            else:
                v_star[:, sl_pass] = bv_p * vc_p

        if sl_sur.stop > sl_sur.start:
            vc_s = vc_t[:, sl_sur]
            v0_s = v0_b[None, sl_sur, None, :]
            if n_r > 0:
                has_close = np.any(r_val_kb[:, sl_sur] & (dist_r[:, sl_sur] < 8.0), axis=-1, keepdims=True)
                v_star[:, sl_sur] = np.where(has_close, beta_v_5[1] * v0_s, 0.92 * vc_s)
            else:
                v_star[:, sl_sur] = 0.92 * vc_s

        if sl_cur.stop > sl_cur.start:
            vc_c = vc_t[:, sl_cur]
            if n_r > 0:
                spd_c = np.clip(g_main_5[2] * (gap_r[:, sl_cur] - d_ref_5[2]), -0.35, k_slow_5[2])
                v_rob_c = np.sum((w_cur_norm * spd_c)[..., None] * (-u_away_r[:, sl_cur]), axis=-2)
                v_star[:, sl_cur] = np.where(any_rob_kb[:, sl_cur], v_rob_c + beta_v_5[2] * vc_c, 0.95 * vc_c)
            else:
                v_star[:, sl_cur] = 0.95 * vc_c

        if sl_sca.stop > sl_sca.start:
            vc_sc = vc_t[:, sl_sca]
            if n_r > 0:
                gap_sc = gap_r[:, sl_sca]
                rval_sc = r_val_kb[:, sl_sca]
                u_aw_sc = u_away_r[:, sl_sca]
                def_sc = np.maximum(0.0, d_ref_5[3] - gap_sc)
                if g_tail_5[3] > 0.0:
                    d_close_sc = np.sum(dr[:, sl_sca] * (rv_t[:, sl_sca] - vel[:, sl_sca, :, None, :]), axis=-1) / np.maximum(dist_r[:, sl_sca], 0.1)
                    tail_spd = g_tail_5[3] * np.exp(-np.maximum(0.0, gap_sc) / sigma_sca_5[3]) * np.maximum(0.0, d_close_sc) * rval_sc
                    w_base = np.exp(-0.5 * (np.maximum(0.0, gap_sc) / 2.8) ** 2) * (def_sc > 0.0) * rval_sc
                    w_th = np.maximum(w_base, tail_spd / max(k_slow_5[3], 1e-6))
                    agg = np.sum(w_th[..., None] * u_aw_sc, axis=-2)
                    agg_n = np.linalg.norm(agg, axis=-1, keepdims=True)
                    max_spd = np.max(np.clip(g_main_5[3] * def_sc + tail_spd, 0.0, k_slow_5[3]) * rval_sc, axis=-1, keepdims=True)
                    v_esc = np.where(agg_n > 1e-6, max_spd * (agg / np.maximum(agg_n, 1e-9)), 0.0)
                else:
                    w_th = np.exp(-0.5 * (np.maximum(0.0, gap_sc) / 2.8) ** 2) * (def_sc > 0.0) * rval_sc
                    agg = np.sum(w_th[..., None] * u_aw_sc, axis=-2)
                    agg_n = np.linalg.norm(agg, axis=-1, keepdims=True)
                    max_spd = np.max(np.clip(g_main_5[3] * def_sc, 0.0, k_slow_5[3]) * rval_sc, axis=-1, keepdims=True)
                    v_esc = np.where(agg_n > 1e-6, max_spd * (agg / np.maximum(agg_n, 1e-9)), 0.0)
                v_star[:, sl_sca] = np.where(any_rob_kb[:, sl_sca], v_esc + beta_v_5[3] * vc_sc, 0.90 * vc_sc)
            else:
                v_star[:, sl_sca] = 0.90 * vc_sc

        if sl_thr.stop > sl_thr.start:
            vc_th = vc_t[:, sl_thr]
            if n_r > 0:
                off_th = d_ref_5[4] + 1.0 * r_spd_tkb[step_idx, :, sl_thr]
                qf_th = rp_t[:, sl_thr] + off_th[..., None] * r_dir_tkb[step_idx, :, sl_thr]
                to_f = qf_th - pos[:, sl_thr, :, None, :]
                dist_f = np.linalg.norm(to_f, axis=-1)
                u_f = to_f / np.maximum(dist_f[..., None], 1e-9)
                spd_f = g_main_5[4] * np.tanh(dist_f / 0.75)
                v_chase = np.sum((w_thr_norm * spd_f)[..., None] * u_f, axis=-2)
                near_f = np.exp(-0.5 * (dist_f / 1.2) ** 2)
                v_ff = np.sum((w_thr_norm * near_f)[..., None] * rv_t[:, sl_thr], axis=-2)
                v_front = _clip_vec(v_chase + 0.35 * v_ff, 1.35)
                v_thr = gate_thr * v_front + (1.0 - gate_thr) * vc_th
                v_star[:, sl_thr] = np.where(any_rob_kb[:, sl_thr], v_thr + beta_v_5[4] * vc_th, 0.92 * vc_th)
            else:
                v_star[:, sl_thr] = 0.92 * vc_th

        v_star_clipped = _clip_vec(v_star, 1.55)

        # 2) Vectorized environmental & CPA forces reusing dr / dist_r / gap_r
        if n_r > 0:
            rel_vr = vel[..., None, :] - rv_t
            v2_r = np.sum(rel_vr * rel_vr, axis=-1)
            dot_r = np.sum(dr * rel_vr, axis=-1)
            tcpa_r = np.clip(-dot_r / np.maximum(v2_r, 1e-6), 0.0, 1.6)
            clos_r = (dot_r < -1e-4) & r_val_kb
            rcpa_r = dr + tcpa_r[..., None] * rel_vr
            dcpa_r = np.linalg.norm(rcpa_r, axis=-1)
            rvn_r = np.linalg.norm(rel_vr, axis=-1)
            perp_r = np.stack([rel_vr[..., 1], -rel_vr[..., 0]], axis=-1) / np.maximum(rvn_r[..., None], 1e-9)
            dirc_r = np.where((dcpa_r > 0.05)[..., None], rcpa_r / np.maximum(dcpa_r[..., None], 1e-9), perp_r)
            gcpa_r = np.maximum(0.0, dcpa_r - min_gap_r)
            w_cpa_r = (
                np.exp(-0.5 * (gcpa_r / 0.95) ** 2 - tcpa_r / 0.9)
                * np.clip(-dot_r / np.maximum(dist_r, 0.2), 0.0, 2.0)
                * clos_r
            )
            cpa_r = np.sum(w_cpa_r[..., None] * dirc_r, axis=-2)
            body_r = np.sum((np.exp(np.clip((0.15 - gap_r) / 0.22, -30.0, 3.0)) * r_val_kb)[..., None] * u_away_r, axis=-2)
        else:
            cpa_r = 0.0
            body_r = 0.0

        if n_h > 0:
            dh = pos[..., None, :] - nb_pos_tb[step_idx]
            dist_h = np.linalg.norm(dh, axis=-1)
            u_away_h = dh / np.maximum(dist_h[..., None], 1e-9)
            gap_h = dist_h - min_gap_h
            rel_vh = vel[..., None, :] - nb_vel_b
            v2_h = np.sum(rel_vh * rel_vh, axis=-1)
            dot_h = np.sum(dh * rel_vh, axis=-1)
            tcpa_h = np.clip(-dot_h / np.maximum(v2_h, 1e-6), 0.0, 1.4)
            clos_h = (dot_h < -1e-4) & nh_valid_b
            rcpa_h = dh + tcpa_h[..., None] * rel_vh
            dcpa_h = np.linalg.norm(rcpa_h, axis=-1)
            rvn_h = np.linalg.norm(rel_vh, axis=-1)
            perp_h = np.stack([rel_vh[..., 1], -rel_vh[..., 0]], axis=-1) / np.maximum(rvn_h[..., None], 1e-9)
            dirc_h = np.where((dcpa_h > 0.05)[..., None], rcpa_h / np.maximum(dcpa_h[..., None], 1e-9), perp_h)
            gcpa_h = np.maximum(0.0, dcpa_h - min_gap_h)
            w_cpa_h = (
                np.exp(-0.5 * (gcpa_h / 0.80) ** 2 - tcpa_h / 0.8)
                * np.clip(-dot_h / np.maximum(dist_h, 0.2), 0.0, 2.0)
                * clos_h
            )
            cpa_h = np.sum(w_cpa_h[..., None] * dirc_h, axis=-2)
            human_f = np.sum((np.exp(np.clip(-gap_h / 0.55, -30.0, 3.0)) * nh_valid_b)[..., None] * u_away_h, axis=-2)
        else:
            cpa_h = 0.0
            human_f = 0.0

        # Wall repulsion
        ds_w = np.stack([
            pos[..., 0] - bounds_s[..., 0],
            bounds_s[..., 1] - pos[..., 0],
            pos[..., 1] - bounds_s[..., 2],
            bounds_s[..., 3] - pos[..., 1],
        ], axis=-1)
        nearest_w = np.argmin(ds_w, axis=-1)
        d_wall = np.take_along_axis(ds_w, nearest_w[..., None], axis=-1)[..., 0]
        wall = np.exp(np.clip(-(d_wall - PERSON_RADIUS) / 0.35, -30.0, 4.0))[..., None] * wall_normals[nearest_w]

        a_env = (
            cpa_r_gain_s * cpa_r
            + cpa_h_gain_s * cpa_h
            + body_gain_s * body_r
            + human_gain_s * human_f
            + wall_gain_s * wall
        )

        acc = _clip_vec(lam_s * (v_star_clipped - vel) + a_env, 3.0)
        pos_next = pos + DT * vel + psi2_s * acc
        vel_next = vel + psi1_s * acc

        if not deterministic:
            # Broadcast CRN noise across all K actions and modes on identical pedestrian/particle!
            z_step = noise[step_idx, slot_peds]  # (B, M_p, 2, 2)
            z1 = z_step[None, :, :, 0, :]        # (1, B, M_p, 2)
            z2 = z_step[None, :, :, 1, :]
            spd_cur = np.linalg.norm(vel, axis=-1)
            moving = spd_cur >= 0.1
            sc0 = np.where(moving, spar_s, siso_s)
            sc1 = np.where(moving, sperp_s, siso_s)
            scale = np.stack([sc0, sc1], axis=-1)
            dv_loc = scale * (sv_s * z1)
            dp_loc = scale * (rho_s * z1 + spc_s * z2)
            tx = np.where(moving, vel[..., 0] / np.maximum(spd_cur, 1e-9), 1.0)
            ty = np.where(moving, vel[..., 1] / np.maximum(spd_cur, 1e-9), 0.0)
            dv_n = np.stack([tx * dv_loc[..., 0] - ty * dv_loc[..., 1],
                             ty * dv_loc[..., 0] + tx * dv_loc[..., 1]], axis=-1)
            dp_n = np.stack([tx * dp_loc[..., 0] - ty * dp_loc[..., 1],
                             ty * dp_loc[..., 0] + tx * dp_loc[..., 1]], axis=-1)
            pos_next = pos_next + dp_n
            vel_next = vel_next + dv_n

        vel = _clip_vec(vel_next, 1.6)
        pos = _project_bounds(pos_next, bounds_s)
        paths_slot[:, :, :, step_idx, :] = pos
        vels_slot[:, :, :, step_idx, :] = vel

    if dense_slots:
        return (
            paths_slot.reshape(k_actions, 5, n_peds, m_p, steps, 2),
            vels_slot.reshape(k_actions, 5, n_peds, m_p, steps, 2),
        )

    paths_out = np.zeros((k_actions, 5, n_peds, m_p, steps, 2), dtype=float)
    vels_out = np.zeros((k_actions, 5, n_peds, m_p, steps, 2), dtype=float)
    paths_out[:, slot_modes, slot_peds] = paths_slot
    vels_out[:, slot_modes, slot_peds] = vels_slot
    return paths_out, vels_out


class ActionConditionalSDE:
    """Five-mode AG-R1 / M2-Stage2 trajectory predictor with 4D batch tensor acceleration."""

    def __init__(self, document):
        self.document = document
        self.family = document["family"]
        if self.family not in ("ag_r1_action_sde", "ag_r1_stage2_action_sde"):
            raise ValueError(f"unsupported SDE model family: {self.family}")
        self.modes = document["modes"]
        for m in MODES_5:
            if m not in self.modes:
                raise ValueError(f"missing 5-mode entry: {m}")
        self.conformal = document.get("conformal_radii", {})
        self._mode_tables = _build_mode_tables(self.modes)
        r90_dict = self.conformal.get("r90", {})
        self._r90_20 = np.stack([
            np.asarray(r90_dict.get(m_name, np.zeros(20)), dtype=float)[:20]
            for m_name in MODES_5
        ], axis=0)

    @classmethod
    def from_file(cls, path=None):
        model = MODEL_DIR.joinpath("ag_r1_action_sde.json") if path is None else Path(path)
        with model.open(encoding="utf-8") as stream:
            return cls(json.load(stream))

    def _normalize_belief(self, mode_or_belief):
        if isinstance(mode_or_belief, (str, int, np.integer)):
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

    def normalize_belief_matrix(self, beliefs, n_peds: int) -> np.ndarray:
        arr = np.asarray(beliefs, dtype=float)
        if arr.ndim == 1:
            b1 = self._normalize_belief(arr)
            return np.broadcast_to(b1[None, :], (n_peds, 5)).copy()
        if arr.shape != (n_peds, 5):
            raise ValueError(f"Expected beliefs shape ({n_peds}, 5), got {arr.shape}")
        if not np.all(np.isfinite(arr)) or np.any(arr < -1e-9):
            raise ValueError("invalid 5-mode belief matrix")
        arr = np.clip(arr, 0.0, None)
        s = arr.sum(axis=-1, keepdims=True)
        if np.any(s <= 0.0):
            raise ValueError("belief rows must have positive sum")
        return arr / s

    def predict(self, origin_state, mode_or_belief, *, robot_plan=None, steps=20,
                particles=64, seed=0, noise=None):
        """Predict up to 2 s for one pedestrian (100% compatible with frozen AG-R1 API)."""
        if not 1 <= steps <= 20 or particles < 1:
            raise ValueError("AG-R1 supports 1..20 steps and at least one particle")
        belief = self._normalize_belief(mode_or_belief)
        if noise is None:
            noise = np.random.default_rng(seed).normal(size=(steps, 1, particles, 2, 2))
        elif noise.shape != (steps, 1, particles, 2, 2):
            raise ValueError(f"noise shape mismatch: {noise.shape}")

        active_mask = (belief > 1e-6)[:, None]  # (5, 1)
        paths_k5, vels_k5 = rollout_action_sde_batch_tensor(
            [origin_state], [robot_plan], self.modes,
            noise=noise, steps=steps, particles=particles,
            active_mode_mask=active_mask,
        )
        active = [i for i, w in enumerate(belief) if w > 1e-6]
        if len(active) == 1:
            k = active[0]
            mode_name = MODES_5[k]
            paths = paths_k5[0, k, 0]
            vels = vels_k5[0, k, 0]
            mean = paths.mean(axis=0)
            r90 = np.asarray(self.conformal.get("r90", {}).get(mode_name, np.zeros(steps)), dtype=float)[:steps]
            r95 = np.asarray(self.conformal.get("r95", {}).get(mode_name, np.zeros(steps)), dtype=float)[:steps]
        else:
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
                pk = paths_k5[0, k, 0]
                vk = vels_k5[0, k, 0]
                mean += belief[k] * pk.mean(axis=0)
                if mode_name in self.conformal.get("r90", {}):
                    r90 += belief[k] * np.asarray(self.conformal["r90"][mode_name], dtype=float)[:steps]
                    r95 += belief[k] * np.asarray(self.conformal["r95"][mode_name], dtype=float)[:steps]
                cnt = int(counts[k])
                if cnt > 0:
                    sampled_p.append(pk[cursor:cursor + cnt])
                    sampled_v.append(vk[cursor:cursor + cnt])
                    cursor += cnt
            paths = np.concatenate(sampled_p, axis=0)
            vels = np.concatenate(sampled_v, axis=0)

        q05 = np.quantile(paths, 0.05, axis=0)
        q95 = np.quantile(paths, 0.95, axis=0)

        clearance = None
        right = robot_plan.right_endpoints(steps) if robot_plan is not None else None
        if right is not None and right.shape[1] > 0:
            diff = paths[:, :, None, :] - right[None, :, :, :]
            gaps = np.linalg.norm(diff, axis=-1) - (PERSON_RADIUS + ROBOT_RADIUS)
            min_gap_per_particle = gaps.min(axis=(1, 2))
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

    def predict_batch_actions(
        self,
        origin_states: Sequence[dict],
        beliefs: np.ndarray,
        candidate_plans: Sequence[RobotPlan | None],
        *,
        steps: int = 20,
        particles: int = 16,
        seed: int = 0,
        noise: np.ndarray | None = None,
        deterministic: bool = False,
        dense_all_modes: bool = False,
    ) -> dict:
        """Single-call vectorized multi-action, multi-pedestrian, 5-mode rollout for 10 Hz planning.

        Returns:
          paths_k5nm:  (K, 5, N, M_p, steps, 2)
          vels_k5nm:   (K, 5, N, M_p, steps, 2)
          mean_kn:     (K, N, steps, 2) posterior-weighted mean trajectories
          beliefs:     (N, 5) normalized mode posteriors
          conformal_r90: (N, steps) posterior-weighted 90% conformal radii
        """
        n_peds = len(origin_states)
        norm_b = self.normalize_belief_matrix(beliefs, n_peds)  # (N, 5)
        if not deterministic and noise is None:
            noise = np.random.default_rng(seed).normal(size=(steps, n_peds, particles, 2, 2))
        active_mask = None if dense_all_modes else (norm_b.T > 1e-6)  # (5, N)

        paths_k5, vels_k5 = rollout_action_sde_batch_tensor(
            origin_states,
            candidate_plans,
            self.modes,
            noise=noise,
            steps=steps,
            particles=particles,
            deterministic=deterministic,
            active_mode_mask=active_mask,
            _mode_tables=self._mode_tables,
        )
        # Posterior-weighted mean over modes & particles: (K, N, steps, 2)
        mode_mean = paths_k5.mean(axis=3)  # (K, 5, N, steps, 2)
        mean_kn = np.einsum("nm,kmnht->knht", norm_b, mode_mean)

        r90_mat = self._r90_20[:, :steps] if steps <= self._r90_20.shape[1] else np.stack([
            np.asarray(self.conformal.get("r90", {}).get(m_name, np.zeros(steps)), dtype=float)[:steps]
            for m_name in MODES_5
        ], axis=0)
        conf_r90 = norm_b @ r90_mat  # (N, steps)

        return dict(
            paths=paths_k5,
            velocities=vels_k5,
            mean=mean_kn,
            beliefs=norm_b,
            conformal_r90=conf_r90,
        )

    def compare_candidate_actions(self, origin_state, mode_or_belief, candidate_plans,
                                  *, steps=20, particles=64, seed=0, compute_pairwise=True):
        """Vectorized single-kernel CRN comparison across arbitrary K candidate plans.

        Numerically identical (< 1e-12) to sequential `predict()` calls under the same seed,
        while running ~10-25x faster via `rollout_action_sde_batch_tensor`.
        """
        if not candidate_plans:
            raise ValueError("candidate_plans must be non-empty")
        belief = self._normalize_belief(mode_or_belief)
        shared_noise = np.random.default_rng(seed).normal(size=(steps, 1, particles, 2, 2))

        names = list(candidate_plans.keys())
        plan_list = [candidate_plans[n] for n in names]
        active = [i for i, w in enumerate(belief) if w > 1e-6]
        active_mask = (belief > 1e-6)[:, None]

        paths_k5, vels_k5 = rollout_action_sde_batch_tensor(
            [origin_state], plan_list, self.modes,
            noise=shared_noise, steps=steps, particles=particles,
            active_mode_mask=active_mask,
        )

        # Precompute mode-weighted conformal radii once
        r90 = np.zeros(steps, dtype=float)
        r95 = np.zeros(steps, dtype=float)
        for k_m in active:
            m_name = MODES_5[k_m]
            if m_name in self.conformal.get("r90", {}):
                r90 += belief[k_m] * np.asarray(self.conformal["r90"][m_name], dtype=float)[:steps]
                r95 += belief[k_m] * np.asarray(self.conformal["r95"][m_name], dtype=float)[:steps]

        counts = np.floor(belief * particles).astype(int)
        rem = particles - int(counts.sum())
        if rem > 0:
            order = np.argsort(-(belief * particles - counts))
            for idx in order[:rem]:
                counts[idx] += 1

        results = {}
        mode_belief_dict = dict(zip(MODES_5, map(float, belief)))
        if len(active) == 1:
            k_m = active[0]
            all_paths = paths_k5[:, k_m, 0]       # (K, M_p, steps, 2)
            all_vels = vels_k5[:, k_m, 0]
            all_means = all_paths.mean(axis=1)    # (K, steps, 2)
        else:
            sampled_p = []
            sampled_v = []
            cursor = 0
            all_means = np.zeros((len(names), steps, 2), dtype=float)
            for k_m in active:
                pk = paths_k5[:, k_m, 0]
                vk = vels_k5[:, k_m, 0]
                all_means += belief[k_m] * pk.mean(axis=1)
                cnt = int(counts[k_m])
                if cnt > 0:
                    sampled_p.append(pk[:, cursor:cursor + cnt])
                    sampled_v.append(vk[:, cursor:cursor + cnt])
                    cursor += cnt
            all_paths = np.concatenate(sampled_p, axis=1)
            all_vels = np.concatenate(sampled_v, axis=1)

        # Single vectorized quantile call across all K actions simultaneously!
        all_q = np.quantile(all_paths, [0.05, 0.95], axis=1)  # (2, K, steps, 2)

        for a_idx, name in enumerate(names):
            plan = plan_list[a_idx]
            paths = all_paths[a_idx]
            vels = all_vels[a_idx]
            mean = all_means[a_idx]
            q05 = all_q[0, a_idx]
            q95 = all_q[1, a_idx]

            clearance = None
            right = plan.right_endpoints(steps) if plan is not None else None
            if right is not None and right.shape[1] > 0:
                diff = paths[:, :, None, :] - right[None, :, :, :]
                gaps = np.sqrt(np.sum(diff * diff, axis=-1)) - (PERSON_RADIUS + ROBOT_RADIUS)
                min_gap_per_particle = gaps.min(axis=(1, 2))
                clearance = dict(
                    expected_min_gap_m=float(min_gap_per_particle.mean()),
                    p05_min_gap_m=float(np.quantile(min_gap_per_particle, 0.05)),
                    violation_prob_02m=float(np.mean(min_gap_per_particle < 0.2)),
                    violation_prob_00m=float(np.mean(min_gap_per_particle < 0.0)),
                )

            results[name] = dict(
                family=self.family,
                mode_belief=mode_belief_dict,
                mean=mean,
                paths=paths,
                velocities=vels,
                q05=q05,
                q95=q95,
                conformal_r90=r90.copy(),
                conformal_r95=r95.copy(),
                clearance=clearance,
                robot_input="candidate_plan" if plan is not None else "causal_arc_extrapolation",
            )

        pairwise = {}
        if compute_pairwise:
            for i in range(len(names)):
                for j in range(i + 1, len(names)):
                    a, b_name = names[i], names[j]
                    dp = results[a]["paths"] - results[b_name]["paths"]
                    pairwise[f"{a}_minus_{b_name}"] = dict(
                        mean_delta=dp.mean(axis=0),
                        q05_delta=np.quantile(dp, 0.05, axis=0),
                        q95_delta=np.quantile(dp, 0.95, axis=0),
                        endpoint_norm_m=float(np.linalg.norm(dp[:, -1, :].mean(axis=0))),
                    )
        return dict(actions=results, pairwise=pairwise)


def load_default_sde_predictor(path=None):
    """Load AG-R1 / M2-Stage2 SDE predictor."""
    return ActionConditionalSDE.from_file(path)
