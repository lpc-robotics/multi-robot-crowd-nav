"""Module III (Eq. 100-127 & 159-168 V2.1): Hybrid Lagrangian-Eulerian RKHS 5-Mode Crowd Field.

Bridges the 4D phase-space Kramers-Fokker-Planck-Master kinetic equation:
  d_t f_k + v . grad_x f_k + div_v(A_k f_k) = 0.5 div_v(Sigma_k grad_v f_k) + sum_{l!=k}(lambda_{lk} f_l - lambda_{kl} f_k)
to an online, real-time (< 1 ms) mode-resolved crowd field representation:
  rho_{i,k,h}(x; U) = rho_{i,k,h}^{vis}(x; U) + rho_{i,k,h}^{occ}(x)

Key capabilities:
1. Visible Lagrangian 2nd-order particle Gaussian kernel density field rho^{vis}, momentum flux J^{vis},
   and scalar kinetic speed density S^{vis} (eliminating 1st-order PDE opposing-stream cancellation!).
2. Exact closed-form RKHS Gaussian reproducing integrals in O(N * M_p * H):
   - Corridor Gaussian-tube passage burden functional: int K_{sigma_P}(q - x) rho(x) dx = sum K_{sqrt(sigma_P^2+sigma^2)}(q - p)
   - Rectangular corridor occupancy functional via exact 2D erf() integration
   - Free-field L2^2 disturbance functional via closed-form RKHS Gram inner product <K_sigma, K_sigma>_{L2}
3. Local 12x12 m ROI occlusion residual Eulerian assimilation (OcclusionResidualROI) with conservative
   upwind advection-diffusion, CTMC mode relaxation, and visible-cone extinction (preventing double counting).
4. Built-in comparison baselines:
   - FirstOrderGridFokkerPlanckPDE (demonstrating counter-flow velocity cancellation & grid diffusion)
   - ModeAgnosticSingleDensityField (homogeneous single-density baseline without 5-mode differentiation)
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np
from scipy.linalg import expm
from scipy.special import erf

from .. import MODES_5
from ..module_i.perception_firewall import ray_occluded_by_walls

# Mode-dependent corridor passage traversal weights c_k^{pass} (Eq. 159-V2)
# Pass, Surprised (stationary blocker), Curious (sticky follower), Scared (high social penalty), Threatening (front blocker)
DEFAULT_PASSAGE_WEIGHTS = np.array([1.0, 1.45, 1.25, 1.80, 1.75], dtype=float)
# Unfavorable induced-mode social burden weights c_k^{burden} (Pass=0, Surprised=0.4, Curious=0.15, Scared=1.5, Threatening=0.9)
DEFAULT_BURDEN_WEIGHTS = np.array([0.0, 0.40, 0.15, 1.50, 0.90], dtype=float)


@dataclass(frozen=True)
class CorridorBox:
    """Axis-aligned or oriented downstream corridor region Omega_B."""
    xmin: float
    xmax: float
    ymin: float
    ymax: float
    name: str = "Omega_B"

    def contains(self, pts: np.ndarray) -> np.ndarray:
        p = np.asarray(pts, dtype=float)
        return (
            (p[..., 0] >= self.xmin) & (p[..., 0] <= self.xmax)
            & (p[..., 1] >= self.ymin) & (p[..., 1] <= self.ymax)
        )

    @property
    def area(self) -> float:
        return max(0.0, (self.xmax - self.xmin) * (self.ymax - self.ymin))

    def centerline_anchors(self, n_anchors: int = 8) -> np.ndarray:
        cx = np.linspace(self.xmin, self.xmax, n_anchors)
        cy = np.linspace(self.ymin, self.ymax, n_anchors)
        if (self.xmax - self.xmin) >= (self.ymax - self.ymin):
            return np.column_stack([cx, np.full(n_anchors, 0.5 * (self.ymin + self.ymax))])
        return np.column_stack([np.full(n_anchors, 0.5 * (self.xmin + self.xmax)), cy])


def gaussian_kernel_2d(xy_query: np.ndarray, centers: np.ndarray, sigma: float) -> np.ndarray:
    """Normalized 2D isotropic Gaussian kernel K_sigma(x - c) = (2*pi*sigma^2)^-1 exp(-||x-c||^2/(2*sigma^2)).

    Uses BLAS GEMM identity ||x - c||^2 = ||c||^2 + ||x||^2 - 2 c.x to avoid O(..., G, 2) memory bloat.
    xy_query: (G, 2)
    centers:  (..., 2)
    Returns:  (..., G)
    """
    sig2 = max(1e-8, float(sigma) ** 2)
    norm_const = 1.0 / (2.0 * math.pi * sig2)
    q = np.asarray(xy_query, dtype=float).reshape(-1, 2)
    c = np.asarray(centers, dtype=float)
    lead_shape = c.shape[:-1]
    c_flat = c.reshape(-1, 2)
    q_norm2 = np.sum(q * q, axis=-1)          # (G,)
    c_norm2 = np.sum(c_flat * c_flat, axis=-1)  # (M,)
    d2 = np.maximum(0.0, c_norm2[:, None] + q_norm2[None, :] - 2.0 * (c_flat @ q.T))
    out = norm_const * np.exp(-0.5 * d2 / sig2)
    return out.reshape(*lead_shape, len(q))


def rkhs_gaussian_box_integral(centers: np.ndarray, sigma: float, box: CorridorBox) -> np.ndarray:
    """Exact closed-form integral int_{[xmin,xmax]x[ymin,ymax]} K_sigma(x - c) dx via 2D erf.

    centers: (..., 2)
    Returns: (...) exact mass inside box in [0, 1].
    """
    inv_s = 1.0 / (math.sqrt(2.0) * max(1e-5, float(sigma)))
    cx = centers[..., 0]
    cy = centers[..., 1]
    ix = 0.5 * (erf((box.xmax - cx) * inv_s) - erf((box.xmin - cx) * inv_s))
    iy = 0.5 * (erf((box.ymax - cy) * inv_s) - erf((box.ymin - cy) * inv_s))
    return np.maximum(0.0, ix * iy)


class OcclusionResidualROI:
    """12x12 m local ROI coarse Eulerian assimilation for recently occluded tracks (Eq. 118-124-V2).

    Maintains a conservative 2D grid (default 24x24 cells, dx = 0.5 m) centered around the ego robot.
    - Injects short-memory mass packets when tracked pedestrians become occluded behind walls/obstacles.
    - Extinguishes mass inside currently visible lines-of-sight to strictly prevent double counting.
    - Propagates residual 5-mode density forward h = 1..H steps via conservative zero-flux upwind
      advection-diffusion + CTMC mode transition relaxation.
    """

    def __init__(
        self,
        roi_size_m: float = 12.0,
        grid_cells: int = 24,
        diffusion_m2s: float = 0.08,
        memory_tau_s: float = 4.0,
        ctmc_Q: np.ndarray | None = None,
    ):
        self.roi_size_m = float(roi_size_m)
        self.grid_cells = int(grid_cells)
        self.dx = self.roi_size_m / self.grid_cells
        self.cell_area = self.dx * self.dx
        self.diffusion = float(diffusion_m2s)
        self.memory_tau_s = float(memory_tau_s)
        if ctmc_Q is None:
            # Mild relaxation toward Pass (mode 0) when unobserved in occlusion
            q = np.zeros((5, 5), dtype=float)
            for k in range(1, 5):
                q[k, 0] = 0.25
                q[k, k] = -0.25
            self.ctmc_Q = q
        else:
            self.ctmc_Q = np.asarray(ctmc_Q, dtype=float)
        self._step_P = expm(0.1 * self.ctmc_Q)
        self._tracks: dict[int, dict] = {}

    def reset(self):
        self._tracks.clear()

    def update_tracks(
        self,
        stamp_s: float,
        ped_ids: Sequence[int],
        visible_mask: np.ndarray,
        occluded_mask: np.ndarray,
        obs_xy: np.ndarray,
        est_vel: np.ndarray,
        mode_beliefs: np.ndarray,
    ):
        """Assimilate current 10 Hz firewall frame: record visible states & activate occluded memory."""
        for slot, pid in enumerate(ped_ids):
            pid = int(pid)
            if visible_mask[slot] and np.all(np.isfinite(obs_xy[slot])):
                self._tracks[pid] = dict(
                    last_stamp=float(stamp_s),
                    pos=obs_xy[slot].copy(),
                    vel=est_vel[slot].copy(),
                    belief=mode_beliefs[slot].copy(),
                    currently_occluded=False,
                )
            elif pid in self._tracks:
                age = float(stamp_s - self._tracks[pid]["last_stamp"])
                if age <= 2.5 * self.memory_tau_s and (occluded_mask[slot] or age <= self.memory_tau_s):
                    self._tracks[pid]["currently_occluded"] = True
                elif age > 2.5 * self.memory_tau_s:
                    self._tracks.pop(pid, None)

    def build_horizon_grid(
        self,
        stamp_s: float,
        ego_xy: np.ndarray,
        *,
        steps: int = 20,
        dt: float = 0.1,
        sigma_init: float = 0.55,
        sensor_range_m: float = 12.0,
        fov_deg: float = 360.0,
        ego_yaw: float = 0.0,
        wall_segments: np.ndarray | None = None,
    ) -> dict:
        """Precompute 12x12 m ROI residual density rho^{occ}_{k,h} over h = 0..steps-1 (once per 10 Hz cycle)."""
        ego_p = np.asarray(ego_xy, dtype=float).reshape(2)
        half = 0.5 * self.roi_size_m
        xs = ego_p[0] - half + (np.arange(self.grid_cells) + 0.5) * self.dx
        ys = ego_p[1] - half + (np.arange(self.grid_cells) + 0.5) * self.dx
        gx, gy = np.meshgrid(xs, ys, indexing="ij")  # (G, G)
        centers = np.stack([gx.ravel(), gy.ravel()], axis=-1)  # (G^2, 2)

        # Compute visible-cone extinction mask on ROI grid (zero out cells currently visible to ego!)
        rel = centers - ego_p[None, :]
        dist = np.linalg.norm(rel, axis=-1)
        in_cone = dist <= sensor_range_m
        if fov_deg < 360.0 - 1e-6:
            ang = np.abs(np.degrees(np.arctan2(np.sin(np.arctan2(rel[:, 1], rel[:, 0]) - ego_yaw),
                                               np.cos(np.arctan2(rel[:, 1], rel[:, 0]) - ego_yaw))))
            in_cone = in_cone & (ang <= 0.5 * fov_deg)
        if wall_segments is not None and len(wall_segments) > 0:
            occ_cells = ray_occluded_by_walls(ego_p, centers, wall_segments)
            vis_cells = in_cone & (~occ_cells)
        else:
            vis_cells = in_cone
        extinct_mask = (~vis_cells).reshape(self.grid_cells, self.grid_cells)

        rho_0 = np.zeros((5, self.grid_cells, self.grid_cells), dtype=float)
        vx_grid = np.zeros((self.grid_cells, self.grid_cells), dtype=float)
        vy_grid = np.zeros((self.grid_cells, self.grid_cells), dtype=float)
        w_vel = np.zeros((self.grid_cells, self.grid_cells), dtype=float)

        has_occ = False
        for tr in self._tracks.values():
            if not tr.get("currently_occluded", False):
                continue
            age = max(0.0, float(stamp_s - tr["last_stamp"]))
            weight = math.exp(-age / max(0.2, self.memory_tau_s))
            if weight < 0.03:
                continue
            p_est = tr["pos"] + age * tr["vel"]
            k_spatial = gaussian_kernel_2d(centers, p_est, sigma_init + 0.15 * age).reshape(self.grid_cells, self.grid_cells)
            # Apply visible-cone extinction & normalize to preserve exact discounted mass inside occluded shadow
            k_occ = k_spatial * extinct_mask
            mass_raw = float(k_occ.sum()) * self.cell_area
            if mass_raw > 1e-6:
                k_occ *= (weight / mass_raw)
                has_occ = True
                for k_m in range(5):
                    rho_0[k_m] += tr["belief"][k_m] * k_occ
                vx_grid += k_occ * float(tr["vel"][0])
                vy_grid += k_occ * float(tr["vel"][1])
                w_vel += k_occ

        horizon_rho = np.zeros((steps, 5, self.grid_cells, self.grid_cells), dtype=float)
        if not has_occ:
            return dict(grid_x=xs, grid_y=ys, centers=centers, rho=horizon_rho, dx=self.dx, has_occlusion=False)

        vx = np.where(w_vel > 1e-8, vx_grid / np.maximum(w_vel, 1e-8), 0.0)
        vy = np.where(w_vel > 1e-8, vy_grid / np.maximum(w_vel, 1e-8), 0.0)

        cur = rho_0
        alpha_diff = min(0.20, self.diffusion * dt / (self.dx * self.dx))
        for h in range(steps):
            # 1) Conservative zero-flux finite-volume upwind advection + diffusion
            nxt = cur.copy()
            # X-fluxes across interior faces i+1/2 (i = 0..G-2)
            vx_face = 0.5 * (vx[:-1, :] + vx[1:, :])
            fx_adv = np.where(vx_face[None] >= 0.0, vx_face[None] * cur[:, :-1, :], vx_face[None] * cur[:, 1:, :])
            fx_dif = -self.diffusion * (cur[:, 1:, :] - cur[:, :-1, :]) / self.dx
            fx = (fx_adv + fx_dif) * (dt / self.dx)
            nxt[:, :-1, :] -= fx
            nxt[:, 1:, :] += fx

            # Y-fluxes across interior faces j+1/2 (j = 0..G-2)
            vy_face = 0.5 * (vy[:, :-1] + vy[:, 1:])
            fy_adv = np.where(vy_face[None] >= 0.0, vy_face[None] * cur[:, :, :-1], vy_face[None] * cur[:, :, 1:])
            fy_dif = -self.diffusion * (cur[:, :, 1:] - cur[:, :, :-1]) / self.dx
            fy = (fy_adv + fy_dif) * (dt / self.dx)
            nxt[:, :, :-1] -= fy
            nxt[:, :, 1:] += fy

            nxt = np.maximum(0.0, nxt)
            # Renormalize strictly if numerical clipping altered total mass by >1e-12
            sum_before = float(cur.sum())
            sum_after = float(nxt.sum())
            if sum_after > 1e-12:
                nxt *= (sum_before / sum_after)

            # 2) Mode transition relaxation via row-stochastic CTMC matrix _step_P (rho_next_k = sum_l rho_l * P_{l,k})
            cur = np.einsum("lk,lij->kij", self._step_P, nxt)
            horizon_rho[h] = cur

        return dict(grid_x=xs, grid_y=ys, centers=centers, rho=horizon_rho, dx=self.dx, has_occlusion=True)


class HybridRKHSCrowdField:
    """Module III V2.1 Hybrid Lagrangian-Eulerian RKHS 5-Mode Crowd Field."""

    def __init__(
        self,
        sigma_kernel: float = 0.45,
        sigma_corridor: float = 0.65,
        passage_weights: np.ndarray = DEFAULT_PASSAGE_WEIGHTS,
        burden_weights: np.ndarray = DEFAULT_BURDEN_WEIGHTS,
        ctmc_Q: np.ndarray | None = None,
    ):
        self.sigma = float(sigma_kernel)
        self.sigma_corridor = float(sigma_corridor)
        self.passage_weights = np.asarray(passage_weights, dtype=float)
        self.burden_weights = np.asarray(burden_weights, dtype=float)
        self.ctmc_Q = np.asarray(ctmc_Q, dtype=float) if ctmc_Q is not None else None
        self._ctmc_powers: np.ndarray | None = None
        if self.ctmc_Q is not None:
            p1 = expm(0.1 * self.ctmc_Q)
            pw = [np.linalg.matrix_power(p1, h + 1) for h in range(30)]
            self._ctmc_powers = np.stack(pw, axis=0)  # (30, 5, 5)

    def propagate_beliefs(self, origin_beliefs: np.ndarray, steps: int = 20) -> np.ndarray:
        """Propagate origin 5-mode posteriors (N, 5) across h=1..steps -> (steps, N, 5)."""
        b0 = np.asarray(origin_beliefs, dtype=float)
        if self._ctmc_powers is None or steps > len(self._ctmc_powers):
            return np.broadcast_to(b0[None, :, :], (steps, len(b0), 5)).copy()
        return np.einsum("ni,hij->hnj", b0, self._ctmc_powers[:steps])

    def evaluate_grid(
        self,
        xy_grid: np.ndarray,
        paths_k5nm: np.ndarray,
        vels_k5nm: np.ndarray,
        origin_beliefs: np.ndarray,
        *,
        action_idx: int = 0,
        step_idx: int = 9,
        occ_roi: dict | None = None,
    ) -> dict:
        """Evaluate 5-mode density rho_k(x), momentum flux J_k(x), and scalar speed density S_k(x) on query points.

        xy_grid:    (G, 2) query coordinates.
        paths_k5nm: (K, 5, N, M_p, H, 2) from ActionConditionalSDE.predict_batch_actions.
        vels_k5nm:  (K, 5, N, M_p, H, 2).
        origin_beliefs: (N, 5).
        """
        pts_q = np.asarray(xy_grid, dtype=float).reshape(-1, 2)
        n_g = len(pts_q)
        p_mn = paths_k5nm[action_idx, :, :, :, step_idx, :]  # (5, N, M_p, 2)
        v_mn = vels_k5nm[action_idx, :, :, :, step_idx, :]   # (5, N, M_p, 2)
        n_modes, n_peds, m_p, _ = p_mn.shape
        if n_peds == 0:
            z5 = np.zeros((5, n_g), dtype=float)
            z52 = np.zeros((5, n_g, 2), dtype=float)
            return dict(rho=z5, J=z52, speed_density=z5, total_rho=np.zeros(n_g))

        pi_h = self.propagate_beliefs(origin_beliefs, steps=step_idx + 1)[step_idx]  # (N, 5)
        rho = np.zeros((5, n_g), dtype=float)
        J = np.zeros((5, n_g, 2), dtype=float)
        S = np.zeros((5, n_g), dtype=float)

        inv_mp = 1.0 / float(m_p)
        for k_m in range(5):
            w_n = pi_h[:, k_m]  # (N,)
            active_n = w_n > 1e-6
            if not np.any(active_n):
                continue
            p_act = p_mn[k_m, active_n]  # (N_act, M_p, 2)
            v_act = v_mn[k_m, active_n]  # (N_act, M_p, 2)
            spd_act = np.linalg.norm(v_act, axis=-1)  # (N_act, M_p)
            kern = gaussian_kernel_2d(pts_q, p_act, self.sigma)  # (N_act, M_p, G)
            wk = (w_n[active_n, None, None] * inv_mp) * kern     # (N_act, M_p, G)
            rho[k_m] = wk.sum(axis=(0, 1))
            S[k_m] = (wk * spd_act[:, :, None]).sum(axis=(0, 1))
            J[k_m, :, 0] = (wk * v_act[:, :, 0, None]).sum(axis=(0, 1))
            J[k_m, :, 1] = (wk * v_act[:, :, 1, None]).sum(axis=(0, 1))

        if occ_roi is not None and occ_roi.get("has_occlusion", False) and step_idx < len(occ_roi["rho"]):
            # Bilinear / nearest interpolation from 12x12 m ROI occlusion grid
            xs, ys, dx = occ_roi["grid_x"], occ_roi["grid_y"], occ_roi["dx"]
            ix = np.floor((pts_q[:, 0] - (xs[0] - 0.5 * dx)) / dx).astype(int)
            iy = np.floor((pts_q[:, 1] - (ys[0] - 0.5 * dx)) / dx).astype(int)
            in_b = (ix >= 0) & (ix < len(xs)) & (iy >= 0) & (iy < len(ys))
            if np.any(in_b):
                rho[:, in_b] += occ_roi["rho"][step_idx][:, ix[in_b], iy[in_b]]

        return dict(
            rho=rho,
            J=J,
            speed_density=S,
            total_rho=rho.sum(axis=0),
        )

    def closed_form_corridor_burden(
        self,
        corridor_points_th: np.ndarray,
        paths_k5nm: np.ndarray,
        origin_beliefs: np.ndarray,
        *,
        dt: float = 0.1,
        sigma_p: float | None = None,
        occ_roi: dict | None = None,
    ) -> dict:
        """Exact closed-form RKHS Gaussian convolution integral along corridor trajectory q_h (Eq. 159-160-V2).

        Uses reproducing identity: int_{R^2} K_{sigma_P}(q - x) K_sigma(x - p) dx = K_{sqrt(sigma_P^2 + sigma^2)}(q - p).
        Evaluates all K candidate actions simultaneously in O(K * N * M_p * H) with ZERO spatial grid error!

        corridor_points_th: (H, 2) or (K, H, 2) robot/peer corridor trajectory points.
        paths_k5nm:         (K, 5, N, M_p, H, 2).
        origin_beliefs:     (N, 5).
        Returns dict with per-action & per-step mode-weighted corridor burden and mode breakdown.
        """
        k_act, _, n_peds, m_p, steps, _ = paths_k5nm.shape
        sp = self.sigma_corridor if sigma_p is None else float(sigma_p)
        sigma_eff = math.sqrt(sp * sp + self.sigma * self.sigma)
        norm_c = 1.0 / (2.0 * math.pi * sigma_eff * sigma_eff)

        q = np.asarray(corridor_points_th, dtype=float)
        if q.ndim == 2:
            q = np.broadcast_to(q[None, :steps, :], (k_act, steps, 2))
        elif q.ndim != 3 or q.shape[1:] != (steps, 2) or (paths_k5nm.shape[0] not in (1, q.shape[0])):
            raise ValueError(f"corridor_points_th must be (H, 2) or (K, H, 2), got {q.shape}")
        k_act = max(q.shape[0], paths_k5nm.shape[0])

        k_act = max(q.shape[0], paths_k5nm.shape[0])
        if n_peds == 0:
            return dict(
                total_burden=np.zeros(k_act, dtype=float),
                unfavorable_burden=np.zeros(k_act, dtype=float),
                step_mode_integral=np.zeros((k_act, steps, 5), dtype=float),
                sigma_eff=sigma_eff,
            )

        pi_h = self.propagate_beliefs(origin_beliefs, steps=steps)  # (H, N, 5)
        # Active mode-pedestrian pruning: skip (mode, ped) slots whose horizon weight is identically zero
        slot_m, slot_n = np.nonzero(pi_h.max(axis=0).T > 1e-9)  # (S,), (S,)
        if len(slot_m) == 0:
            return dict(
                total_burden=np.zeros(k_act, dtype=float),
                unfavorable_burden=np.zeros(k_act, dtype=float),
                step_mode_integral=np.zeros((k_act, steps, 5), dtype=float),
                sigma_eff=sigma_eff,
            )
        p_act = paths_k5nm[:, slot_m, slot_n, :, :, :]  # (K_p, S, M_p, H, 2)
        diff = p_act - q[:, None, None, :, :]           # supports K_p == 1 broadcast against K!
        d2 = np.sum(diff * diff, axis=-1)               # (K, S, M_p, H)
        kern_mean = norm_c * np.exp(-0.5 * d2 / (sigma_eff * sigma_eff)).mean(axis=2)  # (K, S, H)
        w_hs = pi_h[:, slot_n, slot_m]                  # (H, S)
        weighted_ksh = kern_mean * w_hs.T[None, :, :]   # (K, S, H)
        step_mode = np.zeros((k_act, steps, 5), dtype=float)
        for k_m in range(5):
            sel = slot_m == k_m
            if np.any(sel):
                step_mode[:, :, k_m] = weighted_ksh[:, sel, :].sum(axis=1)

        if occ_roi is not None and occ_roi.get("has_occlusion", False):
            centers = occ_roi["centers"]  # (G^2, 2)
            area = occ_roi["dx"] ** 2
            occ_rho = occ_roi["rho"][:steps].reshape(steps, 5, -1)  # (H, 5, G^2)
            for h in range(steps):
                kq = gaussian_kernel_2d(centers, q[:, h, :], sp)  # (K, G^2)
                step_mode[:, h, :] += area * np.einsum("kg,mg->km", kq, occ_rho[h])

        weighted_step = step_mode @ self.passage_weights  # (K, H)
        total_burden = dt * weighted_step.sum(axis=1)     # (K,)
        unfav_burden = dt * (step_mode @ self.burden_weights).sum(axis=1)
        return dict(
            total_burden=total_burden,
            unfavorable_burden=unfav_burden,
            step_mode_integral=step_mode,
            sigma_eff=sigma_eff,
        )

    def closed_form_box_occupancy(
        self,
        box: CorridorBox,
        paths_k5nm: np.ndarray,
        origin_beliefs: np.ndarray,
        *,
        occ_roi: dict | None = None,
    ) -> dict:
        """Exact closed-form expected pedestrian count N_{Omega_B, k}(h) inside rectangular CorridorBox via 2D erf()."""
        k_act, _, n_peds, _, steps, _ = paths_k5nm.shape
        if n_peds == 0:
            z = np.zeros((k_act, steps, 5), dtype=float)
            return dict(mode_occupancy=z, total_occupancy=np.zeros((k_act, steps)), unfavorable_occupancy=np.zeros((k_act, steps)))

        pi_h = self.propagate_beliefs(origin_beliefs, steps=steps)  # (H, N, 5)
        slot_m, slot_n = np.nonzero(pi_h.max(axis=0).T > 1e-9)
        mode_occ = np.zeros((k_act, steps, 5), dtype=float)
        if len(slot_m) > 0:
            p_act = paths_k5nm[:, slot_m, slot_n, :, :, :]  # (K, S, M_p, H, 2)
            box_mass_s = rkhs_gaussian_box_integral(p_act, self.sigma, box).mean(axis=2)  # (K, S, H)
            w_hs = pi_h[:, slot_n, slot_m]  # (H, S)
            weighted_ksh = box_mass_s * w_hs.T[None, :, :]
            for k_m in range(5):
                sel = slot_m == k_m
                if np.any(sel):
                    mode_occ[:, :, k_m] = weighted_ksh[:, sel, :].sum(axis=1)

        if occ_roi is not None and occ_roi.get("has_occlusion", False):
            in_box = box.contains(occ_roi["centers"])
            if np.any(in_box):
                area = occ_roi["dx"] ** 2
                occ_flat = occ_roi["rho"][:steps].reshape(steps, 5, -1)[:, :, in_box]
                mode_occ += area * occ_flat.sum(axis=-1)[None, :, :]

        return dict(
            mode_occupancy=mode_occ,
            total_occupancy=mode_occ.sum(axis=-1),
            unfavorable_occupancy=mode_occ @ self.burden_weights,
        )

    def closed_form_l2_disturbance(
        self,
        paths_action_5nm: np.ndarray,
        paths_free_5nm: np.ndarray,
        origin_beliefs: np.ndarray,
        *,
        dt: float = 0.1,
    ) -> float:
        """Exact closed-form RKHS L2^2 disturbance ||rho^{vis}(U) - rho^{free}||_{L2(R^2)}^2 (Eq. 164-V2).

        Uses <K_sigma(. - p), K_sigma(. - p')>_{L2} = K_{sqrt(2)*sigma}(p - p').
        paths_action_5nm, paths_free_5nm: (5, N, M_p, H, 2).
        """
        _, n_peds, m_p, steps, _ = paths_action_5nm.shape
        if n_peds == 0:
            return 0.0
        sig_gram = math.sqrt(2.0) * self.sigma
        norm_g = 1.0 / (2.0 * math.pi * sig_gram * sig_gram)
        pi_h = self.propagate_beliefs(origin_beliefs, steps=steps)  # (H, N, 5)

        total_l2 = 0.0
        for h in range(steps):
            for k_m in range(5):
                w_n = pi_h[h, :, k_m]
                act = w_n > 1e-6
                if not np.any(act):
                    continue
                pa = paths_action_5nm[k_m, act, :, h, :].reshape(-1, 2)  # (S, 2)
                pf = paths_free_5nm[k_m, act, :, h, :].reshape(-1, 2)    # (S, 2)
                wa = np.repeat(w_n[act] / float(m_p), m_p)               # (S,)
                pts = np.concatenate([pa, pf], axis=0)
                wts = np.concatenate([wa, -wa], axis=0)
                diff = pts[:, None, :] - pts[None, :, :]
                gram = norm_g * np.exp(-0.5 * np.sum(diff * diff, axis=-1) / (sig_gram * sig_gram))
                val = float(wts @ gram @ wts)
                total_l2 += dt * max(0.0, val)
        return total_l2


class FirstOrderGridFokkerPlanckPDE:
    """Module III Baseline 1: 1st-Order Spatial Grid Coupled Fokker-Planck PDE (Original V1.0 Eq. 100-127).

    Solves d_t rho_k + div_x(rho_k * V_bar_k(x, t)) = D_k * laplacian(rho_k) + sum_l Q_{lk} rho_l
    on a 2D spatial finite-volume grid, where V_bar_k(x) is a single-valued spatial velocity field
    obtained from kernel-smoothed observed pedestrian velocities (+ robot radial push/pull).
    Reveals two structural pathologies:
      (a) Opposing counter-flows average V_bar -> 0 at crossing regions (velocity cancellation!);
      (b) Spatial upwind grid diffusion & O(5 * G_x * G_y * H) grid convolution cost.
    """

    def __init__(
        self,
        bounds: tuple[float, float, float, float] = (0.0, 30.0, 0.0, 23.0),
        dx: float = 0.5,
        sigma_init: float = 0.45,
        diffusion: float = 0.06,
        ctmc_Q: np.ndarray | None = None,
    ):
        self.bounds = bounds
        self.dx = float(dx)
        self.sigma_init = float(sigma_init)
        self.diffusion = float(diffusion)
        self.nx = int(round((bounds[1] - bounds[0]) / self.dx))
        self.ny = int(round((bounds[3] - bounds[2]) / self.dx))
        self.xs = bounds[0] + (np.arange(self.nx) + 0.5) * self.dx
        self.ys = bounds[2] + (np.arange(self.ny) + 0.5) * self.dx
        gx, gy = np.meshgrid(self.xs, self.ys, indexing="ij")
        self.centers = np.stack([gx.ravel(), gy.ravel()], axis=-1)
        self.cell_area = self.dx * self.dx
        self._step_P = expm(0.1 * ctmc_Q) if ctmc_Q is not None else np.eye(5)

    def rollout(
        self,
        ped_pos: np.ndarray,
        ped_vel: np.ndarray,
        origin_beliefs: np.ndarray,
        *,
        robot_positions_hr: np.ndarray | None = None,
        steps: int = 20,
        dt: float = 0.1,
    ) -> dict:
        """Evolve 5-mode 1st-order spatial Fokker-Planck PDE for H steps."""
        p0 = np.asarray(ped_pos, dtype=float)
        v0 = np.asarray(ped_vel, dtype=float)
        b0 = np.asarray(origin_beliefs, dtype=float)
        n_p = len(p0)

        rho_0 = np.zeros((5, self.nx, self.ny), dtype=float)
        j0_x = np.zeros((5, self.nx, self.ny), dtype=float)
        j0_y = np.zeros((5, self.nx, self.ny), dtype=float)

        for a in range(n_p):
            if not np.all(np.isfinite(p0[a])):
                continue
            k_sp = gaussian_kernel_2d(self.centers, p0[a], max(self.sigma_init, 0.7 * self.dx)).reshape(self.nx, self.ny)
            m_sum = float(k_sp.sum()) * self.cell_area
            if m_sum > 1e-8:
                k_sp /= m_sum
            for k_m in range(5):
                w = float(b0[a, k_m])
                if w <= 1e-6:
                    continue
                rho_0[k_m] += w * k_sp
                j0_x[k_m] += w * k_sp * float(v0[a, 0])
                j0_y[k_m] += w * k_sp * float(v0[a, 1])

        # Single-valued 1st-order Eulerian velocity closure V_bar_k(x) = J_k(x) / rho_k(x)!
        # (Opposing streams in the same mode cancel out: (+v + -v) / 2 = 0!)
        vx_base = np.where(rho_0 > 1e-6, j0_x / np.maximum(rho_0, 1e-6), 0.0)
        vy_base = np.where(rho_0 > 1e-6, j0_y / np.maximum(rho_0, 1e-6), 0.0)
        vx_base[1] *= 0.25  # Surprised damping

        horizon_rho = np.empty((steps, 5, self.nx, self.ny), dtype=float)
        horizon_J = np.empty((steps, 5, self.nx, self.ny, 2), dtype=float)
        cur = rho_0

        # Sub-step CFL safety for dx=0.5, vmax~1.6, dt=0.1 -> 2 sub-steps of 0.05s
        n_sub = max(1, int(math.ceil(1.8 * dt / self.dx)))
        dt_sub = dt / n_sub

        for h in range(steps):
            vx_k = vx_base.copy()
            vy_k = vy_base.copy()
            if robot_positions_hr is not None and h < len(robot_positions_hr):
                for r_xy in robot_positions_hr[h]:
                    if not np.all(np.isfinite(r_xy)):
                        continue
                    rel = self.centers - r_xy[None, :]
                    dist = np.linalg.norm(rel, axis=-1).reshape(self.nx, self.ny)
                    ux = (rel[:, 0].reshape(self.nx, self.ny)) / np.maximum(dist, 0.1)
                    uy = (rel[:, 1].reshape(self.nx, self.ny)) / np.maximum(dist, 0.1)
                    # Curious (2) / Threatening (4) mildly pulled toward robot; Scared (3) pushed away
                    pull = 0.45 * np.clip((dist - 1.5) / 2.0, -0.3, 1.0) * (dist < 6.0)
                    push = 0.75 * np.clip((3.5 - dist) / 2.5, 0.0, 1.0) * (dist < 4.5)
                    vx_k[2] -= pull * ux
                    vy_k[2] -= pull * uy
                    vx_k[4] -= 0.55 * pull * ux
                    vy_k[4] -= 0.55 * pull * uy
                    vx_k[3] += push * ux
                    vy_k[3] += push * uy

            for _ in range(n_sub):
                nxt = cur.copy()
                vxf = 0.5 * (vx_k[:, :-1, :] + vx_k[:, 1:, :])
                fx = (np.where(vxf >= 0.0, vxf * cur[:, :-1, :], vxf * cur[:, 1:, :])
                      - self.diffusion * (cur[:, 1:, :] - cur[:, :-1, :]) / self.dx) * (dt_sub / self.dx)
                nxt[:, :-1, :] -= fx
                nxt[:, 1:, :] += fx

                vyf = 0.5 * (vy_k[:, :, :-1] + vy_k[:, :, 1:])
                fy = (np.where(vyf >= 0.0, vyf * cur[:, :, :-1], vyf * cur[:, :, 1:])
                      - self.diffusion * (cur[:, :, 1:] - cur[:, :, :-1]) / self.dx) * (dt_sub / self.dx)
                nxt[:, :, :-1] -= fy
                nxt[:, :, 1:] += fy
                cur = np.maximum(0.0, nxt)

            cur = np.einsum("lk,lij->kij", self._step_P, cur)
            horizon_rho[h] = cur
            horizon_J[h, :, :, :, 0] = cur * vx_k
            horizon_J[h, :, :, :, 1] = cur * vy_k

        return dict(
            xs=self.xs,
            ys=self.ys,
            centers=self.centers,
            cell_area=self.cell_area,
            rho=horizon_rho,
            J=horizon_J,
        )

    def box_occupancy(self, pde_out: dict, box: CorridorBox) -> dict:
        in_b = box.contains(pde_out["centers"]).reshape(self.nx, self.ny)
        steps = len(pde_out["rho"])
        mode_occ = pde_out["cell_area"] * pde_out["rho"][:, :, in_b].sum(axis=-1)  # (H, 5)
        return dict(mode_occupancy=mode_occ, total_occupancy=mode_occ.sum(axis=-1))


class ModeAgnosticSingleDensityField:
    """Module III Baseline 2: Mode-Agnostic Single-Density Field (collapses all pedestrians into Pass/homogeneous)."""

    def __init__(self, rkhs_field: HybridRKHSCrowdField):
        self.rkhs = rkhs_field

    @staticmethod
    def homogeneous_beliefs(n_peds: int) -> np.ndarray:
        b = np.zeros((n_peds, 5), dtype=float)
        b[:, 0] = 1.0  # All collapsed to mode 0 ('Pass')
        return b

    def box_occupancy(self, box: CorridorBox, paths_k5nm: np.ndarray) -> dict:
        n_peds = paths_k5nm.shape[2]
        b_homo = self.homogeneous_beliefs(n_peds)
        return self.rkhs.closed_form_box_occupancy(box, paths_k5nm, b_homo)


def wasserstein_1d_empirical(u_values: np.ndarray, v_values: np.ndarray,
                             u_weights: np.ndarray | None = None, v_weights: np.ndarray | None = None) -> float:
    """Exact 1D Kantorovich-Rubinstein Wasserstein-1 distance between weighted empirical distributions."""
    from scipy.stats import wasserstein_distance
    if len(u_values) == 0 or len(v_values) == 0:
        return 0.0
    if u_weights is not None and float(np.sum(u_weights)) <= 1e-12:
        return 0.0
    if v_weights is not None and float(np.sum(v_weights)) <= 1e-12:
        return 0.0
    return float(wasserstein_distance(u_values, v_values, u_weights=u_weights, v_weights=v_weights))


def sliced_wasserstein_2d(
    pts_a: np.ndarray,
    pts_b: np.ndarray,
    weights_a: np.ndarray | None = None,
    weights_b: np.ndarray | None = None,
    n_projections: int = 32,
) -> float:
    """Deterministic 2D Sliced Wasserstein-1 distance (exact rotation-averaged spatial transport metric)."""
    pa = np.asarray(pts_a, dtype=float).reshape(-1, 2)
    pb = np.asarray(pts_b, dtype=float).reshape(-1, 2)
    if len(pa) == 0 or len(pb) == 0:
        return 0.0
    angles = np.linspace(0.0, math.pi, n_projections, endpoint=False)
    dirs = np.column_stack([np.cos(angles), np.sin(angles)])  # (L, 2)
    proj_a = pa @ dirs.T  # (Na, L)
    proj_b = pb @ dirs.T  # (Nb, L)
    wa = np.ones(len(pa)) / len(pa) if weights_a is None else np.maximum(0.0, np.asarray(weights_a, dtype=float).ravel())
    wb = np.ones(len(pb)) / len(pb) if weights_b is None else np.maximum(0.0, np.asarray(weights_b, dtype=float).ravel())
    if wa.sum() <= 1e-12 or wb.sum() <= 1e-12:
        return 0.0
    wa = wa / wa.sum()
    wb = wb / wb.sum()
    vals = [wasserstein_1d_empirical(proj_a[:, j], proj_b[:, j], wa, wb) for j in range(n_projections)]
    return float(np.mean(vals))
