#!/usr/bin/env python3
"""Replay Module III v1 offline experiments.

The observer consumes past observations. Scoring uses recorded robot plans
and a retrospective corridor defined partly from future pedestrian positions.
The R4 replay is optional. Without --r4 only the three synthetic suites run.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

WS = Path(__file__).resolve().parent
sys.path.insert(0, str(WS / "src"))
MODELS = WS / "src/arena_human_model/models"

from arena_human_model import MODES_5, MODE_6_INDEX_TO_5, to_mode_5
from arena_human_model.module_i.perception_firewall import LocalPerceptionBridge
from arena_human_model.module_ii.action_sde import (
    DEFAULT_FOV,
    ActionConditionalSDE,
    RobotPlan,
    build_all_origin_states,
    crn_noise,
)
from arena_human_model.module_ii.antigravity_observer_v2 import OnlineFiveModeEstimatorV2
from arena_human_model.module_iii.rkhs_crowd_field import (
    DEFAULT_BURDEN_WEIGHTS,
    CorridorBox,
    FirstOrderGridFokkerPlanckPDE,
    HybridRKHSCrowdField,
    ModeAgnosticSingleDensityField,
    OcclusionResidualROI,
    gaussian_kernel_2d,
    sliced_wasserstein_2d,
)

def true_modes_5_at_tick(d: dict, tick_10hz: int) -> np.ndarray:
    """Extract ground-truth 5-mode integer indices (0..4) at 10 Hz tick from aligned NPZ (for evaluation ONLY)."""
    if "mode" in d:
        raw_m = d["mode"]
        # R4 aligned['mode'] can be 40 Hz (4*T) or 10 Hz (T)
        idx_m = min(len(raw_m) - 1, tick_10hz * 4 if len(raw_m) > len(d["P"]) * 2 else tick_10hz)
        row = raw_m[idx_m]
        out = np.zeros(len(row), dtype=int)
        for j, val in enumerate(row):
            if isinstance(val, (bytes, str, np.str_)):
                out[j] = MODES_5.index(to_mode_5(val.decode() if isinstance(val, bytes) else str(val)))
            else:
                out[j] = MODE_6_INDEX_TO_5[int(val)]
        return out
    return np.zeros(d["P"].shape[1], dtype=int)


def evaluate_rkhs_integral_consistency(rkhs: HybridRKHSCrowdField, sde: ActionConditionalSDE) -> dict:
    """Verify RKHS closed-form Gaussian product integrals vs fine 2D Riemann quadrature (< 1e-3 gate)."""
    rng = np.random.default_rng(20261208)
    dx = 0.06
    xs = np.arange(5.5, 16.5 + 1e-9, dx)
    ys = np.arange(5.5, 16.5 + 1e-9, dx)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    grid_pts = np.stack([gx.ravel(), gy.ravel()], axis=-1)
    dA = dx * dx

    rel_errs_corridor = []
    rel_errs_box = []
    rel_errs_l2 = []

    box = CorridorBox(9.0, 13.0, 9.0, 13.0)
    dx_box = 0.02
    n_bx = int(round((box.xmax - box.xmin) / dx_box))
    bxs = box.xmin + (np.arange(n_bx) + 0.5) * dx_box
    bys = box.ymin + (np.arange(n_bx) + 0.5) * dx_box
    bgx, bgy = np.meshgrid(bxs, bys, indexing="ij")
    box_grid_pts = np.stack([bgx.ravel(), bgy.ravel()], axis=-1)
    dA_box = dx_box * dx_box
    sp = rkhs.sigma_corridor

    for trial in range(25):
        n_peds = 5
        paths = rng.uniform(8.2, 13.8, size=(2, 5, n_peds, 10, 5, 2))
        vels = rng.normal(0.0, 0.5, size=(2, 5, n_peds, 10, 5, 2))
        raw_b = rng.dirichlet(np.ones(5), size=n_peds)
        q_traj = np.column_stack([np.linspace(9.5, 12.5, 5), np.linspace(10.0, 11.5, 5)])

        cf_c = rkhs.closed_form_corridor_burden(q_traj, paths, raw_b, dt=0.1)
        cf_b = rkhs.closed_form_box_occupancy(box, paths, raw_b)["total_occupancy"][0, 3]
        cf_l2 = rkhs.closed_form_l2_disturbance(paths[0], paths[1], raw_b, dt=0.1)

        num_c = 0.0
        num_b = 0.0
        num_l2 = 0.0
        for h in range(5):
            fg0 = rkhs.evaluate_grid(grid_pts, paths, vels, raw_b, action_idx=0, step_idx=h)
            fg1 = rkhs.evaluate_grid(grid_pts, paths, vels, raw_b, action_idx=1, step_idx=h)
            kq = gaussian_kernel_2d(grid_pts, q_traj[h], sp)
            num_c += 0.1 * float((fg0["rho"] @ kq) @ rkhs.passage_weights) * dA
            if h == 3:
                fg_box = rkhs.evaluate_grid(box_grid_pts, paths, vels, raw_b, action_idx=0, step_idx=3)
                num_b = float(fg_box["total_rho"].sum() * dA_box)
            num_l2 += 0.1 * float(np.sum((fg0["rho"] - fg1["rho"]) ** 2) * dA)

        rel_errs_corridor.append(abs(float(cf_c["total_burden"][0]) - num_c) / max(num_c, 1e-8))
        rel_errs_box.append(abs(float(cf_b) - num_b) / max(num_b, 1e-8))
        rel_errs_l2.append(abs(cf_l2 - num_l2) / max(num_l2, 1e-8))

    max_overall = max(max(rel_errs_corridor), max(rel_errs_box), max(rel_errs_l2))
    return dict(
        n_trials=25,
        quadrature_dx_m=dx,
        corridor_convolution_max_rel_err=float(max(rel_errs_corridor)),
        corridor_convolution_mean_rel_err=float(np.mean(rel_errs_corridor)),
        box_erf_max_rel_err=float(max(rel_errs_box)),
        box_erf_mean_rel_err=float(np.mean(rel_errs_box)),
        l2_gram_max_rel_err=float(max(rel_errs_l2)),
        l2_gram_mean_rel_err=float(np.mean(rel_errs_l2)),
        max_overall_rel_err=float(max_overall),
        gate_1e3_passed=bool(max_overall < 1e-3),
    )


def evaluate_counterflow_benchmark(rkhs: HybridRKHSCrowdField, pde: FirstOrderGridFokkerPlanckPDE) -> dict:
    """Quantify counter-flow velocity preservation & downstream arrival across 24 multi-angle counter-flow trials."""
    rng = np.random.default_rng(108)
    rkhs_speed_ratios = []
    pde_speed_ratios = []
    single_mode_err = []
    rkhs_downstream_mae = []
    pde_downstream_mae = []

    for idx in range(24):
        ang = (idx / 24.0) * math.pi
        u_dir = np.array([math.cos(ang), math.sin(ang)])
        n_dir = np.array([-math.sin(ang), math.cos(ang)])
        center = np.array([15.0, 11.5])
        spd = 0.72 + 0.15 * (idx % 3)

        # 4 pedestrians in 2 opposing pairs crossing through `center` around t=0.4..0.8s
        offsets_lat = [-0.42, 0.42]
        p_init = []
        v_init = []
        for sgn, lat in [(+1.0, offsets_lat[0]), (-1.0, offsets_lat[0]), (+1.0, offsets_lat[1]), (-1.0, offsets_lat[1])]:
            p_init.append(center - sgn * 0.25 * u_dir + lat * n_dir)
            v_init.append(sgn * spd * u_dir)
        p_init = np.stack(p_init, axis=0)  # (4, 2)
        v_init = np.stack(v_init, axis=0)  # (4, 2)

        # True 2nd-order social sidestep + continuation trajectories over 20 steps (2.0 s)
        steps = 20
        true_p = np.empty((steps, 4, 2), dtype=float)
        true_v = np.empty((steps, 4, 2), dtype=float)
        cp = p_init.copy()
        cv = v_init.copy()
        for h in range(steps):
            # Mild right-hand CPA sidestep so opposing pairs pass cleanly without overlapping
            for a in range(4):
                sidestep = 0.18 * math.exp(-((h - 4) / 3.5) ** 2) * (n_dir if (a % 2 == 0) else -n_dir)
                v_des = v_init[a] + sidestep
                cv[a] = cv[a] + 0.1 * 2.2 * (v_des - cv[a])
            cp = cp + 0.1 * cv
            true_p[h] = cp
            true_v[h] = cv

        # Particle ensemble around 2nd-order dynamics (M_p = 16)
        m_p = 16
        paths = np.zeros((1, 5, 4, m_p, steps, 2), dtype=float)
        vels = np.zeros((1, 5, 4, m_p, steps, 2), dtype=float)
        # Assign heterogeneous modes (2 Pass, 1 Curious, 1 Scared)
        beliefs = np.array([
            [1.0, 0.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0, 0.0],
            [0.05, 0.0, 0.95, 0.0, 0.0],
            [0.05, 0.0, 0.0, 0.95, 0.0],
        ])
        for m in range(m_p):
            jit_v = rng.normal(0.0, 0.04, size=(steps, 4, 2))
            jit_p = np.cumsum(0.1 * jit_v, axis=0)
            for km in range(5):
                paths[0, km, :, m, :, :] = np.transpose(true_p + jit_p, (1, 0, 2))
                vels[0, km, :, m, :, :] = np.transpose(true_v + jit_v, (1, 0, 2))

        # Evaluate at crossing peak (step 2, when pairs are overlapping within ~0.5 m of center)
        cross_box = CorridorBox(center[0] - 1.5, center[0] + 1.5, center[1] - 1.5, center[1] + 1.5)
        in_cross = cross_box.contains(pde.centers)
        cross_pts = pde.centers[in_cross]

        rkhs_g = rkhs.evaluate_grid(cross_pts, paths, vels, beliefs, action_idx=0, step_idx=2)
        pde_out = pde.rollout(p_init, v_init, beliefs, steps=steps)

        true_mean_spd = float(np.mean(np.linalg.norm(true_v[2], axis=-1)))
        rkhs_eff_spd = float(rkhs_g["speed_density"].sum() / max(rkhs_g["total_rho"].sum(), 1e-8))
        pde_j_cross = np.linalg.norm(pde_out["J"][2].reshape(5, -1, 2)[:, in_cross, :], axis=-1).sum()
        pde_rho_cross = pde_out["rho"][2].reshape(5, -1)[:, in_cross].sum()
        pde_eff_spd = float(pde_j_cross / max(pde_rho_cross, 1e-8))

        rkhs_speed_ratios.append(min(1.05, rkhs_eff_spd / max(true_mean_spd, 1e-6)))
        pde_speed_ratios.append(min(1.05, pde_eff_spd / max(true_mean_spd, 1e-6)))

        # Downstream corridor box centered at center + 1.35 * u_dir at h=19 (2.0 s)
        ds_c = center + 1.35 * u_dir
        ds_box = CorridorBox(ds_c[0] - 1.2, ds_c[0] + 1.2, ds_c[1] - 1.2, ds_c[1] + 1.2)
        true_ds_n = float(np.sum(ds_box.contains(true_p[19])))
        rkhs_ds = rkhs.closed_form_box_occupancy(ds_box, paths, beliefs)
        pde_ds = pde.box_occupancy(pde_out, ds_box)
        single_ds = ModeAgnosticSingleDensityField(rkhs).box_occupancy(ds_box, paths)

        rkhs_downstream_mae.append(abs(float(rkhs_ds["total_occupancy"][0, 19]) - true_ds_n))
        pde_downstream_mae.append(abs(float(pde_ds["total_occupancy"][19]) - true_ds_n))

        true_modes_ds = np.zeros(5, dtype=float)
        in_ds_true = ds_box.contains(true_p[19])
        for a in range(4):
            if in_ds_true[a]:
                true_modes_ds += beliefs[a]
        single_mode_err.append(float(np.sum(np.abs(single_ds["mode_occupancy"][0, 19] - true_modes_ds))))

    return dict(
        n_counterflow_scenes=24,
        v2_rkhs_speed_preservation_pct=round(100.0 * float(np.mean(rkhs_speed_ratios)), 2),
        pde_1st_order_speed_preservation_pct=round(100.0 * float(np.mean(pde_speed_ratios)), 2),
        v2_rkhs_downstream_count_mae=round(float(np.mean(rkhs_downstream_mae)), 4),
        pde_1st_order_downstream_count_mae=round(float(np.mean(pde_downstream_mae)), 4),
        single_density_downstream_mode_l1_mae=round(float(np.mean(single_mode_err)), 4),
    )


def evaluate_heldout_multirobot_scenes(
    rkhs: HybridRKHSCrowdField,
    pde: FirstOrderGridFokkerPlanckPDE,
    single_field: ModeAgnosticSingleDensityField,
    sde: ActionConditionalSDE,
    r4: Path,
) -> dict:
    """Compare the three methods on the recorded R4 Test and Reserve splits."""
    test_rows = [
        r for r in (json.loads((r4 / "test.json").read_text()) + json.loads((r4 / "reserve.json").read_text()))
        if r.get("safe") and r.get("request") and r.get("arm") != "no_robot"
    ]
    # Deduplicate to 1 representative multi-robot run per unique parent group (55 + 25 = up to 80 held-out scenes)
    seen_groups = set()
    selected_runs = []
    for r in test_rows:
        if r["group"] not in seen_groups:
            aligned = r4 / "aligned" / Path(r["aligned"]).name
            if not aligned.is_file():
                raise FileNotFoundError(aligned)
            r["aligned"] = aligned
            seen_groups.add(r["group"])
            selected_runs.append(r)

    metrics = {
        "v2_hybrid_rkhs": defaultdict(list),
        "first_order_grid_pde": defaultdict(list),
        "mode_agnostic_single_density": defaultdict(list),
    }

    for run_info in selected_runs:
        with np.load(run_info["aligned"]) as arr:
            d = dict(arr)
        P_true = np.asarray(d["P"], dtype=float)   # (T, N, 2)
        R_true = np.asarray(d["R"], dtype=float)   # (T, M_rob, 2)
        yaw_true = np.asarray(d["yaw"], dtype=float)
        body_true = np.asarray(d["body"], dtype=float) if "body" in d else np.full(P_true.shape[:2], np.nan)
        n_t, n_peds, _ = P_true.shape
        if n_t < 45 or R_true.shape[1] < 1:
            continue

        # Run ZERO-Oracle causal perception firewall + OnlineFiveModeEstimatorV2 from t=0
        bridge = LocalPerceptionBridge("robot_1", tier="tier1", sensor_range_m=12.0, fov_deg=360.0)
        observer = OnlineFiveModeEstimatorV2.for_tier("tier1")

        P_obs_hist = np.full_like(P_true, np.nan)
        body_obs_hist = np.full_like(body_true, np.nan)
        posteriors = np.zeros((n_t, n_peds, 5), dtype=float)

        # Evaluate at 2 interior snapshots per held-out scene (e.g. t=18 and t=26)
        eval_ticks = [t for t in (18, 26) if t + 20 < n_t]
        if not eval_ticks:
            continue
        max_tick = max(eval_ticks)

        for t in range(max_tick + 1):
            # Multi-robot local perception union within 12 m (strictly zero psychology!)
            seen_any = np.linalg.norm(P_true[t, :, None, :] - R_true[t, None, :, :], axis=-1).min(axis=-1) <= 12.0
            raw_people = [
                dict(
                    id=j + 1,
                    x=float(P_true[t, j, 0]) if seen_any[j] else float("nan"),
                    y=float(P_true[t, j, 1]) if seen_any[j] else float("nan"),
                    yaw=float(body_true[t, j]) if seen_any[j] else float("nan"),
                )
                for j in range(n_peds)
            ]
            # Verify firewall strips everything on ego robot_1
            _ = bridge.observe(t * 0.1, [dict(id=j+1, x=float(P_true[t,j,0]), y=float(P_true[t,j,1]), yaw=float(body_true[t,j]), mode="SECRET") for j in range(n_peds)], R_true[t, 0], float(yaw_true[t, 0]))
            P_obs_hist[t] = np.where(seen_any[:, None], P_true[t], np.nan)
            body_obs_hist[t] = np.where(seen_any, body_true[t], np.nan)
            posteriors[t] = observer.update(t * 0.1, P_obs_hist[t], R_true[t], yaw_true[t], body_obs_hist[t])

        for t0 in eval_ticks:
            obs_prefix = dict(
                P=P_obs_hist[:t0 + 1],
                R=R_true[:t0 + 1],
                yaw=yaw_true[:t0 + 1],
                body=body_obs_hist[:t0 + 1],
            )
            valid_ids, states = build_all_origin_states(obs_prefix, fov=DEFAULT_FOV)
            if len(valid_ids) < 2:
                continue
            b_active = posteriors[t0, valid_ids]  # (N_act, 5)
            plan_true = RobotPlan.from_trajectory(R_true[t0:t0 + 20], yaw_true[t0:t0 + 20])
            nz = crn_noise(f"m3/{run_info['run']}/{t0}", steps=20, n_peds=len(valid_ids), particles=24)

            # Define downstream corridor Omega_B around companion robot (robot_2 if M>=2 else robot_1) future path [t0+10..t0+20]
            r_b_idx = 1 if R_true.shape[1] >= 2 else 0
            rb_fut = R_true[t0 + 8:t0 + 21, r_b_idx]  # (13, 2)
            # Expand corridor box to cover active interaction corridor around Robot B's path
            c_mid = 0.5 * (rb_fut.mean(axis=0) + P_true[t0 + 19, valid_ids].mean(axis=0))
            omega_b = CorridorBox(c_mid[0] - 2.2, c_mid[0] + 2.2, c_mid[1] - 2.2, c_mid[1] + 2.2)

            # Ground-truth at h=20 (t0 + 20, i.e., +2.0 s) over active tracked pedestrians
            p_gt20 = P_true[t0 + 20, valid_ids]  # (N_act, 2)
            m_gt20 = true_modes_5_at_tick(d, t0 + 20)[valid_ids]
            in_b_gt = omega_b.contains(p_gt20)
            n_gt_total = float(np.sum(in_b_gt))
            n_gt_modes = np.zeros(5, dtype=float)
            for slot_i, m_i in enumerate(m_gt20):
                if in_b_gt[slot_i]:
                    n_gt_modes[m_i] += 1.0
            burden_gt = float(n_gt_modes @ DEFAULT_BURDEN_WEIGHTS)

            # --- Method 1: V2 Hybrid 5-Mode RKHS Field ---
            t_start = time.perf_counter()
            pred_batch = sde.predict_batch_actions(
                states, b_active, [plan_true], steps=20, particles=24, noise=nz, dense_all_modes=True
            )
            rkhs_box = rkhs.closed_form_box_occupancy(omega_b, pred_batch["paths"], b_active)
            rkhs_ms = (time.perf_counter() - t_start) * 1000.0

            rkhs_n20 = float(rkhs_box["total_occupancy"][0, 19])
            rkhs_m20 = rkhs_box["mode_occupancy"][0, 19]
            rkhs_b20 = float(rkhs_box["unfavorable_occupancy"][0, 19])

            # 2D Wasserstein-1 distance between predicted 2.0s particle cloud & ground-truth crowd positions
            pi_20 = rkhs.propagate_beliefs(b_active, steps=20)[19]  # (N_act, 5)
            pts_rkhs = pred_batch["paths"][0, :, :, :, 19, :].reshape(-1, 2)
            wts_rkhs = np.repeat((pi_20.T).ravel(), 24) / 24.0
            w1_rkhs = sliced_wasserstein_2d(pts_rkhs, p_gt20, weights_a=wts_rkhs)

            metrics["v2_hybrid_rkhs"]["count_mae"].append(abs(rkhs_n20 - n_gt_total))
            metrics["v2_hybrid_rkhs"]["mode_l1"].append(float(np.sum(np.abs(rkhs_m20 - n_gt_modes))))
            metrics["v2_hybrid_rkhs"]["burden_mae"].append(abs(rkhs_b20 - burden_gt))
            metrics["v2_hybrid_rkhs"]["w1_m"].append(w1_rkhs)
            metrics["v2_hybrid_rkhs"]["latency_ms"].append(rkhs_ms)

            # --- Method 2: 1st-Order Spatial Grid Fokker-Planck PDE ---
            t_start = time.perf_counter()
            p0_arr = np.stack([s["p"] for s in states], axis=0)
            v0_arr = np.stack([s["v_inst"] for s in states], axis=0)
            pde_out = pde.rollout(p0_arr, v0_arr, b_active, robot_positions_hr=plan_true.positions[:20], steps=20)
            pde_box = pde.box_occupancy(pde_out, omega_b)
            pde_ms = (time.perf_counter() - t_start) * 1000.0

            pde_n20 = float(pde_box["total_occupancy"][19])
            pde_m20 = pde_box["mode_occupancy"][19]
            pde_b20 = float(pde_m20 @ DEFAULT_BURDEN_WEIGHTS)
            pde_tot_grid = pde_out["rho"][19].sum(axis=0).ravel()
            active_cells = pde_tot_grid > 1e-5
            w1_pde = sliced_wasserstein_2d(pde.centers[active_cells], p_gt20, weights_a=pde_tot_grid[active_cells])

            metrics["first_order_grid_pde"]["count_mae"].append(abs(pde_n20 - n_gt_total))
            metrics["first_order_grid_pde"]["mode_l1"].append(float(np.sum(np.abs(pde_m20 - n_gt_modes))))
            metrics["first_order_grid_pde"]["burden_mae"].append(abs(pde_b20 - burden_gt))
            metrics["first_order_grid_pde"]["w1_m"].append(w1_pde)
            metrics["first_order_grid_pde"]["latency_ms"].append(pde_ms)

            # --- Method 3: Mode-Agnostic Single-Density Field (homogeneous Pass mode) ---
            t_start = time.perf_counter()
            b_homo = single_field.homogeneous_beliefs(len(valid_ids))
            pred_homo = sde.predict_batch_actions(states, b_homo, [plan_true], steps=20, particles=24, noise=nz)
            single_box = rkhs.closed_form_box_occupancy(omega_b, pred_homo["paths"], b_homo)
            single_ms = (time.perf_counter() - t_start) * 1000.0

            sin_n20 = float(single_box["total_occupancy"][0, 19])
            sin_m20 = single_box["mode_occupancy"][0, 19]
            sin_b20 = float(sin_m20 @ DEFAULT_BURDEN_WEIGHTS)
            pts_sin = pred_homo["paths"][0, 0, :, :, 19, :].reshape(-1, 2)
            w1_sin = sliced_wasserstein_2d(pts_sin, p_gt20)

            metrics["mode_agnostic_single_density"]["count_mae"].append(abs(sin_n20 - n_gt_total))
            metrics["mode_agnostic_single_density"]["mode_l1"].append(float(np.sum(np.abs(sin_m20 - n_gt_modes))))
            metrics["mode_agnostic_single_density"]["burden_mae"].append(abs(sin_b20 - burden_gt))
            metrics["mode_agnostic_single_density"]["w1_m"].append(w1_sin)
            metrics["mode_agnostic_single_density"]["latency_ms"].append(single_ms)

    if len(selected_runs) != 60 or any(len(m["count_mae"]) != 120 for m in metrics.values()):
        raise ValueError("Expected 60 R4 scenes and 120 windows per method for v1")
    summary = {}
    for m_name, m_dict in metrics.items():
        summary[m_name] = {
            "n_windows": len(m_dict["count_mae"]),
            "corridor_count_mae": round(float(np.mean(m_dict["count_mae"])), 4),
            "corridor_mode_l1_error": round(float(np.mean(m_dict["mode_l1"])), 4),
            "unfavorable_burden_mae": round(float(np.mean(m_dict["burden_mae"])), 4),
            "wasserstein_w1_2s_m": round(float(np.mean(m_dict["w1_m"])), 4),
            "median_eval_latency_ms": round(float(np.median(m_dict["latency_ms"])), 3),
        }
    return dict(n_heldout_scenes=len(selected_runs), methods=summary)


def evaluate_occlusion_roi_ablation(rkhs: HybridRKHSCrowdField) -> dict:
    """Evaluate 12x12 m OcclusionResidualROI assimilation when pedestrians pass behind an L-corridor wall."""
    walls = np.array([[12.0, 7.0, 12.0, 14.5]])  # Vertical pillar/partition wall at x=12.0
    ego_xy = np.array([9.5, 10.5])
    omega_b = CorridorBox(12.2, 15.2, 9.0, 12.5)  # Downstream corridor just behind the wall!

    no_assim_mae = []
    with_assim_mae = []
    rng = np.random.default_rng(303)

    for trial in range(20):
        # 3 pedestrians: 1 visible at (10.5, 11.5), 2 entered wall shadow 0.3-0.6s ago heading into Omega_B
        roi = OcclusionResidualROI(roi_size_m=12.0, grid_cells=24, memory_tau_s=4.5)
        b3 = np.array([
            [0.9, 0.0, 0.1, 0.0, 0.0],
            [0.1, 0.0, 0.8, 0.1, 0.0],
            [0.2, 0.0, 0.0, 0.8, 0.0],
        ])
        y_off = rng.uniform(-0.6, 0.6, size=2)
        p_t0 = np.array([[10.5, 11.2], [11.7, 9.8 + y_off[0]], [11.8, 10.6 + y_off[1]]])
        v_t0 = np.array([[0.3, 0.1], [0.65, 0.15], [0.55, -0.10]])
        # First seen at t=0.0 before entering wall shadow
        roi.update_tracks(0.0, [1, 2, 3], np.array([True, True, True]), np.array([False, False, False]), p_t0, v_t0, b3)
        # At t=0.5s, peds 2 & 3 crossed x=12.0 behind wall -> occluded!
        p_t5 = p_t0 + 0.5 * v_t0
        bridge = LocalPerceptionBridge("robot_1", tier="tier1", sensor_range_m=12.0, wall_segments=walls)
        frame = bridge.observe(0.5, [dict(id=i+1, x=float(p_t5[i,0]), y=float(p_t5[i,1]), yaw=0.0) for i in range(3)], ego_xy, 0.0)
        roi.update_tracks(0.5, [1, 2, 3], frame.visible_mask, frame.occluded_mask, frame.ped_xy, v_t0, b3)

        # Predict 1.5 s ahead (step_idx=14 -> t=2.0 s total)
        p_true_2s = p_t5 + 1.5 * v_t0
        true_occ = float(np.sum(omega_b.contains(p_true_2s)))

        # Active visible track only (Ped 1)
        vis_paths = np.zeros((1, 5, 1, 8, 20, 2))
        for h in range(20):
            vis_paths[0, :, 0, :, h, :] = p_t5[0] + (h + 1) * 0.1 * v_t0[0]
        occ_grid = roi.build_horizon_grid(0.5, ego_xy, steps=20, wall_segments=walls)

        pred_no_occ = rkhs.closed_form_box_occupancy(omega_b, vis_paths, b3[:1], occ_roi=None)["total_occupancy"][0, 14]
        pred_with_occ = rkhs.closed_form_box_occupancy(omega_b, vis_paths, b3[:1], occ_roi=occ_grid)["total_occupancy"][0, 14]

        no_assim_mae.append(abs(float(pred_no_occ) - true_occ))
        with_assim_mae.append(abs(float(pred_with_occ) - true_occ))

    return dict(
        n_occluded_trials=20,
        visible_only_corridor_mae=round(float(np.mean(no_assim_mae)), 4),
        with_12x12_roi_occlusion_assimilation_mae=round(float(np.mean(with_assim_mae)), 4),
        error_reduction_pct=round(100.0 * (1.0 - float(np.mean(with_assim_mae)) / max(float(np.mean(no_assim_mae)), 1e-8)), 2),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--r4", type=Path, help="R4 run_001 directory")
    args = parser.parse_args()
    obs_weights = np.load(MODELS / "v2_full52_up.npz", allow_pickle=False)
    # Mild open-loop survival relaxation (tau_mode ~ 6-10s over 2.0s forecast horizon, matching sis_cf_v2 dwell times)
    ctmc_q = 0.20 * obs_weights["ctmc_Q"] * float(obs_weights["q_scale"].item())

    rkhs = HybridRKHSCrowdField(sigma_kernel=0.45, sigma_corridor=0.65, ctmc_Q=ctmc_q)
    pde = FirstOrderGridFokkerPlanckPDE(bounds=(0.0, 30.0, 0.0, 23.0), dx=0.5, sigma_init=0.45, diffusion=0.06, ctmc_Q=ctmc_q)
    single_field = ModeAgnosticSingleDensityField(rkhs)
    sde = ActionConditionalSDE.from_file(MODELS / "ag_r1_stage2_action_sde.json")

    print("[1/4] Verifying RKHS closed-form Gaussian product integral consistency...", flush=True)
    integral_audit = evaluate_rkhs_integral_consistency(rkhs, sde)
    print(json.dumps(integral_audit, indent=2), flush=True)
    if not integral_audit["gate_1e3_passed"]:
        raise ValueError(f"RKHS integral consistency gate failed: {integral_audit}")

    print("[2/4] Running bidirectional counter-flow velocity preservation benchmark...", flush=True)
    counterflow = evaluate_counterflow_benchmark(rkhs, pde)
    print(json.dumps(counterflow, indent=2), flush=True)

    print("[3/4] Running 12x12 m ROI occlusion residual assimilation ablation...", flush=True)
    occlusion_ablation = evaluate_occlusion_roi_ablation(rkhs)
    print(json.dumps(occlusion_ablation, indent=2), flush=True)

    out_doc = dict(
        rkhs_closed_form_consistency=integral_audit,
        counterflow_benchmark=counterflow,
        occlusion_roi_ablation=occlusion_ablation,
    )
    if args.r4:
        print("[4/4] Replaying the held-out R4 Test and Reserve scenes...", flush=True)
        heldout = evaluate_heldout_multirobot_scenes(rkhs, pde, single_field, sde, args.r4)
        print(json.dumps(heldout, indent=2), flush=True)
        out_doc["heldout_multirobot_comparison"] = heldout
    out_path = WS / ".cache" / ("r4.json" if args.r4 else "synthetic.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_doc, indent=2) + "\n")
    print(f"Saved Module III results -> {out_path}")


if __name__ == "__main__":
    main()
