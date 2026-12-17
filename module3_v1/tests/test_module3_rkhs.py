"""Unit tests for Module III Hybrid Lagrangian-Eulerian RKHS 5-Mode Crowd Field."""
import numpy as np
import pytest

from arena_human_model.module_iii.rkhs_crowd_field import (
    CorridorBox,
    FirstOrderGridFokkerPlanckPDE,
    HybridRKHSCrowdField,
    ModeAgnosticSingleDensityField,
    OcclusionResidualROI,
    sliced_wasserstein_2d,
)


def test_rkhs_closed_form_integrals_match_fine_quadrature_under_1e3():
    rng = np.random.default_rng(20261208)
    rkhs = HybridRKHSCrowdField(sigma_kernel=0.45, sigma_corridor=0.65)
    # Shape: (K=2, 5, N=3, M_p=8, H=4, 2)
    paths = rng.uniform(8.0, 12.0, size=(2, 5, 3, 8, 4, 2))
    paths_free = paths[0] + rng.normal(0.0, 0.35, size=(5, 3, 8, 4, 2))
    vels = rng.normal(0.0, 0.5, size=(2, 5, 3, 8, 4, 2))
    beliefs = np.array([
        [0.70, 0.10, 0.20, 0.00, 0.00],
        [0.05, 0.05, 0.10, 0.80, 0.00],
        [0.10, 0.00, 0.15, 0.00, 0.75],
    ])

    # Fine 2D quadrature grid over [5.0, 15.0] x [5.0, 15.0] with dx = 0.04 m
    dx = 0.04
    xs = np.arange(5.0, 15.0 + 1e-9, dx)
    ys = np.arange(5.0, 15.0 + 1e-9, dx)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    grid_pts = np.stack([gx.ravel(), gy.ravel()], axis=-1)
    dA = dx * dx

    # 1. Corridor Gaussian convolution integral consistency
    q_traj = np.array([[9.5, 10.0], [9.8, 10.1], [10.1, 10.2], [10.4, 10.3]])
    cf_burden = rkhs.closed_form_corridor_burden(q_traj, paths, beliefs, dt=0.1)
    num_burden_0 = 0.0
    sig_p = rkhs.sigma_corridor
    for h in range(4):
        fg = rkhs.evaluate_grid(grid_pts, paths, vels, beliefs, action_idx=0, step_idx=h)
        diff_q = grid_pts - q_traj[h][None, :]
        kq = (1.0 / (2.0 * np.pi * sig_p ** 2)) * np.exp(-0.5 * np.sum(diff_q ** 2, axis=-1) / (sig_p ** 2))
        for km in range(5):
            val_num = float(np.sum(kq * fg["rho"][km]) * dA)
            val_cf = float(cf_burden["step_mode_integral"][0, h, km])
            assert abs(val_cf - val_num) / max(val_num, 1e-6) < 1e-3
        num_burden_0 += 0.1 * float((fg["rho"] @ kq) @ rkhs.passage_weights) * dA
    rel_err_burden = abs(float(cf_burden["total_burden"][0]) - num_burden_0) / max(num_burden_0, 1e-8)
    assert rel_err_burden < 1e-3

    # 2. Box occupancy erf() integral consistency
    box = CorridorBox(8.5, 11.5, 8.5, 11.5)
    cf_box = rkhs.closed_form_box_occupancy(box, paths, beliefs)
    in_box = box.contains(grid_pts)
    fg2 = rkhs.evaluate_grid(grid_pts, paths, vels, beliefs, action_idx=1, step_idx=2)
    num_box_modes = fg2["rho"][:, in_box].sum(axis=-1) * dA
    rel_err_box = float(np.linalg.norm(cf_box["mode_occupancy"][1, 2] - num_box_modes) / max(np.linalg.norm(num_box_modes), 1e-8))
    assert rel_err_box < 1e-3

    # 3. Closed-form RKHS L2^2 disturbance integral consistency
    cf_l2 = rkhs.closed_form_l2_disturbance(paths[1], paths_free, beliefs, dt=0.1)
    paths_pair = np.stack([paths[1], paths_free], axis=0)
    vels_pair = np.zeros_like(paths_pair)
    num_l2 = 0.0
    for h in range(4):
        fa = rkhs.evaluate_grid(grid_pts, paths_pair, vels_pair, beliefs, action_idx=0, step_idx=h)["rho"]
        ff = rkhs.evaluate_grid(grid_pts, paths_pair, vels_pair, beliefs, action_idx=1, step_idx=h)["rho"]
        num_l2 += 0.1 * float(np.sum((fa - ff) ** 2) * dA)
    rel_err_l2 = abs(cf_l2 - num_l2) / max(num_l2, 1e-8)
    assert rel_err_l2 < 1e-3


def test_counterflow_velocity_preservation_vs_1st_order_pde():
    """Verify V2 RKHS preserves bidirectional counter-flow speed where 1st-order PDE cancels to ~0."""
    rkhs = HybridRKHSCrowdField(sigma_kernel=0.50)
    pde = FirstOrderGridFokkerPlanckPDE(bounds=(5.0, 15.0, 5.0, 15.0), dx=0.5, sigma_init=0.50)

    # Symmetric counter-flow colliding at (10.0, 10.0) at h=10 (t=1.0 s):
    # Ped 0 at (9.2, 10.0) moving +0.8 m/s East; Ped 1 at (10.8, 10.0) moving -0.8 m/s West
    t_steps = (np.arange(20) + 1) * 0.1
    p0_path = np.column_stack([9.2 + 0.8 * t_steps, np.full(20, 10.0)])
    p1_path = np.column_stack([10.8 - 0.8 * t_steps, np.full(20, 10.0)])
    paths = np.zeros((1, 5, 2, 1, 20, 2))
    vels = np.zeros((1, 5, 2, 1, 20, 2))
    paths[0, 0, 0, 0] = p0_path
    paths[0, 0, 1, 0] = p1_path
    vels[0, 0, 0, 0, :, 0] = 0.8
    vels[0, 0, 1, 0, :, 0] = -0.8
    beliefs = np.array([[1.0, 0, 0, 0, 0], [1.0, 0, 0, 0, 0]], dtype=float)

    # Overlap snapshot at origin when streams cross closely: (9.95, 10.0) and (10.05, 10.0)
    pde_out = pde.rollout(
        ped_pos=np.array([[9.95, 10.0], [10.05, 10.0]]),
        ped_vel=np.array([[0.8, 0.0], [-0.8, 0.0]]),
        origin_beliefs=beliefs,
        steps=20,
    )
    center_pt = np.array([[10.0, 10.0]])
    rkhs_eval = rkhs.evaluate_grid(center_pt, paths, vels, beliefs, action_idx=0, step_idx=9)
    rkhs_local_speed = float(rkhs_eval["speed_density"][0, 0] / max(rkhs_eval["rho"][0, 0], 1e-8))

    # PDE net momentum magnitude divided by density at crossing center (10, 10)
    pde_j_mag = np.linalg.norm(pde_out["J"][0, 0], axis=-1)
    pde_rho = pde_out["rho"][0, 0]
    pde_eff_speed = float(np.sum(pde_j_mag) / max(np.sum(pde_rho), 1e-8))

    assert rkhs_local_speed > 0.78  # > 97% of 0.8 m/s preserved!
    assert pde_eff_speed < 0.15     # PDE cancels opposing velocities (< 19%)!


def test_occlusion_roi_extinction_and_conservation():
    roi = OcclusionResidualROI(roi_size_m=12.0, grid_cells=24, memory_tau_s=4.0)
    walls = np.array([[10.0, 6.0, 10.0, 14.0]])
    belief = np.array([[0.1, 0.0, 0.8, 0.1, 0.0]])

    # t=0.0: Ped 1 visible at (10.8, 10.0) before robot moves behind wall
    roi.update_tracks(0.0, [1], np.array([True]), np.array([False]),
                      np.array([[10.8, 10.0]]), np.array([[0.0, 0.3]]), belief)
    # t=0.2: Robot at (8.0, 10.0) -> Ped 1 at (10.8, 10.06) is now occluded by wall x=10!
    roi.update_tracks(0.2, [1], np.array([False]), np.array([True]),
                      np.array([[np.nan, np.nan]]), np.array([[0.0, 0.0]]), belief)
    out = roi.build_horizon_grid(0.2, ego_xy=np.array([8.0, 10.0]), steps=10, wall_segments=walls)
    assert out["has_occlusion"] is True
    masses = out["rho"].sum(axis=(1, 2, 3)) * (out["dx"] ** 2)
    # Total residual mass across all 5 modes is conserved across advection-diffusion + CTMC steps
    np.testing.assert_allclose(masses, masses[0], rtol=1e-2)
    # Visible side of wall (x < 9.8) must have zero residual mass (visible-cone extinction!)
    vis_x_mask = out["grid_x"] < 9.5
    assert float(out["rho"][0, :, vis_x_mask, :].sum()) == 0.0
