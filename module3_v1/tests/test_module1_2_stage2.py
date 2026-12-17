"""Comprehensive unit tests for Module I Perception Firewall, 24B Beacon, Tier-1/0 Observer, and M2-Stage2 Batch SDE."""
import time
import numpy as np
import pytest

from arena_human_model import MODES_5
from arena_human_model.module_i.perception_firewall import (
    BEACON_SIZE_BYTES,
    FORBIDDEN_PSYCHOLOGY_KEYS,
    LocalPerceptionBridge,
    ObservationHistoryBuffer,
    PeerBeacon24B,
    audit_zero_psychology_leakage,
    ray_occluded_by_walls,
)
from arena_human_model.module_ii.action_sde import (
    ActionConditionalSDE,
    RobotPlan,
    build_origin_state,
    rollout_action_sde,
    rollout_action_sde_batch_tensor,
)
from arena_human_model.module_ii.antigravity_observer_v2 import OnlineFiveModeEstimatorV2


def test_peer_beacon_exact_24_bytes_and_extrapolation():
    b = PeerBeacon24B(
        robot_idx=2, stamp_s=12.34,
        px=10.5, py=8.25, vx=0.6, vy=-0.2, tau_rem=14.8,
    )
    packed = b.pack()
    assert len(packed) == BEACON_SIZE_BYTES == 24
    unpacked = PeerBeacon24B.unpack(packed, reference_stamp_s=12.40)
    assert unpacked.robot_idx == 2
    assert unpacked.has_tau_rem is True
    assert unpacked.stamp_s == pytest.approx(12.34, abs=1e-3)
    assert unpacked.px == pytest.approx(10.5, abs=1e-5)
    assert unpacked.tau_rem == pytest.approx(14.8, abs=1e-4)

    ext = unpacked.extrapolate_positions(current_stamp_s=12.44, steps=5, dt=0.1)
    assert ext.shape == (5, 2)
    # age = 0.1s -> step 0 is at +0.1s, step 4 is at +0.5s
    np.testing.assert_allclose(ext[0], [10.5 + 0.1 * 0.6, 8.25 + 0.1 * (-0.2)], atol=1e-4)
    assert unpacked.error_bound(12.54, e_r0=0.05, a_r_max=1.0) == pytest.approx(0.05 + 0.20, abs=1e-3)

    # Pure-position mode (lambda_M = 0 ablation without tau_rem)
    b_notau = PeerBeacon24B(robot_idx=1, stamp_s=3.0, px=1.0, py=2.0, vx=0.0, vy=0.0, tau_rem=0.0, has_tau_rem=False)
    u_notau = PeerBeacon24B.unpack(b_notau.pack(), reference_stamp_s=3.0)
    assert u_notau.has_tau_rem is False
    assert np.isnan(u_notau.tau_rem)


def test_perception_firewall_strips_psychology_and_clips_wall_occlusion():
    walls = np.array([[10.0, 4.0, 10.0, 12.0]])  # vertical wall at x=10, y in [4, 12]
    bridge_t1 = LocalPerceptionBridge("robot_1", tier="tier1", sensor_range_m=12.0, fov_deg=180.0, wall_segments=walls)
    bridge_t0 = LocalPerceptionBridge("robot_1", tier="tier0", sensor_range_m=12.0, fov_deg=180.0, wall_segments=walls)

    # Inject poisoned ground-truth psychology & hidden goals into raw people dicts
    poisoned_people = [
        dict(id=1, x=8.0, y=8.0, yaw=0.5, curiosity=0.95, fear=0.88, surprise=0.7,
             mode="SCARED", profile="playful", preferred_robot_id=-1, goals=[(20.0, 20.0)]),
        dict(id=2, x=12.0, y=8.0, yaw=1.2, curiosity=0.5, fear=0.9, mode="THREATENING"),  # occluded behind wall x=10!
        dict(id=3, x=4.0, y=8.0, yaw=-0.4, curiosity=0.2, mode="CURIOUS"),                # behind robot (outside 180 deg FOV when yaw=0)!
    ]
    f1 = bridge_t1.observe(1.0, poisoned_people, ego_xy=(6.0, 8.0), ego_yaw=0.0)
    f0 = bridge_t0.observe(1.0, poisoned_people, ego_xy=(6.0, 8.0), ego_yaw=0.0)

    assert audit_zero_psychology_leakage(f1)
    assert audit_zero_psychology_leakage(f0)

    # Person 1 is visible; Person 2 is occluded by wall; Person 3 is outside 180-deg forward FOV
    assert list(f1.visible_mask) == [True, False, False]
    assert list(f1.occluded_mask) == [False, True, False]
    np.testing.assert_allclose(f1.ped_xy[0], [8.0, 8.0])
    assert np.all(np.isnan(f1.ped_xy[1:]))
    assert f1.ped_body_yaw[0] == pytest.approx(0.5)
    assert np.all(np.isnan(f0.ped_body_yaw))  # Tier-0 strips all body orientations!

    # Tampering with internal psychology values must produce BIT-IDENTICAL firewall output
    poisoned_mut = [dict(p, curiosity=0.0, fear=0.0, mode="REGULAR", goals=[(0.0, 0.0)]) for p in poisoned_people]
    f1_mut = bridge_t1.observe(1.0, poisoned_mut, ego_xy=(6.0, 8.0), ego_yaw=0.0)
    np.testing.assert_array_equal(f1.ped_xy, f1_mut.ped_xy)
    np.testing.assert_array_equal(f1.ped_body_yaw, f1_mut.ped_body_yaw)


def test_dual_tier_observer_and_fallback():
    obs_t1 = OnlineFiveModeEstimatorV2.for_tier("tier1")
    obs_t0_v1 = OnlineFiveModeEstimatorV2.for_tier("tier0", tier0_variant="v1_ag38_mlp24")
    obs_t0_v2 = OnlineFiveModeEstimatorV2.for_tier("tier0", tier0_variant="v2_pos46_up")

    rng = np.random.default_rng(10)
    for step in range(12):
        p_xy = np.array([[9.0 + 0.04 * step, 8.0], [10.0, 9.5 - 0.02 * step]])
        r_xy = np.array([[7.5 + 0.05 * step, 8.0]])
        r_yaw = np.array([0.0])
        body_partial = np.array([0.2, np.nan])  # ped 0 has body yaw, ped 1 missing body yaw -> automatic fallback!
        b1 = obs_t1.update(step * 0.1, p_xy, r_xy, r_yaw, body_partial)
        b0_1 = obs_t0_v1.update(step * 0.1, p_xy, r_xy, r_yaw, None)
        b0_2 = obs_t0_v2.update(step * 0.1, p_xy, r_xy, r_yaw, None)
        for b in (b1, b0_1, b0_2):
            assert b.shape == (2, 5)
            assert np.all(np.isfinite(b))
            np.testing.assert_allclose(b.sum(axis=1), [1.0, 1.0], atol=1e-6)


def test_batch_sde_exact_alignment_and_under_20ms_latency():
    rng = np.random.default_rng(42)
    P = np.cumsum(rng.normal(0.04, 0.01, size=(10, 6, 2)), axis=0) + np.linspace([7, 6], [13, 12], 6)[None]
    R = np.cumsum(rng.normal(0.05, 0.01, size=(10, 2, 2)), axis=0) + np.array([[8.0, 8.0], [11.0, 11.0]])[None]
    yaw = rng.uniform(-0.5, 0.5, size=(10, 2))
    body = rng.uniform(-3.14, 3.14, size=(10, 6))
    states = [build_origin_state(dict(P=P, R=R, yaw=yaw, body=body), person=i) for i in range(6)]

    sde = ActionConditionalSDE.from_file()
    plans16 = [
        RobotPlan.from_arc_controls(R[-1], yaw[-1], [0.6, 0.5], [w, -0.4 * w], steps=20)
        for w in np.linspace(-0.8, 0.8, 16)
    ]
    noise = rng.normal(size=(20, 6, 16, 2, 2))
    paths_b, vels_b = rollout_action_sde_batch_tensor(states, plans16, sde.modes, noise=noise, steps=20, particles=16)

    for m_idx, m_name in enumerate(MODES_5):
        p_ref, v_ref = rollout_action_sde(states, m_name, sde.modes[m_name], noise=noise, robot_plans=[plans16[7]] * 6)
        np.testing.assert_allclose(paths_b[7, m_idx], p_ref, atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(vels_b[7, m_idx], v_ref, atol=1e-12, rtol=1e-12)

    beliefs = np.zeros((6, 5))
    for i in range(6):
        beliefs[i, i % 5] = 0.90
        beliefs[i, (i + 1) % 5] = 0.10

    # Warmup & latency verification (< 20 ms for 16 candidate actions across 6 pedestrians)
    for _ in range(3):
        sde.predict_batch_actions(states, beliefs, plans16, particles=16, noise=noise)
    times_ms = []
    for _ in range(15):
        t0 = time.perf_counter()
        sde.predict_batch_actions(states, beliefs, plans16, particles=16, noise=noise)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    assert float(np.median(times_ms)) < 20.0
