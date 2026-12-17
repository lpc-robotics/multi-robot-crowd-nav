import numpy as np
import pytest

from arena_human_model.module_ii.action_sde import (
    ActionConditionalSDE, RobotPlan, build_origin_state,
)
from arena_human_model.module_ii.antigravity_observer_v2 import OnlineFiveModeEstimatorV2


def observations():
    people = np.tile([[[10.0, 10.0]]], (9, 1, 1))
    robot = np.tile([[[10.55, 10.0]]], (9, 1, 1))
    return dict(P=people, R=robot, yaw=np.zeros((9, 1)), body=np.zeros((9, 1)))


def test_installed_weights_and_mode_order():
    obs = observations()
    observer = OnlineFiveModeEstimatorV2.from_file()
    for t in range(9):
        posterior = observer.update(t * 0.1, obs["P"][t], obs["R"][t], obs["yaw"][t], obs["body"][t])
    assert posterior.shape == (1, 5)
    np.testing.assert_allclose(posterior.sum(axis=1), 1)
    state = build_origin_state(obs)
    predictor = ActionConditionalSDE.from_file()
    five = posterior[0]
    six = [five[0] / 2, five[0] / 2, *five[1:]]
    pred = predictor.predict(state, five, particles=16)
    assert pred["family"] == "ag_r1_action_sde"
    assert pred["paths"].shape == (16, 20, 2)
    assert np.isfinite(pred["paths"]).all()
    np.testing.assert_array_equal(pred["paths"], predictor.predict(state, six, particles=16)["paths"])


def test_last_robot_position_changes_clearance_only():
    obs = observations()
    state = build_origin_state(obs)
    model = ActionConditionalSDE.from_file()
    left = obs["R"][-1:]
    yaw = obs["yaw"][-1:]
    end = np.array([[11.5, 10.0]])
    partial = RobotPlan.from_trajectory(left, yaw)
    complete = RobotPlan.from_trajectory(left, yaw, end_positions=end)
    a = model.predict(state, "Pass", robot_plan=partial, steps=1)
    b = model.predict(state, "Pass", robot_plan=complete, steps=1)
    assert a["clearance"] is None
    np.testing.assert_array_equal(a["paths"], b["paths"])
    gaps = np.linalg.norm(b["paths"][:, 0] - end[0], axis=-1) - 0.75
    assert b["clearance"]["p05_min_gap_m"] == pytest.approx(np.quantile(gaps, 0.05))
    assert b["clearance"]["violation_prob_02m"] == np.mean(gaps < 0.2)
    left_gaps = np.linalg.norm(b["paths"][:, 0] - left[0, 0], axis=-1) - 0.75
    assert np.all(left_gaps < 0.2) and np.all(gaps > 0.2)


def test_curved_and_sampled_plans_include_exact_endpoint():
    obs = observations()
    start = obs["R"][-1]
    speed, omega = 0.5, -0.4
    plan = RobotPlan.from_arc_controls(start, [0.0], [speed], [omega])
    t = np.arange(21) * 0.1
    pos = start + (speed / omega) * np.stack([np.sin(omega * t), 1 - np.cos(omega * t)], axis=1)
    sampled = RobotPlan.from_trajectory(pos[:, None], (omega * t)[:, None])
    for steps in (1, 19, 20):
        np.testing.assert_allclose(plan.right_endpoints(steps), pos[1:steps + 1, None])
        np.testing.assert_array_equal(sampled.right_endpoints(steps), pos[1:steps + 1, None])
    with pytest.raises(ValueError, match="horizon"):
        ActionConditionalSDE.from_file().predict(
            build_origin_state(obs), "Pass",
            robot_plan=RobotPlan.from_trajectory(pos[:1, None], [[0.0]]),
        )
