from __future__ import annotations

import numpy as np

from robot.kinematics import (APPROACH, POSITION_TOL, _error, clamp_joints, jacobian, ready_q, solve,
                     tcp_pose)
from robot.model import arm_state


def _feasible_targets(count: int = 40, seed: int = 3) -> list[np.ndarray]:
    """Points the arm can reach with the gripper pointing down."""
    arm = arm_state()
    rng = np.random.default_rng(seed)
    targets = []
    while len(targets) < count:
        q = np.array([rng.uniform(-1.7, 1.7), rng.uniform(-1.6, 0.4), rng.uniform(-0.3, 1.6),
                      rng.uniform(-1.5, 1.5), rng.uniform(-2.6, 2.6)])
        position, rotation = tcp_pose(arm, q)
        tilt = np.degrees(np.arccos(np.clip(rotation[:, 2] @ APPROACH, -1.0, 1.0)))
        if (tilt < 3.0 and 0.005 < position[2] < 0.22 and 0.05 < np.hypot(*position[:2]) < 0.32
                and position[0] > -0.05):
            targets.append(position)
    return targets


def test_the_jacobian_is_the_derivative_of_the_error():
    """A finite-difference Jacobian costs a step size to tune; this one has none."""
    arm = arm_state()
    rng = np.random.default_rng(1)
    step = 1e-7
    for _ in range(10):
        q = clamp_joints(arm, rng.uniform(arm.limits[:, 0], arm.limits[:, 1]))
        exact = jacobian(arm, q)
        numeric = np.zeros_like(exact)
        for index in range(len(q)):
            probe = np.zeros_like(q)
            probe[index] = step
            numeric[:, index] = (_error(arm, q + probe, np.zeros(3))
                                 - _error(arm, q - probe, np.zeros(3))) / (2.0 * step)
        assert np.abs(exact - numeric).max() < 1e-6


def test_a_reachable_point_is_solved_to_a_millimetre():
    arm = arm_state()
    seed = ready_q(arm)  # far from most of these, so the solve has real work to do
    for target in _feasible_targets():
        solution = solve(arm, seed, target)
        assert solution.position_error <= POSITION_TOL, target
        assert solution.angle_error <= np.radians(1.0)
        assert solution.converged


def test_the_gripper_is_held_straight_down():
    arm = arm_state()
    seed = ready_q(arm)
    for target in _feasible_targets(12, seed=7):
        solution = solve(arm, seed, target)
        assert np.degrees(solution.angle_error) < 1.0


def test_a_bad_seed_still_finds_a_solution():
    """The mirrored home pose sits in the other elbow basin; the solver must leave it."""
    arm = arm_state()
    seed = clamp_joints(arm, -ready_q(arm))
    targets = _feasible_targets(20, seed=5)
    solved = [solve(arm, seed, target) for target in targets]
    assert sum(solution.converged for solution in solved) >= len(targets) - 1


def test_an_unreachable_point_returns_the_nearest_pose_and_says_so():
    """A stall is worse than a shortfall: the arm must still go as far as it can."""
    arm = arm_state()
    seed = ready_q(arm)
    far = np.array([0.75, 0.0, 0.12])  # well past the arm's 0.34 m reach
    solution = solve(arm, seed, far)
    assert not solution.converged
    assert solution.position_error > 0.1
    assert solution.position_error < np.linalg.norm(far - tcp_pose(arm, seed)[0])
    # and it is a real pose, inside the joint limits
    assert np.all(solution.q >= arm.limits[:, 0] - 1e-9)
    assert np.all(solution.q <= arm.limits[:, 1] + 1e-9)


def test_a_descent_keeps_the_posture():
    """Twelve millimetre steps down the same line must not flip the elbow."""
    arm = arm_state()
    q = ready_q(arm)
    target = tcp_pose(arm, q)[0].copy()
    for _ in range(12):
        target = target + np.array([0.0, 0.0, -0.012])
        solution = solve(arm, q, target)
        assert np.abs(solution.q - q).max() < 0.25, "the arm reconfigured mid-descent"
        q = solution.q


def test_the_home_pose_is_exact():
    arm = arm_state()
    position, rotation = tcp_pose(arm, ready_q(arm))
    assert np.allclose(position, arm.ready, atol=1e-3)
    assert float(rotation[:, 2] @ APPROACH) > 0.9999


def test_the_jaws_turn_without_moving_the_tool():
    """Roll is the wrist's own joint: the grab spins, the tool stays put."""
    arm = arm_state()
    seed = ready_q(arm)
    target = tcp_pose(arm, seed)[0].copy()
    for wanted in (0.0, 0.4, 0.8, -0.6, 1.2):
        solution = solve(arm, seed, target, roll=wanted)
        assert abs(solution.q[4] - wanted) < 0.02, wanted
        assert solution.position_error < 1e-3
        assert np.degrees(solution.angle_error) < 1.0
        assert solution.converged


def test_the_roll_survives_moving():
    """Turning the jaws and then moving must not undo the turn."""
    arm = arm_state()
    q = ready_q(arm)
    target = tcp_pose(arm, q)[0].copy()
    for _ in range(10):
        target = target + np.array([0.0, 0.008, -0.006])
        solution = solve(arm, q, target, roll=0.5)
        assert abs(solution.q[4] - 0.5) < 0.03
        q = solution.q


def test_a_roll_past_the_stop_is_reported_and_costs_no_position():
    """The wrist stops at -2.744 rad; asking for -3.1 must say so, not bend the arm."""
    arm = arm_state()
    seed = ready_q(arm)
    target = tcp_pose(arm, seed)[0].copy()
    solution = solve(arm, seed, target, roll=-3.1)
    assert not solution.converged
    assert abs(solution.roll_error) > 0.2
    assert solution.position_error < 1e-3
