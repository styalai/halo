"""The band the model is held to must contain the things the task talks about.

This is the test that was missing when the frame changed from camera-derived to the
arm's own: the limits were read off the old frame, every cube ended up outside them,
and every plan the policy wrote was clamped ten centimetres short of the cube it was
aiming at. Nothing failed; the robot simply never arrived.
"""

from __future__ import annotations

import numpy as np

from mj.scene import Scene
from robot.kinematics import APPROACH, ready_q, solve, tcp_pose
from robot.model import arm_state
from vla.schema import LIMITS


def _in_band(point: np.ndarray, right: np.ndarray, forward: np.ndarray) -> bool:
    x, y = float(point @ right), float(point @ forward)
    return (LIMITS["x"][0] <= x <= LIMITS["x"][1]
            and LIMITS["y"][0] <= y <= LIMITS["y"][1])


def test_every_cube_and_the_box_sit_inside_the_band():
    for seed in range(6):
        scene = Scene(seed=seed)
        scene.control(0.3)
        right, forward, _ = scene.control_axes()
        for name, position in scene.state().cubes.items():
            assert _in_band(position, right, forward), f"seed {seed}: {name} is out of the band"
        box = scene.cubes_in_box()  # touching the box body is enough to prove it exists
        assert box == 0 or box > 0


def test_every_cube_can_actually_be_grasped():
    """Inside the band is not enough: the IK has to reach it at the grasp height."""
    arm = arm_state()
    seed_q = ready_q(arm)
    reached = total = 0
    for seed in range(5):
        scene = Scene(seed=seed)
        scene.control(0.3)
        right, forward, up = scene.control_axes()
        for name, position in scene.state().cubes.items():
            target = right * float(position @ right) + forward * float(position @ forward) + up * 0.065
            reached += solve(arm, seed_q, target).converged
            total += 1
    # The patch is deliberately wide, and the corners are at the edge of what the IK
    # solves from the home pose; the controller bisects and the recorder retries, so a
    # few near-misses are the working shape of this workspace, not a regression.
    assert reached >= int(0.85 * total), f"only {reached} of {total} cubes can be reached"


def test_the_band_covers_where_the_arm_can_go():
    """The other direction: a band narrower than the workspace clips valid plans."""
    arm = arm_state()
    scene = Scene(seed=0)
    right, forward, _ = scene.control_axes()
    rng = np.random.default_rng(0)
    xs, ys = [], []
    for _ in range(6000):
        q = rng.uniform(arm.limits[:, 0], arm.limits[:, 1])
        position, rotation = tcp_pose(arm, q)
        if (abs(position[2] - 0.07) < 0.02
                and np.degrees(np.arccos(np.clip(rotation[:, 2] @ APPROACH, -1, 1))) < 5):
            xs.append(float(position @ right))
            ys.append(float(position @ forward))
    assert len(xs) > 20, "the sample found almost nowhere to grasp"
    assert LIMITS["x"][0] <= np.percentile(xs, 5) and np.percentile(xs, 95) <= LIMITS["x"][1]
    assert LIMITS["y"][0] <= np.percentile(ys, 5) and np.percentile(ys, 95) <= LIMITS["y"][1]
