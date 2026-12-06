"""The ego commands, checked without a simulator and without a camera.

The point of the frame is that a command's direction is fixed relative to the gripper, so
these tests assert direction in the arm's own kinematics: "forward" must move the tool
along the axis the wrist camera looks down, whatever pose the arm is in.
"""

from __future__ import annotations

import numpy as np

from robot.ego import ANGLE, SIZE, EgoArm
from robot.kinematics import ready_q, tcp_pose
from robot.model import arm_state

ARM = arm_state()


class Stub:
    """Hardware with joints and a command, like the simulator adapter but 20 lines."""

    def __init__(self, q: np.ndarray) -> None:
        self.q = np.asarray(q, dtype=float).copy()
        self.grip_value = 0.0

    def joints(self) -> np.ndarray:
        return self.q

    def grip(self) -> float:
        return self.grip_value

    def command(self, joints, grip: float) -> None:
        self.q = np.asarray(joints, dtype=float).copy()
        self.grip_value = grip


def test_forward_moves_along_the_camera_axis():
    q = ready_q(ARM)
    ego = EgoArm(Stub(q), ARM)
    before, _ = tcp_pose(ARM, q)
    planned, note = ego.plan_move("forward", "small")
    after, _ = tcp_pose(ARM, planned)
    _, _, forward = ego.axes(q)
    delta = after - before
    assert float(delta @ forward) > 0.6 * np.linalg.norm(delta), (delta, forward)
    assert note in ("ok", "partial: step limit") or note.startswith("short")


def test_right_is_the_camera_right_not_a_table_axis():
    q = ready_q(ARM)
    ego = EgoArm(Stub(q), ARM)
    before, _ = tcp_pose(ARM, q)
    planned, _ = ego.plan_move("right", "small")
    after, _ = tcp_pose(ARM, planned)
    right, _, _ = ego.axes(q)
    delta = after - before
    assert float(delta @ right) > 0.5 * np.linalg.norm(delta)


def test_up_and_down_are_opposite():
    q = ready_q(ARM)
    ego = EgoArm(Stub(q), ARM)
    up, _ = ego.plan_move("up", "small")
    down, _ = ego.plan_move("down", "small")
    _, up_axis, _ = ego.axes(q)
    delta_up, _ = tcp_pose(ARM, up)
    delta_down, _ = tcp_pose(ARM, down)
    assert (np.asarray(delta_up) - np.asarray(delta_down)) @ up_axis > 0


def test_turn_moves_one_joint_by_the_word_size():
    q = ready_q(ARM)
    ego = EgoArm(Stub(q), ARM)
    for name, index in (("pan_left", 0), ("tilt_up", 3), ("roll_cw", 4)):
        planned, _ = ego.plan_turn(name, "small")
        moved = planned - q
        assert abs(moved[index] - np.radians(ANGLE["small"])) < 1e-6, (name, moved)
        others = np.delete(moved, index)
        assert np.abs(others).max() < 1e-9


def test_the_table_floor_stops_a_downward_move():
    q = ready_q(ARM)
    ego = EgoArm(Stub(q), ARM, z_floor=0.30)      # a floor above the ready pose
    assert ego.plan_move("down", "large") == (None, "blocked: the table")


def test_one_command_cannot_lurch():
    q = ready_q(ARM)
    ego = EgoArm(Stub(q), ARM, max_step_deg=1.0)
    planned, note = ego.plan_move("left", "large")
    assert note == "partial: step limit"
    assert np.abs(planned - q).max() <= np.radians(1.0) + 1e-9
