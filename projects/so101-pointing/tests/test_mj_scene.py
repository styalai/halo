from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from mj.scene import GRIPPER_OPEN, GRIPPER_SHUT, JOINTS, Scene
from robot.kinematics import APPROACH, ready_q, tcp_pose
from robot.model import arm_from_manifest, arm_state

MANIFEST = Path("assets/so101/arm.json")


def test_the_manifest_is_the_so101():
    data = json.loads(MANIFEST.read_text())
    assert data["name"] == "so101"
    assert [joint["name"] for joint in data["joints"]] == [
        "shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll",
    ]
    arm = arm_from_manifest()
    assert tuple(joint.axis for joint in arm.joints) == ("z", "z", "z", "z", "z")
    assert np.isclose(arm.joints[0].limit[1], 1.91986, atol=1e-4)


def test_the_home_pose_points_the_gripper_down():
    arm = arm_state()
    position, rotation = tcp_pose(arm, ready_q(arm))
    assert np.allclose(position, arm.ready, atol=0.005)
    assert float(rotation[:, 2] @ APPROACH) > 0.99


def test_the_mujoco_scene_compiles_with_the_arm():
    scene = Scene(seed=0)
    assert scene.model.nu == len(JOINTS) == 6
    assert scene.model.ncam >= 2
    assert scene.cube_bodies, "the tabletop scene should carry cubes"


def test_control_moves_the_tool():
    scene = Scene(seed=0)
    arm = arm_state()
    q = ready_q(arm)
    scene.set_joints(q, 0.2)
    scene.control(0.6)
    before, _ = tcp_pose(arm, q)

    lowered = q.copy()
    lowered[1] -= 0.25  # shoulder_lift
    scene.set_joints(lowered, 0.2)
    scene.control(0.6)
    after, _ = tcp_pose(arm, lowered)
    assert float(np.linalg.norm(after - before)) > 0.02
    assert np.all(np.isfinite(scene.data.qpos))


def test_control_advances_the_time_it_is_given():
    """A loop that calls control() every few milliseconds must not run fast.

    Rounding each call up to one timestep made the world advance 1.5x wall time.
    """
    scene = Scene(seed=0)
    before = float(scene.data.time)
    for _ in range(200):
        scene.control(0.0023)          # 0.46 s in total, well under one step each
    assert abs((float(scene.data.time) - before) - 0.46) < 0.006


def test_the_gripper_joint_follows_the_grip():
    scene = Scene(seed=0)
    scene.set_joints(ready_q(arm_state()), 0.0)
    scene.control(0.4)
    opened = float(scene.data.ctrl[5])
    scene.set_joints(ready_q(arm_state()), 1.0)
    scene.control(0.4)
    shut = float(scene.data.ctrl[5])
    assert np.isclose(opened, GRIPPER_OPEN) and np.isclose(shut, GRIPPER_SHUT)
    assert opened > shut


def test_a_frame_renders():
    scene = Scene(seed=0)
    scene.control(0.3)
    frame = scene.render(size=320)
    assert frame.shape == (320, 320, 3) and frame.dtype == np.uint8
    assert frame.std() > 5.0, "a blank frame means nothing was drawn"
