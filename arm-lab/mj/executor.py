"""MuJoCo as an arm the controller can drive.

`robot.control.Executor` only needs three methods: read the joints, ask for a pose, let
time pass. This is the simulated implementation. A real SO-101 implements the same three
against its servos, and the controller does not change.
"""

from __future__ import annotations

import numpy as np

from robot.control import CONTROL_HZ, Executor, Playback, Step  # noqa: F401 - re-exported
from robot.model import ArmState
from vla.schema import grip_of


class MujocoArm:
    def __init__(self, scene, model: ArmState, hz: float = CONTROL_HZ) -> None:
        self.scene = scene
        self.model = model
        self.hz = hz

    def joints(self) -> np.ndarray:
        return np.asarray(self.scene.joints(), dtype=np.float64)[: len(self.model.axes)]

    def grip(self) -> float:
        return grip_of(float(self.scene.joints()[5]))

    def command(self, joints: np.ndarray, grip: float) -> None:
        self.scene.set_joints(np.asarray(joints, dtype=np.float64), grip)

    def step(self, seconds: float) -> None:
        self.scene.control(seconds)
