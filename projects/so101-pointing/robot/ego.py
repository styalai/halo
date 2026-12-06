"""Commands in the gripper's own frame — the frame the camera looks through.

The wrist camera is bolted to the hand, so "forward" means "where the camera looks" for
every pose the arm can take. That is what makes these commands calibration-free: an
object on the right of the image always needs `right`, whatever the arm is doing, and no
Jacobian or pixel-to-metre conversion is involved in choosing a command.

Two kinds of motion, because the arm has two kinds:

    move   a Cartesian offset of the tool, solved by IK   (forward, back, left, right, up, down)
    turn   one joint moved by an angle                    (tilt_*, roll_*, pan_*)
    grip   the jaws                                       (open, close)

Sizes are words: small 1 cm or 5°, medium 3 cm or 15°, large 6 cm or 30°. A small model
picks a word far more reliably than it writes a number, and so does a person.
"""

from __future__ import annotations

import numpy as np

from robot.kinematics import reach, tcp_pose
from robot.model import grasp_offset

SIZE = {"small": 0.01, "medium": 0.03, "large": 0.06}          # metres
ANGLE = {"small": 5.0, "medium": 15.0, "large": 30.0}          # degrees
DIRS = {"forward": (0.0, 0.0, 1.0), "back": (0.0, 0.0, -1.0),
        "left": (-1.0, 0.0, 0.0), "right": (1.0, 0.0, 0.0),
        "up": (0.0, 1.0, 0.0), "down": (0.0, -1.0, 0.0)}
TURN = {"tilt_up": (3, 1.0), "tilt_down": (3, -1.0),
        "roll_cw": (4, 1.0), "roll_ccw": (4, -1.0),
        "pan_left": (0, 1.0), "pan_right": (0, -1.0)}

# Where the wrist camera sits in the tool frame: columns are the camera's right, up and
# back axes, in the arm's side mount rolled 90 degrees so the picture turns left.
# Measured from the model; "forward" is where that camera looks.
CAMERA_IN_TOOL = np.array([[-0.008, -1.000, 0.006],
                           [-0.837, 0.010, 0.548],
                           [-0.548, -0.000, -0.837]])
Z_FLOOR = 0.020          # metres; the tool never goes below this
MAX_STEP_DEG = 30.0      # one command may not turn a joint further than this;
                         # a 6 cm 'large' needs about 26 degrees


class EgoArm:
    """Plan or perform one ego-centric command. Knows the arm, not the simulator.

    `hardware` is anything with `joints()` and `command(joints, grip)`. The planner
    returns the joints to move to; the caller decides whether to command them at once or
    to make them a target the arm travels towards.
    """

    def __init__(self, hardware, arm, camera: np.ndarray = CAMERA_IN_TOOL,
                 z_floor: float = Z_FLOOR, max_step_deg: float = MAX_STEP_DEG) -> None:
        self.hardware = hardware
        self.arm = arm
        self.camera = np.asarray(camera, dtype=float)
        self.z_floor = z_floor
        self.max_step = np.radians(max_step_deg)

    # --- reading the arm -------------------------------------------------------------
    def joints(self) -> np.ndarray:
        # a copy: every planner writes into it, and the hardware's array must not change
        # under a command that is only being planned
        return np.array(self.hardware.joints(), dtype=float)[: len(self.arm.axes)]

    def grip(self) -> float:
        return float(self.hardware.grip())

    def tool(self, q: np.ndarray | None = None):
        return tcp_pose(self.arm, self.joints() if q is None else q)

    def axes(self, q: np.ndarray | None = None):
        """(right, up, forward) of the wrist camera in the world, for the pose `q`."""
        _, rotation = self.tool(q)
        camera = rotation @ self.camera          # columns: right, up, back
        return camera[:, 0], camera[:, 1], -camera[:, 2]

    def tip(self, q: np.ndarray | None = None) -> np.ndarray:
        """The point between the fingertips, which is what a touch is measured against."""
        position, rotation = self.tool(q)
        return position + rotation @ grasp_offset(self.grip())

    def clamp(self, q: np.ndarray) -> np.ndarray:
        return np.clip(np.asarray(q, dtype=float), self.arm.limits[:, 0], self.arm.limits[:, 1])

    # --- planning --------------------------------------------------------------------
    def plan_move(self, direction: str, size: str = "medium") -> tuple[np.ndarray, str] | None:
        if direction not in DIRS or size not in SIZE:
            return None
        dx, dy, dz = DIRS[direction]
        return self.plan_by(*(SIZE[size] * np.array([dx, dy, dz])))

    def plan_by(self, dx: float, dy: float, dz: float) -> tuple[np.ndarray, str] | None:
        """A Cartesian offset in the camera frame, solved to joints."""
        q = self.joints()
        position, _ = self.tool(q)
        right, up, forward = self.axes(q)
        target = position + right * dx + up * dy + forward * dz
        if target[2] < self.z_floor:
            return None, "blocked: the table"
        # no roll constraint: a 5-DOF arm asked for a position keeps its roll as a
        # free degree of freedom, and pinning it made the solver trade position away
        solution, fraction = reach(self.arm, q, target)
        step = solution.q - q
        worst = float(np.abs(step).max())
        if worst > self.max_step:                 # never lurch: take the allowed part
            q = self.clamp(q + step * (self.max_step / worst))
            return q, "partial: step limit"
        note = "ok" if fraction >= 1.0 else f"short ({fraction:.2f})"
        return self.clamp(solution.q), note

    def plan_turn(self, name: str, size: str = "medium") -> tuple[np.ndarray, str] | None:
        if name not in TURN or size not in ANGLE:
            return None
        index, sign = TURN[name]
        q = self.joints()
        q[index] += sign * np.radians(ANGLE[size])
        q = self.clamp(q)
        return q, f"{name} {size}"

    def plan_grip(self, state: str) -> float:
        return 0.0 if state == "open" else 1.0

    # --- doing it now ----------------------------------------------------------------
    def move(self, direction: str, size: str = "medium") -> str:
        planned = self.plan_move(direction, size)
        if planned is None:
            return "unknown command"
        q, note = planned
        self.hardware.command(q, self.grip())
        return note

    def turn(self, name: str, size: str = "medium") -> str:
        planned = self.plan_turn(name, size)
        if planned is None:
            return "unknown command"
        q, note = planned
        self.hardware.command(q, self.grip())
        return note

    def gripper(self, state: str) -> str:
        self.hardware.command(self.joints(), self.plan_grip(state))
        return f"gripper {state}"
