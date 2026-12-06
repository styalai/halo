"""Turn the model's waypoint into motion, on any arm that can accept joint targets.

The model speaks in waypoints; the arm speaks in joint angles. This is where the two
meet: each waypoint becomes a joint target through the IK, and the joints are
interpolated at the control rate so the arm moves smoothly rather than snapping.

Nothing here knows what is moving the joints. A simulator implements three methods —

    joints()                     the measured joint angles
    command(joints, grip)        ask for a pose
    step(seconds)                let time pass

— and so does a real arm, which is the point: the same controller runs on both, so a
demonstration recorded in the simulator and a policy deployed on the robot are the same
code path.

A waypoint the arm cannot reach is not a crash and not a freeze: it becomes the nearest
pose, the shortfall is counted, and the move continues.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Protocol

import numpy as np

from robot.frame import from_graph
from robot.kinematics import reach, tcp_pose
from robot.model import ArmState, grasp_offset

CONTROL_HZ = 30.0
SETTLE_SECONDS = 0.2     # a servo lags the path; a waypoint means arriving, not passing
SETTLE_TOLERANCE = 0.02  # radians
JOINT_SPEED = 0.8        # radians per second the arm is allowed to turn
MIN_SECONDS = 0.5        # even a short move takes this long, so the arm never snaps
MAX_SECONDS = 2.5


class Arm(Protocol):
    """What the controller needs from whatever is holding the joints."""

    def joints(self) -> np.ndarray: ...
    def grip(self) -> float: ...
    def command(self, joints: np.ndarray, grip: float) -> None: ...
    def step(self, seconds: float) -> None: ...


@dataclass
class Step:
    """One waypoint, resolved to joints and ready to be played."""

    q: np.ndarray
    grip: float
    seconds: float
    waypoint: list[float]
    reached: bool
    note: str


@dataclass
class Playback:
    """What the move did, for the log and for the next decision's prompt."""

    steps: list[Step]
    started: np.ndarray
    finished: np.ndarray
    tool: np.ndarray
    short: list[str] = field(default_factory=list)
    stopped: bool = False
    jaw: float = 0.0

    @property
    def last(self) -> str:
        """One sentence for the next prompt: did it get there, and did it get anything."""
        if not self.steps:
            return "no waypoints"
        reach = "ok" if not self.short else self.short[0]
        if self.steps[-1].grip >= 0.9:
            if self.jaw >= 0.97:
                return f"{reach}, closed empty"
            if self.jaw >= 0.05:
                return f"{reach}, holding ({self.jaw:.2f})"
        return reach


class Executor:
    def __init__(self, arm: Arm, model: ArmState, hz: float = CONTROL_HZ) -> None:
        self.hardware = arm
        self.model = model
        self.hz = hz

    def plan(self, answer) -> list[Step]:
        """Resolve every waypoint against the pose the previous one leaves behind."""
        q = np.asarray(self.hardware.joints(), dtype=np.float64)[: len(self.model.axes)]
        steps: list[Step] = []
        for waypoint in answer.waypoints:
            target = from_graph(waypoint.x, waypoint.y, waypoint.z)
            # The waypoint says where the jaws grip; the IK places the tool centre.
            _, rotation = tcp_pose(self.model, q)
            target = target - rotation @ grasp_offset(waypoint.grip)
            solution, fraction = reach(self.model, q, target, roll=waypoint.roll)
            note = "" if fraction >= 1.0 else (
                "%.0f mm short" % (1e3 * solution.position_error) if fraction == 0.0
                else "short (%.2f)" % fraction)
            travel = float(np.abs(solution.q - q).max())
            seconds = min(max(travel / JOINT_SPEED, MIN_SECONDS), MAX_SECONDS)
            steps.append(Step(q=solution.q, grip=waypoint.grip, seconds=seconds,
                              waypoint=waypoint.as_list(), reached=fraction >= 1.0, note=note))
            q = solution.q
        return steps

    def play(self, steps: list[Step], on_tick: Callable[[], None] | None = None,
             should_stop: Callable[[], bool] | None = None) -> Playback:
        """Interpolate the joints of each step over its own duration.

        `should_stop` is checked between ticks, so a move can be abandoned part way
        instead of running to its end while the operator has already paused.
        """
        stop = should_stop or (lambda: False)
        start = np.asarray(self.hardware.joints(), dtype=np.float64)[: len(self.model.axes)]
        current = start.copy()
        for step in steps:
            frames = max(1, int(round(step.seconds * self.hz)))
            for frame in range(1, frames + 1):
                blend = 0.5 - 0.5 * np.cos(np.pi * frame / frames)   # ease in, ease out
                self.hardware.command(current + (step.q - current) * blend, step.grip)
                self.hardware.step(1.0 / self.hz)
                if on_tick is not None:
                    on_tick()
                if stop():
                    return self._snapshot(steps, start, current, stopped=True)
            current = step.q
            # The path ends at the waypoint but the servo does not: a proportional
            # actuator trails a moving target. Hold the target until the arm arrives,
            # or a short segment never gets where it was told to go.
            for _ in range(int(SETTLE_SECONDS * self.hz)):
                measured = np.asarray(self.hardware.joints(), dtype=np.float64)[: len(step.q)]
                if np.abs(measured - step.q).max() < SETTLE_TOLERANCE:
                    break
                self.hardware.command(step.q, step.grip)
                self.hardware.step(1.0 / self.hz)
                if on_tick is not None:
                    on_tick()
                if stop():
                    return self._snapshot(steps, start, current, stopped=True)
        finish = np.asarray(self.hardware.joints(), dtype=np.float64)[: len(self.model.axes)]
        return self._snapshot(steps, start, finish)

    def _snapshot(self, steps, start, finish, stopped: bool = False) -> Playback:
        tool, _ = tcp_pose(self.model, finish)
        return Playback(steps=steps, started=start, finished=finish, tool=tool,
                        short=[step.note for step in steps if step.note], stopped=stopped,
                        jaw=float(self.hardware.grip()))
