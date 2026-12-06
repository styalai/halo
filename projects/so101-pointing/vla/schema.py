"""What the model is allowed to say: four waypoints in the arm's frame.

One definition, used by the parser that checks the answer, the executor that plays
it, and later the recorder that writes it into the dataset. If this module and the
prompt disagree, the model is being asked for something the parser rejects, so both
read the limits from here.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

WAYPOINTS = 1   # one move per decision: look, act, look again
FIELDS = ("x", "y", "z", "grip", "roll")

# The arm's own jaw range, from the MuJoCo actuator (radians). The model never sees
# these numbers: it works in a 0-to-1 grip and the executor converts.
JAW_OPEN = 1.745
JAW_SHUT = -0.175


def describe_grip(grip: float, commanded: float | None = None) -> str:
    """What the jaws are doing, from their own measured position.

    The gripper reports how far it closed, which is the one signal that separates a
    grasp from a miss: commanded shut, it stops near 0.8 with a cube between the
    fingers and reaches 1.0 when it closes on air. Saying only "ok" let the policy
    narrate a success that never happened — and a flagship asks for no simulator to
    know this, only the jaw's own encoder.
    """
    closing = commanded is not None and commanded >= 0.9
    if closing:
        if grip >= 0.97:
            return "jaws shut, empty"
        return f"jaws blocked at {grip:.2f} — holding something"
    if grip <= 0.05:
        return "jaws open"
    return f"jaws {grip:.2f} closed"


def grip_of(jaw: float) -> float:
    """Measured jaw angle to the 0 open .. 1 shut the answer speaks."""
    # + 0.0 turns the -0.0 that a fully open jaw produces into a plain zero
    return float(np.clip((jaw - JAW_OPEN) / (JAW_SHUT - JAW_OPEN), 0.0, 1.0)) + 0.0

# Metres and radians. The box is a little wider than the arm's reach so a target on
# the edge is clamped rather than refused; the executor then bisects if the IK says no.
LIMITS = {
    # Measured by sampling 200k joint configurations, keeping the poses whose tool is
    # within 5 degrees of straight down, and reading off where the tool lands in the
    # graph frame: x right of the arm, y away from it. At the grasp height (z 0.055 to
    # 0.085) that gave x -0.279..+0.260, y -0.167..+0.319.
    #
    # These were once read from a camera-derived frame and never re-derived when the
    # frame became the arm's own. Every cube then sat outside the band and every plan
    # was clamped 10 cm short. `tests/test_workspace.py` now checks the objects fit.
    "x": (-0.27, 0.26),
    "y": (-0.16, 0.31),
    # 0.05 is not a taste: below it the jaws collide with the table, measured by
    # lowering the tool until the contacts spike and the servo stops tracking.
    # z is where the jaws grip, not the tool centre: the executor subtracts the
    # tool-to-fingers offset. 0.005 is the table, 0.09 is as high as the wrist allows.
    "z": (0.005, 0.09),
    "grip": (0.0, 1.0),
    "roll": (-2.74, 2.84),
}


@dataclass(frozen=True)
class Waypoint:
    """Where the jaws go and what they do there. Speed is the controller's business.

    There is no duration in the action: a vision model cannot judge time, and letting it
    try produced a 20 cm lurch in 0.2 s beside a 2 cm nudge in 0.6 s. The controller
    moves at a speed the arm can follow.
    """

    x: float
    y: float
    z: float
    grip: float
    roll: float

    @classmethod
    def from_object(cls, data: dict, fallback_roll: float = 0.0) -> "Waypoint":
        """A waypoint from a JSON object; `x`, `y`, `z` are required, the rest default.

        Named keys are the point of the object: a missing one is caught by name,
        where a positional array with two numbers swapped is a valid command that
        sends the arm somewhere else entirely.
        """
        return cls(x=float(data["x"]), y=float(data["y"]), z=float(data["z"]),
                   grip=float(data.get("grip", 0.0)),
                   roll=float(data.get("roll", fallback_roll)))

    def as_object(self) -> dict:
        return {"x": round(self.x, 3), "y": round(self.y, 3), "z": round(self.z, 3),
                "grip": round(self.grip, 2), "roll": round(self.roll, 3)}

    def as_list(self) -> list[float]:
        return [round(self.x, 3), round(self.y, 3), round(self.z, 3),
                round(self.grip, 2), round(self.roll, 3)]

    def world(self, axes: tuple[np.ndarray, np.ndarray, np.ndarray]) -> np.ndarray:
        """The point in MuJoCo's world, given the (right, forward, up) of the frame."""
        right, forward, up = axes
        return right * self.x + forward * self.y + up * self.z

    def clamped(self) -> Waypoint:
        def fit(name: str, value: float) -> float:
            low, high = LIMITS[name]
            return float(min(max(value, low), high))

        return Waypoint(
            x=fit("x", self.x), y=fit("y", self.y), z=fit("z", self.z),
            grip=fit("grip", self.grip), roll=fit("roll", self.roll),
        )


@dataclass(frozen=True)
class Answer:
    """One turn: what the model thought, and the waypoints it can actually be held to."""

    thought: str
    waypoints: tuple[Waypoint, ...]
    error: str | None = None          # nothing executable in the answer
    notes: tuple[str, ...] = ()       # executable, but not what the contract asked for
    clamped: tuple[str, ...] = ()

    @property
    def usable(self) -> bool:
        """At least one point the executor can drive to."""
        return bool(self.waypoints) and self.error is None

    @property
    def complete(self) -> bool:
        """A full chunk the model wrote as asked: what the dataset holds and scores."""
        return (self.usable and len(self.waypoints) == WAYPOINTS
                and not self.notes and not self.clamped)
