"""The action-plus-pixel contract: what the VLM chooses, in the operator's units.

The model names an intent and points at the picture. It never writes metres, a grasp
opening, a joint angle or a trajectory. Geometry turns the pixels into points in the
arm's frame and expands the primitive into the motion it needs.

    {"action": "touch", "object": [u, v]}
    {"action": "go",    "object": [u, v]}
    {"action": "pick",  "object": [u, v]}
    {"action": "push",  "object": [u, v], "toward": [u, v]}

`place` is deliberately absent until a pick can lift. The box remains a valid target
for touch and go, but a push into it is refused by the executor.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

ACTIONS = ("touch", "go", "pick", "place", "push", "jaw", "done")
SIZE = 640
ROLL_LIMIT_DEG = (-157.0, 163.0)
SYSTEM = f"""You control a 6-DOF SO-101 arm over a table with small objects and an open
box. Objects may be a cube, slab, prism or cylinder, in red, green, blue, yellow,
orange or purple, and small, medium or large. One fixed camera looks at the bench.

The jaws are the two fingers at the end of the arm. The aim point is the tip of the
fixed, non-moving jaw; the moving jaw closes toward it. The controller moves that fixed
tip to the pixel you choose.

Output the exact pixel in the input image you received where you want the jaw tip to
be. `object` is that pixel. It is not a direction, not a label and not a pixel from a
resized, cropped or normalized copy: use the input image coordinate system.

- "pick": put the jaw tip at the centre of the object to grab.
- "place": put the object already held in the jaws at that pixel, either inside the
  box or beside another object as the instruction asks.
- "touch": put the jaw tip on the centre of the spot to touch.
- "go": move the jaw tip to hover over that pixel.
- "push": put the jaw tip at `object`, then move the object toward the pixel `toward`.
- "jaw": open or close the jaws and set the wrist roll. `closed` is true to shut the
  jaws, false to open them. `rotation` is the absolute wrist roll in degrees, from
  -157 to 163. A jaw action has no object pixel.
- "done": every requested goal is complete. A done action has no object pixel.

`object` and `toward` are [u, v], with u to the right and v downward. For a push,
`toward` is a destination on the bench, not a direction in words. Use one action per
turn. Do not answer with joints or a trajectory. Never give a distance in metres or
centimetres; point in pixels instead.

On the first decision, start with one [THINK] block:

[THINK]
scene: <one short sentence about the visible objects and the box>
plan: <the actions you will take, in words, in order>
[/THINK]

Then write one JSON object on its own line. On later turns of the same conversation,
answer with the one JSON object alone: do not write a think block.

Do not put pixels, coordinates, distances or joint angles in the think block. Use only
left, right, centre, near and far in prose. The JSON contains the pixels.
The red cube is right of centre, near the front edge.
{{"action": "push", "object": [472, 391], "toward": [548, 408]}}
{{"action": "jaw", "closed": false, "rotation": -30}}"""

THINK = """Start with [THINK]. Write exactly these two lines, in this order:
scene: <one short sentence about the objects and the box>
plan: <the actions you will take, in words, in order>
Do not put pixels, coordinates, distances or joint angles inside the think block.
Close it with [/THINK], then write the one JSON object exactly as the contract asks."""


def _pixel(name: str, value) -> tuple[float, float]:
    """A finite in-frame [u, v], with the field name in every refusal."""
    try:
        pair = np.asarray(value, dtype=float).reshape(-1)
    except (TypeError, ValueError) as problem:
        raise ValueError(f"{name} must be [u, v]") from problem
    if pair.size != 2:
        raise ValueError(f"{name} must hold two numbers, got {pair.size}")
    if not np.isfinite(pair).all():
        raise ValueError(f"{name} holds a value that is not finite")
    if float(pair.min()) < 0.0 or float(pair.max()) >= SIZE:
        raise ValueError(f"{name} is outside the {SIZE} by {SIZE} picture")
    return float(pair[0]), float(pair[1])


@dataclass(frozen=True)
class Primitive:
    """One intent, the pixels it acts on, or the jaw opening/roll it sets."""

    action: str
    object: tuple[float, float] | None = None
    toward: tuple[float, float] | None = None
    closed: bool | None = None
    rotation: float | None = None

    @classmethod
    def from_object(cls, data: dict) -> "Primitive":
        if not isinstance(data, dict):
            raise ValueError("a primitive must be a JSON object")
        action = str(data.get("action", "")).strip().lower()
        if action not in ACTIONS:
            raise ValueError(f"action must be one of {', '.join(ACTIONS)}")
        if action == "done":
            return cls(action="done")
        if action == "jaw":
            if not isinstance(data.get("closed"), bool):
                raise ValueError("a jaw action needs a boolean `closed`")
            try:
                rotation = float(data["rotation"])
            except (KeyError, TypeError, ValueError) as problem:
                raise ValueError("a jaw action needs a numeric `rotation`") from problem
            if not np.isfinite(rotation):
                raise ValueError("`rotation` must be finite")
            low, high = ROLL_LIMIT_DEG
            if not low <= rotation <= high:
                raise ValueError(f"`rotation` must be between {low:.0f} and {high:.0f} degrees")
            return cls(action="jaw", closed=bool(data["closed"]), rotation=rotation)
        if "object" not in data:
            raise ValueError("a primitive needs an `object` pixel")
        point = _pixel("object", data["object"])
        toward = None
        if action == "push":
            if "toward" not in data:
                raise ValueError("a push needs a `toward` destination pixel")
            toward = _pixel("toward", data["toward"])
        return cls(action=action, object=point, toward=toward)

    def as_object(self) -> dict:
        if self.action == "done":
            return {"action": "done"}
        if self.action == "jaw":
            return {"action": "jaw", "closed": bool(self.closed),
                    "rotation": float(self.rotation)}
        out = {"action": self.action,
               "object": [int(round(self.object[0])), int(round(self.object[1]))]}
        if self.toward is not None:
            out["toward"] = [int(round(self.toward[0])), int(round(self.toward[1]))]
        return out


@dataclass(frozen=True)
class PrimitiveAnswer:
    """One turn: the model's short explanation and the primitive it chose."""

    thought: str
    primitive: Primitive | None
    error: str | None = None

    @property
    def usable(self) -> bool:
        return self.primitive is not None and self.error is None


def parse_primitive(text: str) -> PrimitiveAnswer:
    """Read the first JSON object after the model's clause.

    Prose without an object, an unknown action and an out-of-frame pixel are refusals,
    not guesses. The executor needs to know which field was wrong so the next turn can
    correct it.
    """
    decoder = json.JSONDecoder()
    found = None
    error = "no JSON object in the answer"
    for start, char in enumerate(text):
        if char != "{":
            continue
        try:
            data, _ = decoder.raw_decode(text[start:])
        except (ValueError, TypeError, json.JSONDecodeError) as problem:
            error = str(problem)
            continue
        try:
            found = (start, Primitive.from_object(data))
        except (ValueError, TypeError) as problem:
            error = str(problem)
    if found is None:
        return PrimitiveAnswer(thought=text.strip(), primitive=None, error=error)
    start, primitive = found
    return PrimitiveAnswer(thought=text[:start].strip(), primitive=primitive)


def intent_of(instruction: str) -> str:
    """The action a plain instruction asks for: grab, go, push, or touch by default."""
    text = instruction.lower()
    if any(word in text for word in ("push", "slide", "shove")):
        return "push"
    if any(word in text for word in ("grab", "pick", "grasp", "take", "lift")):
        return "pick"
    if any(word in text for word in ("hover", "go to", "move to", "go over", "go the")):
        return "go"
    return "touch"


def state_line(joints: np.ndarray, grip: float, roll: float, last: str) -> str:
    """The measured state, with the jaw as a closure percentage and no inference.

    A blocked jaw can mean a cube or the bench. The picture decides which; the state
    only says how far the jaws actually closed.
    """
    values = ", ".join(f"{value:+.3f}" for value in joints)
    closed = 100.0 * float(np.clip(grip, 0.0, 1.0))
    return (f"Joints (rad): [{values}]\n"
            f"Jaw closure: {closed:.0f}% closed (0% open, 100% shut)\n"
            f"Roll (rad): {roll:+.3f}\n"
            f"Last command: {last}")


def messages(instruction: str, joints: np.ndarray, grip: float, roll: float,
             last: str, think: bool = False, marked: bool = False,
             previous: str = "") -> list[dict]:
    """One decision; `think` asks for reasoning, `marked` explains the red cross."""
    system = SYSTEM + "\n\n" + THINK if think else SYSTEM
    marker = ("The red cross marks the pixel you chose on the previous turn; compare "
              "it with the object before choosing again.\n" if marked else "")
    history = previous.strip() + "\n" if previous.strip() else ""
    return [
        {"role": "system", "content": [{"type": "text", "text": system}]},
        {"role": "user", "content": [
            {"type": "image"},
            {"type": "text",
             "text": history + marker + f"Task: {instruction}\n"
                     + state_line(joints, grip, roll, last)},
        ]},
    ]
