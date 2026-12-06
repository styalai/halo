"""The exact words the model is given, and the exact shape it must answer in.

The prompt is the contract: the fine-tuned model will only be as good as what this
file says, and a change here changes what the dataset rows mean. It stays in one
place so the player and the recorder cannot drift apart.
"""

from __future__ import annotations

import numpy as np

from vla.schema import FIELDS, LIMITS, WAYPOINTS, describe_grip

SYSTEM = f"""You control a 6-DOF SO-101 arm over a table with four 3 cm cubes (red, green, blue,
yellow) and an open green box.

State is in metres and radians, origin at the arm's base: x to the arm's right, y away
from it across the table, z up. A cube lying on the table has its centre at z = 0.015 and
its top at z = 0.03.

The point you steer is between the fingertips. The fingers hang 5 cm below it and stand
3.5 cm apart at grip 0.65.
Travel with the jaws at z = 0.07. To grip, go down to z = 0.01 with grip 0.65, then close
to grip 1.0.
Reachable: x {LIMITS["x"][0]:.2f} to {LIMITS["x"][1]:.2f}, y {LIMITS["y"][0]:.2f} to {LIMITS["y"][1]:.2f}, z {LIMITS["z"][0]:.3f} to {LIMITS["z"][1]:.2f}.

Each turn gives you two pictures: the scene before your last move and after it. Answer in
two short clauses — where the cube is now (left, right or centre; close, middle or far;
and how many cm), then what changed since the previous picture — then one JSON object on
its own line:
The red cube is right of the jaws, far, about 22 cm out. Since the last picture the jaws
went 6 cm down and now sit over it.
{{"x": 0.10, "y": 0.22, "z": 0.07, "grip": 0.65, "roll": 0.0}}
x, y, z: where the jaws grip. grip: {LIMITS["grip"][0]:.0f} open, {LIMITS["grip"][1]:.0f} shut.
roll: jaws turned about the tool axis, {LIMITS["roll"][0]:.2f} to {LIMITS["roll"][1]:.2f}."""


def state_line(joints: np.ndarray, grip: float, roll: float, last: str,
               commanded: float | None = None) -> str:
    """The measured pose, in the same units the answer has to use.

    The jaw is reported as a 0-to-1 grip, not as the radians the actuator takes: given
    both, the model copied the radian value into its answer (grip 1.745) and the clamp
    turned it into "shut" when it meant "open".
    """
    values = ", ".join(f"{value:+.3f}" for value in joints)
    return (f"Joints (rad): [{values}]\n"
            f"Grip: {grip:.2f}   ({describe_grip(grip, commanded)})  (0 = open, 1 = shut)\n"
            f"Roll (rad): {roll:+.3f}\n"
            f"Last command: {last}")


def user_turn(instruction: str, joints: np.ndarray, grip: float, roll: float, last: str,
              commanded: float | None = None, previous: bool = False) -> list[dict]:
    """One user message: the picture(s), the task, and the state it is deciding from.

    With `previous`, the turn carries the frame from before the last move as well as the
    one after it, so the model can compare what it expected with what happened. The
    first decision of an episode has nothing to compare against.
    """
    header = ("Picture 1 is before your last move, picture 2 after it.\n"
              if previous else "")
    content = ([{"type": "image"}, {"type": "image"}] if previous else [{"type": "image"}])
    content.append({"type": "text",
                    "text": header + f"Task: {instruction}\n"
                    + state_line(joints, grip, roll, last, commanded)})
    return [{"role": "user", "content": content}]


def drop_pictures(turn: list[dict]) -> list[dict]:
    """The same turn with its image replaced by a note, for turns outside the window."""
    out = []
    for message in turn:
        content = [{"type": "text", "text": "[an earlier view of the scene]"}
                   if part.get("type") == "image" else part
                   for part in message["content"]]
        out.append({**message, "content": content})
    return out


def conversation(instruction: str, joints: np.ndarray, grip: float, roll: float, last: str,
                 turns: list[dict] | None = None, keep: int = 3,
                 commanded: float | None = None,
                 previous_image=None) -> tuple[list[dict], list]:
    """The whole episode as one conversation, and the pictures it refers to, in order.

    Every turn keeps its words; only the last `keep` keep their picture. A 640-pixel
    frame costs about 450 tokens, so replaying a dozen of them makes the prefill, not
    the model, the slow part: measured 10 s, then 15, then 33 as the episode went on.
    """
    conversation = [{"role": "system", "content": [{"type": "text", "text": SYSTEM}]}]
    pictures = []
    turns = turns or []
    for index, turn in enumerate(turns):
        if len(turns) - index <= keep:
            conversation.extend(turn["user"])
            pictures.extend(turn["images"])      # each turn carries its before and after
        else:
            conversation.extend(drop_pictures(turn["user"]))
        conversation.append(turn["assistant"])
    conversation.extend(user_turn(instruction, joints, grip, roll, last, commanded,
                                  previous=previous_image is not None))
    if previous_image is not None:
        pictures.append(previous_image)
    return conversation, pictures


def messages(instruction: str, joints: np.ndarray, grip: float, roll: float,
             last: str) -> list[dict]:
    """One turn on its own, for tests and for the first decision of an episode."""
    return conversation(instruction, joints, grip, roll, last)[0]
