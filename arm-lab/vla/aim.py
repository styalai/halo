"""What the model is asked, and the rules that turn it into motion.

The model does one thing: three coarse judgements about the picture.

    where   left | centre | right     the object's x against the jaws' own pixel
    height  above | level | below     the same for y
    size    far | near                how big it looks

Plain code does the rest, so the policy is deterministic, inspectable, and testable
without a model at all. That split is the point: coarse classification is what a small
vision model is good at, and choosing the command is what code is good at.
"""

from __future__ import annotations

WHERE = ("left", "centre", "right")
HEIGHT = ("above", "level", "below")
SIZE = ("far", "near")
OPPOSITE = {"left": "right", "right": "left", "up": "down", "down": "up",
            "forward": "back", "back": "forward"}

# The jaws' own pixel in the wrist image: measured at 320 px with the object between the
# fingers. Measured with the side mount rolled 90 degrees: the grasp point lands right of
# centre and a little above it, which is where the jaws are in that view.
AIM_U, AIM_V = 232.0, 122.0
TOL = 18.0          # pixels either side of the aim point that still count as centred
NEAR_PX = 70.0      # an object this wide in the image is close enough to grip


def classify(u: float, v: float, width_px: float, aim=(AIM_U, AIM_V),
             tol: float = TOL, near_px: float = NEAR_PX) -> dict:
    """The three judgements, from where the object projects and how wide it looks."""
    where = "left" if u < aim[0] - tol else ("right" if u > aim[0] + tol else "centre")
    height = "above" if v < aim[1] - tol else ("below" if v > aim[1] + tol else "level")
    size = "near" if width_px >= near_px else "far"
    return {"where": where, "height": height, "size": size}


def format(judgement: dict) -> str:
    return (f"where={judgement['where']} height={judgement['height']} "
            f"size={judgement['size']}")


def parse(text: str) -> dict | None:
    """Read `where=right height=above size=far`, `right above far`, or `done`."""
    low = text.lower()
    if "done" in low.split():
        return {"done": True}
    found = {}
    for word in low.replace("=", " ").replace(",", " ").split():
        if word in WHERE:
            found["where"] = word
        elif word in HEIGHT:
            found["height"] = word
        elif word in SIZE:
            found["size"] = word
    if len(found) == 3:
        return found
    return None


def command(judgement: dict, step_size: str | None = None) -> dict | None:
    """The rule table: one judgement, one command.

    Alignment first, then approach, then grip. `size` from the model is not used for the
    step — the controller chooses it — so a single wrong word cannot turn a nudge into a
    lunge.
    """
    if judgement.get("done"):
        return {"command": "grip", "state": "close"}
    size = step_size or "medium"
    where, height = judgement["where"], judgement["height"]
    if where == "left":
        return {"command": "move", "direction": "left", "size": size}
    if where == "right":
        return {"command": "move", "direction": "right", "size": size}
    if height == "above":
        return {"command": "move", "direction": "up", "size": size}
    if height == "below":
        return {"command": "move", "direction": "down", "size": size}
    if judgement["size"] == "far":
        return {"command": "move", "direction": "forward", "size": size}
    return {"command": "grip", "state": "close"}


class Steps:
    """The controller's step size: medium, halved the moment the model reverses.

    An oscillation between left and right is the failure we watched for a minute, and it
    costs nothing to damp: each reversal halves the step, and three steps without a
    reversal restore it.
    """

    def __init__(self) -> None:
        self.size = "medium"
        self.last: str | None = None
        self.since = 0

    def for_direction(self, direction: str) -> str:
        if self.last is not None and OPPOSITE.get(direction) == self.last:
            self.size = "small"
            self.since = 0
        else:
            self.since += 1
            if self.since >= 3:
                self.size = "medium"
                self.since = 0
        self.last = direction
        return self.size
