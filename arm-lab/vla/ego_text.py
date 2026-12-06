"""The command language the model speaks: one ego command per turn.

    move forward small
    turn pan_left medium
    grip close

Three words, a fixed vocabulary, and no numbers: a 3B model chooses a word far more
reliably than it writes a coordinate, and a wrong word costs one small step.
"""

from __future__ import annotations

from robot.ego import ANGLE, DIRS, SIZE, TURN

DIRECTIONS = tuple(DIRS)
TURNS = tuple(TURN)
GRIPS = ("open", "close")

# Commands whose expansion belongs to the controller, not to the model: one word, many
# small motions. They are what makes a weak policy viable — the model decides *what*, the
# controller decides *how much*.
PRIMITIVES = ("grasp", "search", "retreat")


def is_primitive(name: str) -> bool:
    return name in PRIMITIVES


def to_text(command: dict) -> str:
    """A command as the model should write it. No size: the controller chooses it."""
    if command.get("command") == "move":
        return f"move {command['direction']}"
    if command.get("command") == "turn":
        return f"turn {command['name']}"
    if command.get("command") == "grip":
        return f"grip {command['state']}"
    if command.get("command") in PRIMITIVES:
        return str(command["command"])
    raise ValueError(f"not a command: {command!r}")


def parse_all(text: str) -> list[dict]:
    """Every valid command in an answer, in order.

    A small model often writes two lines when asked for one — "turn pan_right small" then
    "move forward large". Running only the first made the arm turn on the spot and look
    stuck; running both is what the model said to do.
    """
    commands = []
    for line in text.splitlines():
        found = parse(line)
        if found is not None:
            commands.append(found)
    return commands


def parse(text: str) -> dict | None:
    """The first valid command in an answer, or None.

    Deliberately forgiving about the wrapper — a thought, a code fence, a sentence before
    it — and strict about the command itself: an unknown word is a refusal, not a guess.
    """
    for line in text.splitlines():
        words = line.strip().strip("`.,:;!").lower().split()
        if not words:
            continue
        # a small model writes the terse form as often as the full one: "close",
        # "forward", "pan_left". Accept both rather than refuse a command it meant.
        if len(words) == 1 and words[0] in GRIPS:
            return {"command": "grip", "state": words[0]}
        if len(words) == 1 and words[0] in DIRS:
            return {"command": "move", "direction": words[0], "size": "small"}
        if len(words) == 1 and words[0] in TURN:
            return {"command": "turn", "name": words[0], "size": "small"}
        if len(words) == 1 and words[0] in PRIMITIVES:
            return {"command": words[0]}
        if words[0] == "grip" and len(words) >= 2 and words[1] in GRIPS:
            return {"command": "grip", "state": words[1]}
        if words[0] == "move" and len(words) >= 2 and words[1] in DIRS:
            return {"command": "move", "direction": words[1], "size": "small"}
        if words[0] == "turn" and len(words) >= 2 and words[1] in TURN:
            return {"command": "turn", "name": words[1], "size": "small"}
    return None


SYSTEM = """You control a robotic arm. The picture comes from a camera mounted on the hand,
looking down: the jaws are along the bottom edge of the image, a little right of centre,
and the table spreads out above them. What sits just above the jaws is what they will
reach next. Moving the hand slides the table the other way in the picture.

Find the object first: it is usually not in the picture at the start. `search` sweeps the
arm across the table and shows you four frames; `move forward` and `move back` change how
far away you are. Turning does not move the hand — rolling spins the view on the spot, so
a roll will never bring the cube closer.

Answer with one command and nothing else, copied from this list:

search          sweep the arm across the table; four frames, looking for the cube
grasp           close the jaws on what is in front of them
retreat         back off and look again
move forward    the hand travels towards what the camera sees
move back       the hand travels away from what it sees
move left       the hand moves left in the picture
move right      the hand moves right in the picture
move up         the hand moves up in the picture
move down       the hand moves down in the picture
turn pan_left   swing the whole arm so the camera looks left
turn pan_right  swing the whole arm so the camera looks right
turn tilt_up    tilt the camera up
turn tilt_down  tilt the camera down
turn roll_cw    spin the view clockwise, the hand does not move
turn roll_ccw   spin the view anticlockwise, the hand does not move
grip close      close the jaws
grip open       open the jaws
"""
