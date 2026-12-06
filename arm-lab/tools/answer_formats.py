"""Answer shapes and system prompts for the pointing dataset.

The label is always the same two integers. What changes is how the request asks for
them, so the model does not tie the answer to one key name. A caller can ask for
`{"pixel": [u, v]}`, `{"object": [u, v]}` or `{"col": u, "row": v}` and get the same
point.

`FORMATS` is the list of shapes. `answer` writes one, `parse` reads any of them, and
`system_prompt` writes the system text that states the expected shape.
"""

from __future__ import annotations

import json
import math

FORMATS = (
    {"answer_key": "point", "answer_style": "list"},
    {"answer_key": "pixel", "answer_style": "list"},
    {"answer_key": "target", "answer_style": "list"},
    {"answer_key": "object", "answer_style": "list"},
    {"answer_key": "uv", "answer_style": "pair"},
    {"answer_key": "col", "answer_style": "pair"},
)

PAIR_KEYS = {"uv": ("u", "v"), "col": ("col", "row")}
LIST_KEYS = tuple(item["answer_key"] for item in FORMATS
                  if item["answer_style"] == "list")

TEMPLATES = (
    """You are the pointing module of a 6-DOF SO-101 arm. One fixed camera looks at a
table with small objects. {note}

Objects may be a cube, slab, prism or cylinder, in red, green, blue, yellow,
orange or purple, and small, medium or large.

Find the exact pixel where the jaw tip must go. The request may name the object
centre, its top tip, its closest corner, its top centre or the closest point on
its top rim.

Answer with exactly one JSON object on its own line, in this shape:

{example}

The two numbers are the pixel column and row, both integers from 0 to 639:
column 0 is the left edge, row 0 the top edge. Use two integers and no decimals.
Write no other text.""",
    """You are the visual pointer for a SO-101 arm. {note}

Locate the requested object part and return the exact integer pixel where the jaw
tip should be. The request can ask for a centre, top tip, closest corner, top
centre or closest point on a rim.

Reply with exactly this shape and nothing else:

{example}

Both numbers are pixel column and row in 0..639. No decimals, no explanation.""",
    """You are the eye of a robot arm. Read the request, find the named part of the
object, and give the pixel where the jaw tip belongs. {note}

The request may name a centre, top tip, closest corner, top centre or closest
rim point.

Return exactly this shape, with two integers from 0 to 639, and no other text:

{example}""",
)


def format_for(index: int) -> dict:
    """The shape for the index-th row, cycling through every format in turn."""
    return dict(FORMATS[index % len(FORMATS)])


def format_of(row: dict) -> dict:
    """The shape a dataset row already carries, defaulting to a flat point."""
    return {"answer_key": row.get("answer_key", "point"),
            "answer_style": row.get("answer_style", "list")}


def variant_for(index: int) -> int:
    """The system-prompt voice for the index-th row, cycling through every voice."""
    return (index // len(FORMATS)) % len(TEMPLATES)


def answer(fmt: dict, point) -> str:
    """One row's answer text, in the shape the row's system prompt asks for."""
    u, v = int(round(float(point[0]))), int(round(float(point[1])))
    if fmt["answer_style"] == "pair":
        left, right = PAIR_KEYS[fmt["answer_key"]]
        data = {left: u, right: v}
    else:
        data = {fmt["answer_key"]: [u, v]}
    return json.dumps(data, separators=(",", ":"))


def example(fmt: dict) -> str:
    return answer(fmt, (431, 319))


def system_prompt(fmt: dict, variant: int = 0, crop: int | None = None) -> str:
    if crop:
        note = (f"The image is a {crop} by {crop} crop from a 640 by 640 picture, "
                "enlarged to 640 by 640. Answer in pixels of this crop.")
    else:
        note = "The image is 640 by 640 pixels."
    return TEMPLATES[variant % len(TEMPLATES)].format(example=example(fmt), note=note)


def _pairs(data) -> dict:
    """Every point a JSON object carries, keyed by the format name."""
    found = {}
    if not isinstance(data, dict):
        return found
    for key in LIST_KEYS:
        value = data.get(key)
        if not isinstance(value, (list, tuple)) or len(value) != 2:
            continue
        try:
            pair = [float(value[0]), float(value[1])]
        except (TypeError, ValueError):
            continue
        if all(math.isfinite(number) for number in pair):
            found[key] = pair
    for key, (left, right) in PAIR_KEYS.items():
        if left not in data or right not in data:
            continue
        try:
            pair = [float(data[left]), float(data[right])]
        except (TypeError, ValueError):
            continue
        if all(math.isfinite(number) for number in pair):
            found[key] = pair
    return found


def parse(text: str, expected: str | None = None):
    """The point in the text, preferring the format the row asked for.

    Returns None when no JSON object carries two numbers.
    """
    decoder = json.JSONDecoder()
    fallback = None
    for start, char in enumerate(text):
        if char != "{":
            continue
        try:
            data, _ = decoder.raw_decode(text[start:])
        except (ValueError, TypeError, json.JSONDecodeError):
            continue
        found = _pairs(data)
        if expected and expected in found:
            return found[expected]
        for value in found.values():
            fallback = value
    return fallback
