"""Read the model's answer without trusting it.

A 3B model that has never seen a waypoint will answer with prose, with three numbers,
with a code fence, or with six numbers and a sentence after them. The parser's job is
to take what is genuinely there, clamp what is out of range, and report the rest — a
rejection is a measurement, not an error, so it never raises.

Two shapes are understood. A JSON object is the contract:

    {"x": 0.04, "y": -0.24, "z": 0.07, "grip": 0.65, "roll": 0.0}

A positional array is still read, because it was the contract before and an answer
written that way is not worth throwing away:

    [[0.04, -0.24, 0.065, 0.0, 0.6, 0.0]]
"""

from __future__ import annotations

import json
import re

from vla.schema import LIMITS, WAYPOINTS, Answer, Waypoint

_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)
REQUIRED = ("x", "y", "z")


def _last_object(text: str) -> tuple[dict | None, int]:
    """The last `{...}` in the text that actually parses, and where it starts."""
    decoder = json.JSONDecoder()
    for start in reversed([index for index, char in enumerate(text) if char == "{"]):
        try:
            value, _ = decoder.raw_decode(text[start:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value, start
    return None, -1


def _last_array(text: str) -> tuple[str | None, int]:
    """The last `[[ ... ]]` in the text, matched by nesting rather than by regex."""
    end = text.rfind("]]")
    while end != -1:
        start = text.rfind("[[", 0, end)
        if start != -1:
            return text[start:end + 2], start
        end = text.rfind("]]", 0, end)
    return None, -1


def _rows(payload) -> list[list[float]] | str:
    if not isinstance(payload, list):
        return "the answer is not a list"
    if payload and not isinstance(payload[0], list):
        payload = [payload]          # one waypoint written without its own brackets
    if not payload:
        return "the list is empty"
    rows = []
    for index, row in enumerate(payload):
        if not isinstance(row, list) or len(row) not in (5, 6):
            return f"waypoint {index + 1} is not five numbers"
        try:
            rows.append([float(value) for value in row][:5])
        except (TypeError, ValueError):
            return f"waypoint {index + 1} holds something that is not a number"
    return rows


def _from_object(data: dict, fallback_roll: float) -> tuple[list[Waypoint], list[str], str]:
    absent = [name for name in REQUIRED if name not in data]
    if absent:
        return [], [], "the object is missing " + ", ".join(absent)
    notes = []
    missing = [name for name in ("grip", "roll") if name not in data]
    if missing:
        notes.append("defaulted " + ", ".join(missing))
    return [Waypoint.from_object(data, fallback_roll)], notes, ""


def _finish(thought: str, waypoints: list[Waypoint], notes: list[str]) -> Answer:
    clamped = []
    fitted = []
    for index, point in enumerate(waypoints):
        fit = point.clamped()
        for name in ("x", "y", "z", "grip", "roll"):
            before, after = getattr(point, name), getattr(fit, name)
            # A clamp smaller than half a millimetre is rounding, not the model asking
            # for something out of reach; counting it made a valid answer look off-format.
            if abs(before - after) > 5e-4:
                clamped.append(f"waypoint {index + 1} {name} {before:+.3f} -> {after:+.3f}")
        fitted.append(fit)
    if len(fitted) != WAYPOINTS:
        notes.append(f"{len(fitted)} waypoints, expected {WAYPOINTS}")
    return Answer(thought=thought, waypoints=tuple(fitted), notes=tuple(notes),
                  clamped=tuple(clamped))


def parse_answer(text: str, fallback_roll: float = 0.0) -> Answer:
    """(thought, waypoints, complaint) from the model's raw reply.

    `fallback_roll` is used when the model leaves the wrist angle out: holding the
    current one is safer than snapping to zero.
    """
    body = text.strip()
    fenced = _FENCE.search(body)
    candidate = fenced.group(1) if fenced else body

    data, at = _last_object(candidate)
    if data is not None:
        waypoints, notes, problem = _from_object(data, fallback_roll)
        if waypoints:
            return _finish(candidate[:at].strip(), waypoints, notes)
        if _last_array(candidate)[0] is None:
            return Answer(thought=candidate[:at].strip(), waypoints=(), error=problem)

    array, at = _last_array(candidate)
    if array is None:
        return Answer(thought=body, waypoints=(), error="no {…} object or [[...]] array in the answer")
    try:
        payload = json.loads(array)
    except json.JSONDecodeError as problem:
        return Answer(thought=candidate[:at].strip(), waypoints=(), error=f"invalid JSON: {problem}")

    rows = _rows(payload)
    if isinstance(rows, str):
        return Answer(thought=candidate[:at].strip(), waypoints=(), error=rows)
    return _finish(candidate[:at].strip(), [Waypoint(*row) for row in rows], [])
