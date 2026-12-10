"""Conversation formatting for multi-goal episodes, with no simulator import.

Data generation, teacher-forced evaluation and oracle replay all read the same row
format. Keeping the helpers here means the GPU evaluation job does not need MuJoCo.
"""

from __future__ import annotations

import json

from vla.primitives import parse_primitive

DONE = {"role": "assistant", "content": [{"type": "text", "text": '{"action":"done"}'}]}
LATER = ("continue with the plan", "keep going", "do the next step", "finish the plan")
WORDINGS = (
    ("put the ", "place the "),
    ("put the ", "move the "),
    (", then push ", ", and after that push "),
    (", then push ", "; next, push "),
)


def image_of(message: dict) -> str | None:
    return next((part["image"] for part in message["content"]
                 if part.get("type") == "image"), None)


def text_of(message: dict) -> str:
    return next(part["text"] for part in message["content"] if part["type"] == "text")


def actions_of(row: dict) -> list[str]:
    actions = []
    for message in row["messages"]:
        if message["role"] != "assistant":
            continue
        parsed = parse_primitive(text_of(message))
        if parsed.usable:
            actions.append(parsed.primitive.action)
    return actions


def plain_copy(message: dict) -> dict:
    """The same action without the think block, for a repeated attempt."""
    parsed = parse_primitive(text_of(message))
    if not parsed.usable:
        raise ValueError("cannot repeat an unusable assistant action")
    text = json.dumps(parsed.primitive.as_object(), separators=(",", ":"))
    return {"role": "assistant", "content": [{"type": "text", "text": text}]}


def feedback(previous_user: dict, last: str, wording: str, image: bool = False) -> dict:
    """Execution feedback only: no remaining-plan or next-subgoal hint."""
    old = text_of(previous_user)
    state = old.split("\n", 1)[1] if "\n" in old else old
    state = state.split("Last command:", 1)[0].rstrip()
    content = []
    path = image_of(previous_user)
    if image and path is not None:
        content.append({"type": "image", "image": path})
    content.append({"type": "text", "text": (
        f"Task: {wording}\n{state}\nLast command: {last}")})
    return {"role": "user", "content": content}


def reword_task(row: dict, variant: int) -> None:
    """Paraphrase the instruction so the model does not key on one phrasing."""
    message = row["messages"][1]
    for part in message["content"]:
        if part["type"] != "text":
            continue
        head, rest = part["text"].split("\n", 1)
        task = head.removeprefix("Task: ")
        old, new = WORDINGS[variant % len(WORDINGS)]
        if old in task:
            task = task.replace(old, new, 1)
        part["text"] = f"Task: {task}\n{rest}"


def task_of(row: dict) -> str:
    return text_of(row["messages"][1]).splitlines()[0].removeprefix("Task: ")
