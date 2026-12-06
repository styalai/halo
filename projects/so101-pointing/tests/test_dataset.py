"""A recorded episode must be a conversation the policy can actually be trained on.

The loop is: the expert moves, the recorder writes one turn per move, the builder joins
them into a conversation. If any link drifts, training silently learns the wrong thing —
so the checks here are the contract between them, including that every assistant turn is
readable by the very parser the pilot uses at run time.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from mj.executor import MujocoArm
from mj.scene import Scene
from robot.control import Executor
from robot.kinematics import ready_q
from robot.model import arm_state
from tools.build_dataset import episode_row
from tools.record import record_episode
from vla.parse import parse_answer
from vla.prompt import SYSTEM


def _one_episode() -> tuple[dict, Path]:
    arm = arm_state()
    scene = Scene(seed=0)
    scene.reset(0)
    scene.set_joints(ready_q(arm), 0.0)
    scene.control(0.8)
    folder = Path(tempfile.mkdtemp()) / "0000"
    folder.mkdir()
    executor = Executor(MujocoArm(scene, arm), arm)
    meta = record_episode(scene, executor, arm, "red", 320, folder)
    assert meta["success"], "the expert failed, so there is nothing to learn from"
    # rows carry paths relative to the dataset root, as they do on the hub
    return episode_row(folder, prefix="episodes/"), folder


def test_a_recorded_episode_becomes_one_conversation():
    row, _ = _one_episode()
    turns = row["turns"]
    assert row["messages"][0]["role"] == "system"
    assert row["messages"][0]["content"][0]["text"] == SYSTEM
    assert len(row["messages"]) == 1 + 2 * turns
    # every turn shows the frame after the last move, and every turn but the first also
    # shows the frame before it, so the model can compare the two
    pictures = sum(1 for part in (m for message in row["messages"] if message["role"] == "user"
                                  for m in message["content"]) if part["type"] == "image")
    assert len(row["images"]) == pictures, "one picture per placeholder"
    assert pictures == 2 * turns - 1
    for index, (user, assistant) in enumerate(zip(row["messages"][1::2], row["messages"][2::2])):
        assert user["role"] == "user" and assistant["role"] == "assistant"
        assert user["content"][0]["type"] == "image"
        assert "Task: put the red cube in the box" in user["content"][-1]["text"]
        if index:
            assert user["content"][1]["type"] == "image"
            assert user["content"][-1]["text"].startswith("Picture 1 is before your last move")


def test_every_assistant_turn_parses_with_the_runtime_parser():
    row, _ = _one_episode()
    for assistant in row["messages"][2::2]:
        answer = parse_answer(assistant["content"][0]["text"])
        assert answer.usable and answer.complete, answer.error or answer.notes


def test_the_pictures_exist_and_load():
    row, folder = _one_episode()
    for image in row["images"]:
        path = folder.parent / image.replace("episodes/", "")
        assert path.exists(), image
        assert path.suffix == ".jpg"
        assert path.stat().st_size > 2000, "a 320px scene frame is bigger than this"


def test_the_turn_carries_the_state_it_was_recorded_at():
    row, _ = _one_episode()
    for turn, user in zip(range(row["turns"]), row["messages"][1::2]):
        text = user["content"][-1]["text"]
        assert "Joints (rad):" in text and "Grip:" in text and "Last command:" in text
        if turn == 0:
            assert "Last command: home" in text
