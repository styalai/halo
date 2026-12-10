from __future__ import annotations

import json
from pathlib import Path

import pytest

from PIL import Image

from tools import build_multiturn
from tools.build_multiturn import (actions_of, generate, relational_pair,
                                   with_recovery_and_done)
from tools.eval_multiturn import records_for, score
from tools.replay_multiturn import run_episode, summarise
from vla.primitives import SYSTEM


def user(text: str, image: bool = True) -> dict:
    content = [{"type": "image", "image": "/data/images/a.jpg"}] if image else []
    content.append({"type": "text", "text": text})
    return {"role": "user", "content": content}


def assistant(action: str, think: bool = False) -> dict:
    prefix = ("[THINK]\nscene: three objects.\nplan: Pick the red cube, carry it left of the "
              "blue cube, lower it, and release it. Then push the green cube near the "
              "box.\n[/THINK]\n") if think else ""
    return {"role": "assistant", "content": [{"type": "text", "text": prefix + action}]}


def episode() -> dict:
    return {"seed": 10000, "messages": [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
        user("Task: put the red cube left of the blue cube, then push the green cube near the box\nJoints (rad): []\nJaw closure: 0% closed\nLast command: home"),
        assistant('{"action":"pick","object":[100,200]}', think=True),
        user("Task: keep going\nJoints (rad): []\nJaw closure: 100% closed\nLast command: holding red"),
        assistant('{"action":"place","object":[300,200]}'),
        user("Task: keep going\nJoints (rad): []\nJaw closure: 100% closed\nLast command: red placed, jaws open"),
        assistant('{"action":"push","object":[400,200],"toward":[450,200]}'),
    ]}


def test_recovery_repeats_the_failed_goal_then_finishes_the_plan():
    row = with_recovery_and_done(episode(), 0)
    assert row["recovery"] == "pick"
    assert actions_of(row) == ["pick", "pick", "place", "push", "done"]
    assert row["messages"][3]["content"][0]["type"] == "text"
    assert "no next subgoal" not in row["messages"][3]["content"][0]["text"]
    assert any("Jaw closure: 0% closed" in part["text"]
               for message in row["messages"] if message["role"] == "user"
               for part in message["content"] if part["type"] == "text")
    answers = [message for message in row["messages"] if message["role"] == "assistant"]
    assert all("[THINK]" not in message["content"][0]["text"] for message in answers[1:])


def test_eval_reads_every_assistant_turn(tmp_path: Path):
    row = with_recovery_and_done(episode(), 3)
    row["episode"] = "one"
    (tmp_path / "validation.jsonl").write_text(json.dumps(row) + "\n")
    (tmp_path / "images").mkdir()
    Image.new("RGB", (640, 640)).save(tmp_path / "images" / "a.jpg")
    records = records_for([row], tmp_path)
    assert [record["wanted"] for record in records] == ["pick", "place", "push", "done"]
    assert [record["turn"] for record in records] == [0, 1, 2, 3]

    class FakePolicy:
        def batch(self, items, max_new_tokens):
            assert len(items[0][1]) == 2
            assert len(items[-1][1]) == 8
            return [
                '[THINK]plan[/THINK]\n{"action":"pick","object":[100,200]}',
                '{"action":"place","object":[300,200]}',
                '{"action":"push","object":[400,200],"toward":[450,200]}',
                '{"action":"done"}',
            ]

    summary, scored = score(FakePolicy(), tmp_path, [row], batch=4)
    assert summary["total"]["action_match_pct"] == 100.0
    assert summary["total"]["sequence_match_pct"] == 100.0
    assert summary["by_action"]["done"]["action_match_pct"] == 100.0
    assert summary["total"]["later_think_violation_pct"] == 0.0
    assert len(scored) == 4


def test_a_pixel_that_rounds_to_the_edge_stays_inside_the_picture():
    from tools.build_contract_thinking import action_json
    from vla.primitives import parse_primitive

    answer = parse_primitive(action_json("pick", u=639.6, v=639.6))
    assert answer.usable
    assert answer.primitive.object == (639.0, 639.0)


def test_an_episode_with_an_unreadable_turn_is_refused_not_indexed_past():
    row = episode()
    row["messages"][6] = assistant('{"action":"push","object":[640,200],'
                                   '"toward":[450,200]}')
    with pytest.raises(ValueError, match="readable actions"):
        with_recovery_and_done(row, 0)


def test_one_broken_scene_does_not_end_the_build(tmp_path: Path, monkeypatch):
    good = relational_pair(episode())

    def broken(seed, images, mount):
        row = json.loads(json.dumps(good))
        row["messages"][4] = assistant('{"action":"place","object":[700,200]}')
        return {"seed": seed, "box": None, "rel": row, "triple": None}

    calls = {"n": 0}

    def candidates(seed, images, mount):
        calls["n"] += 1
        return broken(seed, images, mount) if calls["n"] == 3 else {
            "seed": seed, "box": None, "rel": good, "triple": None}

    monkeypatch.setattr(build_multiturn, "candidates", candidates)
    rows = generate(tmp_path, 400, 6)
    assert len(rows) == 6          # the broken scene was skipped, the build went on


def test_a_relational_pair_drops_the_push_clause_and_keeps_two_goals():
    row = relational_pair(episode())
    assert actions_of(row) == ["pick", "place"]
    task = row["messages"][1]["content"][-1]["text"]
    assert "then push" not in task and "put the red cube left of the blue cube" in task
    plan = row["messages"][2]["content"][0]["text"]
    assert "Then push" not in plan and "Pick the red cube" in plan
    assert len(row["messages"]) == 5


def test_the_mix_makes_relational_placement_the_majority(tmp_path: Path, monkeypatch):
    box = episode()
    box["messages"] = episode()["messages"][:5]
    rel = relational_pair(episode())
    triple = episode()
    monkeypatch.setattr(build_multiturn, "candidates",
                        lambda seed, images, mount: {"seed": seed, "box": box,
                                                     "rel": rel, "triple": triple})
    rows = generate(tmp_path, 200, 8, push_budget=2)
    kinds = [row["kind"] for row in rows]
    assert kinds.count("rel") == 4 and kinds.count("box") == 2
    assert kinds.count("triple") == 2      # the budget allows exactly two
    assert sum("push" in actions_of(row) for row in rows) == 2


def test_oracle_replay_retries_the_current_goal(tmp_path: Path):
    row = with_recovery_and_done(episode(), 3)
    row["episode"] = "one"
    (tmp_path / "images").mkdir()
    Image.new("RGB", (640, 640)).save(tmp_path / "images" / "a.jpg")

    class FakePolicy:
        def __init__(self):
            self.answers = iter([
                '{"action":"pick","object":[100,200]}',
                '{"action":"push","object":[400,200],"toward":[450,200]}',
                '{"action":"place","object":[300,200]}',
                '{"action":"push","object":[400,200],"toward":[450,200]}',
                '{"action":"done"}',
            ])
            self.conversations = []

        def __call__(self, images, conversation, max_new_tokens):
            self.conversations.append(conversation)
            return next(self.answers)

    policy = FakePolicy()
    result = run_episode(policy, row, tmp_path, {}, max_attempts=2)
    assert result["completed"]
    assert result["retries"] == 1
    assert [record["wanted"] for record in result["records"]] == [
        "pick", "place", "place", "push", "done"]
    assert "retry" in policy.conversations[2][-1]["content"][0]["text"]
    assert summarise([result])["oracle_replay_completed_pct"] == 100.0
