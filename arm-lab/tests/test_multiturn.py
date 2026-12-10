from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from tools import build_multiturn
from tools.build_multiturn import actions_of, generate, with_recovery_and_done
from tools.eval_multiturn import records_for, score
from tools.replay_multiturn import run_episode, summarise
from vla.primitives import SYSTEM


def user(text: str, image: bool = True) -> dict:
    content = [{"type": "image", "image": "/data/images/a.jpg"}] if image else []
    content.append({"type": "text", "text": text})
    return {"role": "user", "content": content}


def assistant(action: str, think: bool = False) -> dict:
    prefix = "[THINK]\nscene: three objects.\nplan: pick, place, push.[/THINK]\n" if think else ""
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


def test_the_push_budget_stops_the_mix_going_over_the_limit(tmp_path: Path, monkeypatch):
    triple = episode()                        # pick, place, push
    pair = episode()
    pair["messages"] = pair["messages"][:5]   # pick, place
    monkeypatch.setattr(build_multiturn, "candidates",
                        lambda seed, images, mount: {"seed": seed, "pair": pair,
                                                     "triple": triple})
    rows = generate(tmp_path, 100, 6, push_budget=2)
    assert len(rows) == 6
    assert sum("push" in actions_of(row) for row in rows) == 2
    assert [len(actions_of(row)) for row in rows] == [5, 5, 3, 3, 3, 3]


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
