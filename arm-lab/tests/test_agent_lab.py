"""The loop's judgement is arithmetic on measured numbers, and its tool call is one object."""

from __future__ import annotations

from tools.agent_lab import passed, tool_call


def test_a_pick_needs_both_numbers():
    assert passed({"contact_mm": 7.0, "closed_pct": 84.0}, "pick")
    assert not passed({"contact_mm": 34.0, "closed_pct": 95.0}, "pick")
    assert not passed({"contact_mm": 5.0, "closed_pct": 96.0}, "pick")
    assert not passed({"contact_mm": None, "closed_pct": 84.0}, "pick")


def test_a_touch_uses_the_competition_gate():
    assert passed({"contact_mm": 23.0}, "touch")
    assert not passed({"contact_mm": 44.0}, "touch")
    assert not passed({"contact_mm": None}, "touch")


def test_go_always_passes():
    assert passed({}, "go")


def test_tool_call_reads_the_first_object_with_a_tool():
    call = tool_call('Sure. {"tool": "act", "action": "pick", "u": 1, "v": 2}')
    assert call == {"tool": "act", "action": "pick", "u": 1, "v": 2}
    assert tool_call("no json here") is None
    assert tool_call('{"action": "pick"}') is None
