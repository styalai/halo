"""The contract test counts what parsed and what passed, and asks every action once."""

from __future__ import annotations

from tools.test_contract import batch, side_of, summarise


def test_the_batch_covers_every_action_and_colour():
    tasks = batch()
    assert {item["action"] for item in tasks} == {"touch", "pick", "go", "push"}
    assert {item["colour"] for item in tasks} >= {"red", "green", "blue", "yellow"}
    push = [item for item in tasks if item["action"] == "push"]
    assert len(push) == 12
    assert {item["direction"] for item in push} == {"left", "right", "near", "far"}


def test_the_side_of_a_destination_is_read_in_picture_terms():
    assert side_of([300, 300], [360, 300]) == "right"
    assert side_of([300, 300], [240, 300]) == "left"
    assert side_of([300, 300], [300, 360]) == "near"
    assert side_of([300, 300], [300, 240]) == "far"
    assert side_of([300, 300], [310, 300]) is None
    assert side_of([300, 300], None) is None


def test_the_summary_counts_usable_and_passed_rows():
    rows = [{"usable": True, "success": True},
            {"usable": True, "success": False},
            {"usable": False, "success": False},
            {"usable": True, "success": False}]
    summary = summarise(rows)
    assert summary["trials"] == 4
    assert summary["usable"] == 3
    assert summary["success"] == 1
    assert summary["usable_pct"] == 75.0
    assert summary["success_pct"] == 25.0
