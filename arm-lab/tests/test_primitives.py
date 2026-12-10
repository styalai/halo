from __future__ import annotations

import json

import numpy as np

from vla.primitives import ACTIONS, THINK, Primitive, messages, parse_primitive


def test_each_supported_action_is_read_from_an_object():
    for action in ACTIONS:
        data = {"action": action}
        if action == "jaw":
            data.update(closed=True, rotation=0)
        elif action != "done":
            data["object"] = [320, 280]
        if action == "push":
            data["toward"] = [430, 370]
        answer = parse_primitive("The red cube is near the centre.\n" + json.dumps(data))
        assert answer.usable
        assert answer.primitive.action == action
        if action not in ("jaw", "done"):
            assert answer.primitive.object == (320.0, 280.0)
        assert answer.thought.startswith("The red cube")


def test_a_push_needs_a_destination_pixel():
    answer = parse_primitive('{"action": "push", "object": [320, 280]}')
    assert not answer.usable
    assert answer.error and "toward" in answer.error


def test_an_unknown_action_names_the_supported_ones():
    answer = parse_primitive('{"action": "fly", "object": [320, 280]}')
    assert not answer.usable
    assert answer.error and "pick" in answer.error and "push" in answer.error


def test_a_pixel_outside_the_picture_is_refused_not_clamped():
    answer = parse_primitive('{"action": "touch", "object": [640, 280]}')
    assert not answer.usable
    assert answer.error and "outside" in answer.error


def test_prose_without_a_primitive_is_refused():
    answer = parse_primitive("I would pick up the red cube.")
    assert not answer.usable
    assert answer.error and "JSON object" in answer.error


def test_the_round_trip_keeps_the_contract_names():
    primitive = Primitive.from_object(
        {"action": "push", "object": [320, 280], "toward": [430, 370]})
    assert primitive.as_object() == {
        "action": "push", "object": [320, 280], "toward": [430, 370]}


def test_done_round_trips_without_a_pixel():
    answer = parse_primitive('{"action":"done"}')
    assert answer.usable
    assert answer.primitive.as_object() == {"action": "done"}


def test_the_prompt_carries_the_actions_pixels_and_state():
    joints = np.array([0.0, -0.56, 0.57, 1.56, -0.13])
    conversation = messages("push the red cube left", joints, 1.0, -0.13, "home")
    assert [message["role"] for message in conversation] == ["system", "user"]
    system = conversation[0]["content"][0]["text"]
    user = conversation[1]["content"][1]["text"]
    assert '"push"' in system and '"toward"' in system
    assert "controller moves that fixed" in system and "pixel you choose" in system
    assert "Output the exact pixel in the input image" in system
    assert "where you want the jaw tip to" in system
    assert "not a direction" in system and "not a label" in system
    assert "Never give a distance" in system and "centimetres" in system
    assert "18 cm" not in system
    assert "push the red cube left" in user
    assert "-0.560" in user and "Jaw closure: 100% closed" in user and "home" in user


def test_the_first_decision_can_ask_for_a_thinking_trace():
    joints = np.array([0.0, -0.56, 0.57, 1.56, -0.13])
    thinking = messages("touch green", joints, 0.0, 0.0, "home", think=True)
    fast = messages("touch green", joints, 0.0, 0.0, "home", think=False)
    assert THINK in thinking[0]["content"][0]["text"]
    assert THINK not in fast[0]["content"][0]["text"]


def test_the_prompt_explains_the_red_previous_point():
    joints = np.array([0.0, -0.56, 0.57, 1.56, -0.13])
    marked = messages("touch green", joints, 0.0, 0.0, "home", marked=True,
                      previous="Previous answer: touch at [100, 300].")
    user = marked[1]["content"][1]["text"]
    assert "red cross" in user and "previous turn" in user
    assert "Previous answer: touch at [100, 300]." in user


def test_the_last_executable_json_wins_after_a_thinking_trace():
    text = ('[THINK]The green cube is lower left. Try [1, 2] first.[/THINK]\n'
            '{"action": "touch", "object": [120, 320]}\n'
            'Correction: {"action": "touch", "object": [147, 420]}')
    answer = parse_primitive(text)
    assert answer.usable
    assert answer.primitive.object == (147.0, 420.0)
