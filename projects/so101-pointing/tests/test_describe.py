"""The description corpus is arithmetic in words, so it can be checked without a camera.

Every property here is one a person would notice reading the page: no digit anywhere, a
reference named in every depth statement, a side that matches the geometry, and a
single-turn question that stands on its own. They are cheap because `vla/describe.py`
takes positions and returns strings — no simulator, no model.
"""

from __future__ import annotations

import re

import numpy as np

from vla import describe

PROPS = [
    {"shape": "cube", "colour": "red", "size": "small", "x": -0.18, "y": 0.13},
    {"shape": "slab", "colour": "blue", "size": "large", "x": 0.16, "y": 0.26},
    {"shape": "prism", "colour": "green", "size": "medium", "x": 0.02, "y": 0.20},
    {"shape": "cylinder", "colour": "yellow", "size": "small", "x": -0.10, "y": 0.24},
]
BOX = {"colour": "purple", "x": 0.05, "y": 0.25}
JAWS = (0.008, 0.211, 0.095)
REFERENCES = ("gripper", "base", "foot", "box", "table")


def conversations(count: int = 200) -> list[list[tuple[str, str]]]:
    return [describe.conversation(PROPS, BOX, JAWS, np.random.default_rng(seed))
            for seed in range(count)]


def test_no_answer_contains_a_digit():
    for turns in conversations():
        for question, answer in turns:
            assert not re.search(r"\d", question + answer), (question, answer)


def test_every_band_names_what_it_is_measured_against():
    """A band without a reference is the bug this corpus exists to avoid.

    Checked on the answer rather than the question, because the jaw turns answer "where
    are they" against an object ("right of it") while the band turns answer against the
    gripper or the base — both name something, and neither may say "far" alone.
    """
    for turns in conversations():
        for question, answer in turns:
            low = answer.lower()
            if re.search(r"\b(far|close|middle|halfway)\b", low):
                assert any(ref in low for ref in REFERENCES + ("it",)), (question, answer)


def test_side_matches_the_geometry():
    left = PROPS[0]
    assert "left" in describe.position_answer(left, JAWS, np.random.default_rng(0)).lower()
    right = PROPS[1]
    assert "right" in describe.position_answer(right, JAWS, np.random.default_rng(0)).lower()


def test_depth_bands_follow_distance():
    close = {"shape": "cube", "colour": "red", "size": "small", "x": 0.02, "y": 0.18}
    far = {"shape": "cube", "colour": "red", "size": "small", "x": 0.19, "y": 0.26}
    assert describe.band(describe.from_base(close), describe.BASE_CLOSE,
                         describe.BASE_MIDDLE) == "close"
    assert describe.band(describe.from_base(far), describe.BASE_CLOSE,
                         describe.BASE_MIDDLE) == "far"


def test_all_three_names_for_the_base_are_used():
    seen = set()
    for turns in conversations():
        for _, answer in turns:
            for phrase in ("arm's base", "base of the arm", "arm's foot"):
                if phrase in answer:
                    seen.add(phrase)
    assert seen == {"arm's base", "base of the arm", "arm's foot"}, seen


def test_a_conversation_is_several_turns_and_every_question_is_a_question():
    for turns in conversations(50):
        assert 4 <= len(turns) <= 6
        for question, answer in turns:
            # questions ask, and a few instructions tell ("Name what is on the table.")
            assert question.strip().endswith(("?", ".")), question
            assert answer[:1].isupper(), answer


def test_a_single_turn_never_refers_to_an_earlier_turn():
    for seed in range(300):
        question, _ = describe.single_turn(PROPS, BOX, JAWS, np.random.default_rng(seed))
        assert not question.startswith(("And ", "What about")), question


def test_counts_are_words_with_a_full_stop():
    assert describe.count_answer(PROPS, "cube") == "One."
    assert describe.count_answer(PROPS, "slab") == "One."
    assert describe.count_answer(PROPS, "cylinder") == "One."
