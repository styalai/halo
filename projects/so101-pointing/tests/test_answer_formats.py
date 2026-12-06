"""Every answer shape round-trips, and the parser accepts a shape it did not ask for."""

from __future__ import annotations

from tools.answer_formats import (
    FORMATS, LIST_KEYS, answer, format_for, format_of, parse, system_prompt,
    variant_for,
)

POINT = [431, 319]


def test_every_format_round_trips():
    for index in range(len(FORMATS)):
        fmt = format_for(index)
        text = answer(fmt, POINT)
        assert parse(text, fmt["answer_key"]) == [431.0, 319.0]


def test_formats_are_distinct():
    shapes = {answer(fmt, POINT) for fmt in FORMATS}
    assert len(shapes) == len(FORMATS)
    assert {"point", "pixel", "target", "object", "uv", "col"} <= set(LIST_KEYS) | {
        item["answer_key"] for item in FORMATS}


def test_parser_falls_back_to_the_shape_it_got():
    assert parse('{"u": 10, "v": 20}', "point") == [10.0, 20.0]
    assert parse('{"pixel": [1, 2]}', "object") == [1.0, 2.0]


def test_parser_ignores_text_without_a_point():
    assert parse("I cannot see the object.") is None
    assert parse('{"note": "no point here"}') is None


def test_parser_prefers_the_requested_key():
    text = '{"pixel": [1, 2]} then {"point": [7, 8]}'
    assert parse(text, "point") == [7.0, 8.0]


def test_system_prompt_states_its_own_shape():
    for index in range(len(FORMATS)):
        fmt = format_for(index)
        for variant in range(3):
            text = system_prompt(fmt, variant)
            assert answer(fmt, POINT) in text
        assert system_prompt(fmt, 0, crop=320).count("crop") >= 1


def test_variants_cycle_with_the_formats():
    assert variant_for(0) == 0
    assert variant_for(len(FORMATS)) == 1
    assert variant_for(len(FORMATS) * 2) == 2


def test_format_of_defaults_to_a_flat_point():
    assert format_of({}) == {"answer_key": "point", "answer_style": "list"}
    assert format_of({"answer_key": "col", "answer_style": "pair"}) == {
        "answer_key": "col", "answer_style": "pair"}
