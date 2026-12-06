from __future__ import annotations

from tools.probe_pointing import parse_point


def test_point_parser_takes_the_last_valid_point():
    text = '{"point": [100, 200]}\ncorrection\n{"point": [147, 420]}'
    assert list(parse_point(text)) == [147.0, 420.0]


def test_point_parser_rejects_prose_and_wrong_shapes():
    assert parse_point("The cube is on the left.") is None
    assert parse_point('{"point": [1, 2, 3]}') is None
