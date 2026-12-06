"""The gallery takes the highest misses first, and a missing pixel outranks them all."""

from __future__ import annotations

from tools.make_error_gallery import summarise, worst


def item(distance):
    return {"distance": distance}


def test_worst_takes_the_highest_first():
    rows = [item(3.0), item(41.0), item(12.0), item(29.0)]
    assert [row["distance"] for row in worst(rows, 2)] == [41.0, 29.0]


def test_a_row_without_a_pixel_is_the_worst_there_is():
    rows = [item(41.0), item(None), item(12.0)]
    assert worst(rows, 1)[0]["distance"] is None


def test_summary_counts_the_rows_it_could_not_score():
    summary = summarise([item(2.0), item(4.0), item(None)])
    assert summary["n"] == 2
    assert summary["misses"] == 1
    assert summary["mean"] == 3.0
