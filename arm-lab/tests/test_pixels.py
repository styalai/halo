"""The two measurements that let a command mean something without a metre."""

from __future__ import annotations

import numpy as np

from robot import pixels


def _texture(size: int = 160, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (rng.random((size, size)) * 255).astype(np.uint8)


def test_shift_reports_where_the_content_went():
    image = _texture()
    moved = np.roll(moved_image := np.roll(image, 3, axis=1), -5, axis=0)
    du, dv = pixels.shift(image, moved)
    assert round(du) == 3
    assert round(dv) == -5
    assert moved_image.shape == image.shape


def test_shift_is_zero_when_nothing_moves():
    image = _texture()
    du, dv = pixels.shift(image, image.copy())
    assert abs(du) < 0.2 and abs(dv) < 0.2


def test_translate_finds_the_same_answer_through_a_mask():
    image = _texture()
    moved = np.roll(image, (4, -6), axis=(0, 1))
    mask = np.zeros(image.shape, dtype=bool)
    mask[40:120, 40:120] = True
    assert np.allclose(pixels.translate(image, moved, mask=mask, reach=16), (-6.0, 4.0))


def test_translate_can_ignore_a_static_foreground():
    """A wrist camera's own hand fills most of the frame and never moves."""
    image = _texture()
    scene = np.roll(image, (5, 5), axis=(0, 1))
    # the hand: the same opaque block in both frames, a third of the picture
    block = np.zeros(image.shape, dtype=bool)
    block[:, :60] = True
    before = np.where(block, 128, image)
    after = np.where(block, 128, scene)
    live = ~block
    du, dv = pixels.translate(before, after, mask=live, reach=16)
    assert (round(du), round(dv)) == (5, 5)


def test_scale_is_positive_when_the_picture_grows():
    image = _texture(120)
    small = image[30:90, 30:90][:, :]
    grown = np.kron(small, np.ones((2, 2), dtype=np.uint8))
    assert pixels.scale(small, grown) > 0.05
    assert pixels.scale(grown, small) < -0.05


def test_stage_marks_only_what_changed():
    image = _texture(80)
    moved = np.roll(image, 6, axis=1)
    marked = pixels.stage(image, moved)
    assert marked.any()
    assert marked.mean() > 0.3
    assert not pixels.stage(image, image.copy()).any()
