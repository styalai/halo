from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from tools.make_pointing_dataset import POINT_SYSTEM, instruction, prompt_for, visible


def test_visibility_checks_the_rendered_colour_at_the_point():
    image = Image.new("RGB", (100, 100), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((40, 40, 59, 59), fill=(204, 31, 31))
    assert visible(image, (50, 50), "red")
    assert not visible(image, (50, 50), "green")
    assert not visible(image, (2, 2), "red")


def test_instruction_names_the_shape_and_colour():
    text = instruction(np.random.default_rng(0), "cylinder", "blue", "large")
    assert "cylinder" in text and "blue" in text


def test_the_prompt_is_exact_and_asks_for_an_integer_point():
    prompt = prompt_for("point to the large red cylinder")
    assert POINT_SYSTEM in prompt
    assert "Task: point to the large red cylinder" in prompt
    assert '{"point": [u, v]}' in prompt
    assert "exact integer pixel" in prompt
    assert "[image 640x640]" in prompt
