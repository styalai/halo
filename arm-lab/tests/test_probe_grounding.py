from __future__ import annotations

from PIL import Image

from tools.probe_grounding import cell_name, draw_cross


def test_cell_name_maps_the_green_cube():
    assert cell_name((146.6, 420.3)) == "B6"
    assert cell_name((553.5, 372.3)) == "G5"


def test_cross_is_drawn_in_the_model_image():
    image = Image.new("RGB", (200, 200), "white")
    marked = draw_cross(image, (100, 100))
    assert marked.getpixel((100, 100)) == (255, 45, 85)
    assert image.getpixel((100, 100)) == (255, 255, 255)
