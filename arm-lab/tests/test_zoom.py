from __future__ import annotations

from PIL import Image

from tools.eval_zoom import crop_box, from_crop, to_crop, zoomed


def test_the_crop_stays_inside_the_frame():
    assert crop_box((10, 10), 320) == (0, 0, 320)
    assert crop_box((630, 630), 320) == (320, 320, 320)
    assert crop_box((320, 240), 320) == (160, 80, 320)


def test_a_point_maps_to_the_crop_and_back():
    box = crop_box((400, 300), 320)
    pixel = (412.0, 288.0)
    there = to_crop(pixel, box)
    back = from_crop(there, box)
    assert abs(back[0] - pixel[0]) < 1e-6 and abs(back[1] - pixel[1]) < 1e-6


def test_the_crop_centre_is_the_middle_of_the_zoomed_image():
    box = crop_box((320, 320), 320)
    u, v = to_crop((320, 320), box)
    assert (u, v) == (320.0, 320.0)


def test_the_crop_is_enlarged_to_the_model_input_size():
    image = Image.new("RGB", (640, 640))
    out = zoomed(image, crop_box((320, 320), 320))
    assert out.size == (640, 640)


def test_zooming_halves_the_distance_between_two_nearby_points():
    box = crop_box((320, 320), 320)
    near = to_crop((330, 320), box)
    far = to_crop((340, 320), box)
    assert far[0] - near[0] == 20.0     # 10 px in the frame becomes 20 px in the crop
