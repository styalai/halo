"""A camera matrix from 3D points and their pixels, and the ray behind a pixel."""

from __future__ import annotations

import numpy as np
import pytest

from vla import calib


def synthetic(focus: float = 500.0, centre=(320.0, 320.0), seed: int = 0):
    """A camera looking at the bench from the front, and points spread around it."""
    rng = np.random.default_rng(seed)
    eye = np.array([0.6, -0.3, 0.35])
    look = np.array([0.15, 0.0, 0.0]) - eye
    look /= np.linalg.norm(look)
    right = np.cross(look, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, look)
    rotation = np.column_stack([right, up, look])
    intrinsic = np.array([[focus, 0, centre[0]], [0, focus, centre[1]], [0, 0, 1.0]])
    projection = intrinsic @ rotation.T @ np.column_stack(
        [np.eye(3), -eye])
    points = np.column_stack([
        rng.uniform(0.05, 0.30, 40),
        rng.uniform(-0.20, 0.20, 40),
        rng.uniform(0.03, 0.25, 40),
    ])
    return projection, points, eye


def test_six_points_recover_the_camera():
    truth, points, eye = synthetic()
    seen = calib.project(truth, points)
    learned = calib.dlt(points[:8], seen[:8])
    fresh = points[8:]
    assert np.allclose(calib.project(learned, fresh), calib.project(truth, fresh), atol=0.5)
    assert np.allclose(calib.centre(learned), eye, atol=0.005)


def test_the_ray_through_a_pixel_reaches_the_point_it_came_from():
    truth, points, _ = synthetic()
    seen = calib.project(truth, points)
    learned = calib.dlt(points, seen)
    origin, direction = calib.ray(learned, *seen[3])
    unit = (points[3] - origin) / np.linalg.norm(points[3] - origin)
    assert float(direction @ unit) > 0.999


def test_a_click_far_from_the_others_is_ignored():
    truth, points, _ = synthetic()
    seen = calib.project(truth, points)
    seen = seen.copy()
    seen[5] += np.array([45.0, -30.0])          # one mis-clicked fingertip
    learned, inliers = calib.solve(points, seen, threshold=4.0)
    assert not inliers[5]
    assert inliers.sum() >= len(points) - 1
    assert np.allclose(calib.centre(learned), calib.centre(truth), atol=0.01)


def test_six_points_is_the_floor():
    truth, points, _ = synthetic()
    seen = calib.project(truth, points)
    with pytest.raises(ValueError):
        calib.dlt(points[:5], seen[:5])


def test_noise_in_the_clicks_costs_little():
    truth, points, _ = synthetic()
    rng = np.random.default_rng(7)
    seen = calib.project(truth, points) + rng.normal(scale=1.0, size=(len(points), 2))
    learned = calib.dlt(points, seen)
    fresh = points[:30]
    assert np.allclose(calib.project(learned, fresh), calib.project(truth, fresh), atol=2.0)
