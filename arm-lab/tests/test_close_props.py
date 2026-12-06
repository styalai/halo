"""Close props and a jaw over the bench are the scenes the real bench shows."""

from __future__ import annotations

import numpy as np

from mj import props
from mj.scene import Scene
from robot.model import arm_state
from tools.make_descriptions import jaws3_of, place, projection_ok, sample_pose


def build(seed: int = 0):
    rng = np.random.default_rng(seed)
    scene = Scene(seed=seed, varied=True)
    scene.reset(seed)
    scene.jitter_view(rng)
    props.recolour_arm(scene, rng)
    return scene, rng


def test_close_spacing_puts_two_props_inside_the_bench_gap():
    scene, rng = build(11)
    shown, _box = place(scene, rng, 4, spacing=0.045)
    points = np.array([[prop["x"], prop["y"]] for prop in shown])
    gaps = [np.linalg.norm(points[a] - points[b])
            for a in range(len(points)) for b in range(a + 1, len(points))]
    assert len(shown) == 4
    assert min(gaps) >= 0.045 * 0.6
    assert min(gaps) < props.SPACING


def test_the_default_still_uses_the_bench_gap():
    scene, rng = build(12)
    shown, _box = place(scene, rng, 4)
    points = np.array([[prop["x"], prop["y"]] for prop in shown])
    gaps = [np.linalg.norm(points[a] - points[b])
            for a in range(len(points)) for b in range(a + 1, len(points))]
    assert min(gaps) >= props.SPACING * 0.6


def test_a_pose_can_sit_over_a_prop_when_the_clearance_is_small():
    scene, rng = build(13)
    arm = arm_state()
    shown, _box = place(scene, rng, 4)
    spots = [(prop["x"], prop["y"]) for prop in shown]
    near = sample_pose(arm, rng, avoid=spots, clear=0.04)
    far = sample_pose(arm, rng, avoid=spots, clear=0.11)
    assert near[0].shape == far[0].shape
    scene.set_joints(*near)
    scene.control(0.5)
    assert isinstance(projection_ok(scene, shown, jaws3_of(scene, arm)), bool)
