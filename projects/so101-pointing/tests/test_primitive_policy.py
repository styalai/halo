from __future__ import annotations

import numpy as np

from tools.try_primitive_policy import make_lab


def test_simulator_calibration_opens_control_without_a_saved_camera():
    lab = make_lab(0, use_saved=False)
    assert lab.mode == "control"
    assert not lab.bare
    assert lab.projection is not None
    assert lab.held_error < 1.0
    assert all(np.isfinite(point).all() for point in lab.scene.state().cubes.values())
