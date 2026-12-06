from __future__ import annotations

from tools.pointing_web import PAGE


def test_the_page_can_use_the_arm_camera():
    assert 'id="armframe"' in PAGE
    assert "/frame" in PAGE
    assert "use current arm camera" in PAGE
    assert "point to the red cube" in PAGE
    assert "crop" not in PAGE
