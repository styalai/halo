"""An arm that can measure its own mount, against a camera whose answer is known."""

from __future__ import annotations

import numpy as np

from robot import pixels
from robot.discover import Mount, compare, discover

SCALE = 2000.0          # pixels per metre, the "true" lens in this test


class FakeArm:
    """A camera on a gantry: the picture slides by exactly SCALE * tool offset."""

    def __init__(self, right=(1.0, 0.0, 0.0), up=(0.0, 0.0, 1.0), scale: float = SCALE):
        self.tool = np.zeros(3)
        self.right = np.asarray(right, dtype=float)
        self.up = np.asarray(up, dtype=float)
        self.scale = float(scale)
        rng = np.random.default_rng(4)
        self.base = (rng.random((160, 160)) * 255).astype(np.uint8)

    def move(self, delta) -> None:
        self.tool = np.asarray(delta, dtype=float)

    def frame(self) -> np.ndarray:
        # a real camera slides its picture opposite to the hand: move the hand right and
        # the scene moves left, move it up and the scene moves down
        du = int(round(-self.scale * float(self.tool @ self.right)))
        dv = int(round(self.scale * float(self.tool @ self.up)))
        return np.roll(self.base, (dv, du), axis=(0, 1))


def test_discovery_recovers_an_axis_it_was_never_told():
    arm = FakeArm()
    mount = discover(arm.move, arm.frame, probe=0.004)
    assert mount is not None
    assert mount.right @ arm.right > 0.99
    assert mount.up @ arm.up > 0.99
    assert abs(mount.px_per_metre - SCALE) / SCALE < 0.08


def test_discovery_follows_a_camera_that_is_rolled_a_quarter_turn():
    arm = FakeArm(right=(0.0, 1.0, 0.0), up=(1.0, 0.0, 0.0))
    mount = discover(arm.move, arm.frame, probe=0.004)
    assert mount is not None
    assert mount.right @ arm.right > 0.99
    assert mount.up @ arm.up > 0.99
    assert compare(mount, mount.camera)[0] < 1.0


class ZoomArm(FakeArm):
    """A camera that magnifies what it sees when the tool moves along the view."""

    def __init__(self) -> None:
        super().__init__()
        forward = -np.cross(self.right, self.up)
        self.forward = forward / np.linalg.norm(forward)

    def frame(self) -> np.ndarray:
        along = float(self.tool @ self.forward)
        if abs(along) < 1e-9:
            return super().frame()
        import PIL.Image as Image

        zoom = 1.0 + 20.0 * along
        side = int(round(self.base.shape[0] / zoom))
        corner = (self.base.shape[0] - side) // 2
        crop = self.base[corner:corner + side, corner:corner + side]
        return np.array(Image.fromarray(crop).resize(self.base.shape[::-1], Image.BILINEAR))


def test_discovery_finds_the_sign_of_forward_from_the_magnification():
    """The third axis is not a translation: only the picture growing tells you which way."""
    arm = ZoomArm()
    mount = discover(arm.move, arm.frame, probe=0.004)
    assert mount is not None
    # only the sign comes from the magnification: the direction is the right/up cross
    # product, and this fake lens also smears the lateral probes a little
    assert mount.forward @ arm.forward > 0.2


def test_a_blind_camera_reports_that_it_cannot_see():
    arm = FakeArm()

    def still():
        return arm.base

    assert discover(arm.move, still, probe=0.004) is None


def test_the_gain_learns_from_what_happened():
    mount = Mount(right=np.array([1.0, 0, 0]), up=np.array([0, 0, 1.0]),
                  forward=np.array([0, 0, 0.0]), px_per_metre=2000.0, residual=0.2)
    assert mount.metres(100.0) == 100.0 / 2000.0
    truth = 6000.0                                # three times the first estimate
    for _ in range(12):
        commanded = mount.metres(100.0)
        mount.observe(commanded, truth * commanded)
    assert abs(mount.px_per_metre * mount.gain - truth) / truth < 0.05
