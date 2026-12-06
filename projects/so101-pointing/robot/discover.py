"""An arm measures its own camera mount instead of being told it.

Every hand-eye calibration is the same question: which way does the picture move when the
hand moves? A person answers it by moving a hand; this asks the arm the same question,
six times, and reads the answer out of the frames:

    nudge the tool +x, -x, +y, -y, +z, -z by a millimetre or two
    measure how far the picture slid each time (robot.pixels.shift)
    fit the 3x2 matrix that maps a tool offset to a pixel offset

That fit *is* the mount. Its columns say which tool direction moves the picture right and
which moves it down, and its magnitude says how many pixels a metre is worth — so a step
can be sized in the picture, no lens, no intrinsics, no table height, no camera pose
typed into a file.

Nothing here is specific to this arm: `move` and `frame` are the only things it needs, and
both are what any arm with a camera already offers.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from robot import pixels

PROBE = 0.006          # metres per nudge: big enough to see, small enough not to bump
MIN_LIVE = 0.02        # the fraction of the frame that must respond to a probe
ZOOM_EVIDENCE = 0.01   # |log frequency ratio| needed before claiming which way is forward


@dataclass
class Mount:
    """The measured relation between the tool and the picture."""

    right: np.ndarray          # tool-frame direction that moves the picture right (+u)
    up: np.ndarray             # ... up (-v)
    forward: np.ndarray        # ... toward what the camera looks at
    px_per_metre: float
    residual: float            # pixels of unexplained motion per probe, the fit's honesty
    note: str = ""
    gain: float = 1.0          # how wrong the first estimate turned out to be, learned live

    @property
    def camera(self) -> np.ndarray:
        """Columns right, up, back — the matrix `EgoArm` expects."""
        return np.column_stack([self.right, self.up, -self.forward])

    def metres(self, pixels_moved: float) -> float:
        """How far to move for the picture to slide this many pixels."""
        scale = self.px_per_metre * self.gain
        if scale <= 1e-6:
            return 0.0
        return float(pixels_moved) / scale

    def step(self, fraction: float, frame: int) -> float:
        """One command's motion, as a fraction of the frame rather than of a metre."""
        return self.metres(fraction * frame)

    def observe(self, commanded: float, observed: float) -> float:
        """Correct the estimate from what actually happened.

        The first estimate is biased — a wide depth range under a tilted lens means no
        single translation explains the whole frame — but the bias is a *scale*, and a
        scale is measurable: command a step, see how far the picture went, divide. Half
        the correction per step, so one bad frame cannot throw the gain away. This is the
        part that makes the interface calibration-free rather than calibration-once.
        """
        if commanded <= 1e-6 or observed <= 0.5:
            return self.gain
        measured = observed / commanded                      # px per metre, this step
        wanted = float(np.clip(measured / self.px_per_metre, 0.05, 20.0))
        self.gain = float(np.clip(0.6 * self.gain + 0.4 * wanted, 0.05, 20.0))
        return self.gain

    def report(self) -> str:
        return (f"mount: {self.px_per_metre * self.gain:.0f} px/m, "
                f"residual {self.residual:.2f} px"
                + (f", {self.note}" if self.note else ""))


def discover(move, frame, probe: float = PROBE, reach_px: int = 48) -> Mount | None:
    """Measure the mount. `move(delta)` is a tool-frame offset from the starting pose.

    Returns None when the probes saw nothing — a camera that is off, covered, or looking at
    a blank wall has no mount to report, and a guard that guesses is worse than a guard
    that says it cannot.
    """
    base = np.asarray(frame())
    seen_images: list[np.ndarray] = []
    moves: list[np.ndarray] = []
    for axis in range(3):
        for sign in (1.0, -1.0):
            delta = np.zeros(3)
            delta[axis] = sign * probe
            move(delta)
            seen_images.append(np.asarray(frame()))
            move(np.zeros(3))
            moves.append(delta)

    # Only the part of the picture that responded to a probe can measure anything: on a
    # wrist camera the hand's own body fills most of the frame and never moves, so
    # matching it would report "nothing happened" for every nudge.
    live = np.zeros(base.shape[:2], dtype=bool)
    for image in seen_images:
        live |= pixels.stage(base, image)
    if live.mean() < MIN_LIVE:
        return None

    seen = np.array([pixels.translate(base, image, mask=live, reach=reach_px)
                     for image in seen_images], dtype=float)
    moves = np.array(moves, dtype=float)
    if np.all(np.linalg.norm(seen, axis=1) < 0.5):
        return None

    # moves @ B = seen: B's first column is the tool direction that moves the picture
    # right, its second the one that moves it down.
    fit, *_ = np.linalg.lstsq(moves, seen, rcond=None)
    predicted = moves @ fit
    residual = float(np.mean(np.linalg.norm(predicted - seen, axis=1)))
    right_scale = float(np.linalg.norm(fit[:, 0]))
    down_scale = float(np.linalg.norm(fit[:, 1]))
    if right_scale < 1e-6 or down_scale < 1e-6:
        return None
    # The fit's columns are the tool directions that push the *picture* right and down.
    # The hand that carries the camera moves the other way — move your head right and the
    # room slides left — and it is the hand that a command asks for, so both are negated.
    right = -fit[:, 0] / right_scale
    up = fit[:, 1] / down_scale
    px_per_metre = 0.5 * (right_scale + down_scale)

    # The third axis is not a translation in the picture — approaching magnifies it — so
    # take it from the two measured axes and settle its sign by whether the detail grew.
    forward = -np.cross(right, up)
    forward /= np.linalg.norm(forward)
    note = ""
    move(forward * probe)
    grew = pixels.scale(base, frame(), mask=live)
    move(np.zeros(3))
    if abs(grew) < ZOOM_EVIDENCE:
        note = "forward sign not measurable; using the right-handed axis"
    elif grew < 0:
        forward = -forward

    dead = 1.0 - float(live.mean())
    if dead > 0.5:
        note = (note + "; " if note else "") + f"{dead:.0%} of the frame never moves"
    return Mount(right=right, up=up, forward=forward, px_per_metre=px_per_metre,
                 residual=residual, note=note)


def compare(mount: Mount, camera: np.ndarray) -> tuple[float, float, float]:
    """Angles in degrees between a measured mount and a declared one (right, up, forward).

    The declared matrix is the old hand-measured calibration; the point of the report is
    that discovery arrives at the same answer without being told it.
    """
    def angle(a, b):
        a = np.asarray(a, dtype=float) / np.linalg.norm(a)
        b = np.asarray(b, dtype=float) / np.linalg.norm(b)
        return float(np.degrees(np.arccos(np.clip(a @ b, -1.0, 1.0))))

    declared = np.asarray(camera, dtype=float)
    return (angle(mount.right, declared[:, 0]),
            angle(mount.up, declared[:, 1]),
            angle(mount.forward, -declared[:, 2]))
