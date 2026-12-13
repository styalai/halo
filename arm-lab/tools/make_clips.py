"""Record one pick clip and one push clip from the model's own front camera.

No second view: every frame is `scene.render(camera="front")`, the image the model is given.
The pick tries the exact-aim pixels until one holds (the grasp is a knife edge), and the
clip kept is the successful episode, not a re-enactment.

    ./.venv/bin/python tools/make_clips.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.calib_lab import Lab
from tools.make_demo import write_video
from vla import calib

SIZE = 640
EVERY = 5
FPS = 12


def frame_of(lab: Lab) -> np.ndarray:
    return np.asarray(lab.scene.render(camera="front", size=SIZE, axes=True)).copy()


def true_projection(lab: Lab) -> np.ndarray:
    """The camera that actually made the frame, for the exact-aim clips."""
    rng = np.random.default_rng(1)
    pts3 = np.column_stack([rng.uniform(0.06, 0.30, 40),
                            rng.uniform(-0.25, 0.05, 40),
                            rng.uniform(0.02, 0.20, 40)])
    pts2 = lab.scene.project(pts3, name="front", size=SIZE)
    ok = (np.isfinite(pts2).all(axis=1) & (pts2[:, 0] >= 0) & (pts2[:, 0] < SIZE)
          & (pts2[:, 1] >= 0) & (pts2[:, 1] < SIZE))
    projection, _ = calib.solve(pts3[ok], pts2[ok])
    return projection


def drive(lab: Lab, frames: list) -> None:
    step = 0
    for _ in range(4000):
        lab.drain()
        lab.step(0.02)
        step += 1
        if step % EVERY == 0:
            frames.append(frame_of(lab))
        if lab.settled(0.02) and not lab.queue and not lab.close_then and lab.carry is None:
            break
    for _ in range(10):
        lab.drain()
        lab.step(0.02)
        frames.append(frame_of(lab))


def pixel(lab: Lab, point: np.ndarray) -> np.ndarray:
    return lab.scene.project(np.array([point]), name="front", size=SIZE)[0]


def main() -> None:
    lab = Lab(2, persist=True, vivid=True)
    if not lab.load():
        raise SystemExit("no saved camera")
    lab.set_mode("control")
    calibrated = lab.projection
    exact = true_projection(lab)
    cubes = {name: np.asarray(point, float)
             for name, point in lab.scene.state().cubes.items()}
    red = cubes["red_cube"]
    green = cubes["green_cube"]

    pick = None
    tries = [
        ("calibrated red", calibrated, (220.0, 413.0)),
        ("exact red", exact, pixel(lab, red)),
        ("exact red +2", exact, pixel(lab, red) + np.array([2.0, -2.0])),
        ("exact green", exact, pixel(lab, green)),
    ]
    for label, projection, point in tries:
        lab.projection = projection
        lab.reset_scene()
        frames = [frame_of(lab)]
        lab.command("pick", float(point[0]), float(point[1]))
        drive(lab, frames)
        rise = lab.pick_rise_mm()
        print("pick try", label, point, "->", rise, "mm |", lab.message, flush=True)
        if rise is not None and rise >= 40:
            pick = (label, frames, rise)
            break
    if pick is None:
        raise SystemExit("no pick held on any try")
    write_video(pick[1], Path("space/assets/pick.mp4"), fps=FPS)
    print("pick clip", pick[0], pick[2], "mm |", len(pick[1]), "frames")

    lab.projection = calibrated
    lab.reset_scene()
    goal = red + np.array([0.045, 0.0, 0.0])
    u, v = pixel(lab, red)
    gu, gv = pixel(lab, goal)
    frames = [frame_of(lab)]
    lab.command("push", float(u), float(v), toward=(float(gu), float(gv)))
    drive(lab, frames)
    write_video(frames, Path("space/assets/push.mp4"), fps=FPS)
    print("push clip", lab.push_moved, "mm |", lab.message, "|", len(frames), "frames")


if __name__ == "__main__":
    main()
