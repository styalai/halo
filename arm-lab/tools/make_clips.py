"""Record one pick clip and one push clip from the model's own front camera.

No second view: every frame is `scene.render(camera="front")`, the image the model is given.
Real time: a frame every four 0.02 s steps, played at 1/(4*0.02) fps, and the controller at
the slower speeds the Colab notebook sets. The pick tries poses until one holds (the grasp is
a knife edge) and the clip kept is the successful episode, not a re-enactment.

The cubes differ from the ones in the combined clip (`make_post_clip.py`, red push then red
pick) so the page does not show the same take three times.

    ./.venv/bin/python tools/make_clips.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import tools.calib_lab as controller
from tools.calib_lab import Lab
from tools.make_post_clip import write_video
from vla import calib

SIZE = 640
EVERY = 4                      # one frame per 0.08 s of simulation
FPS = 1.0 / (EVERY * 0.02)     # 12.5, real time

PICK_CUBES = ("green_cube", "yellow_cube", "red_cube")   # first one that holds
PUSH_CUBE = "blue_cube"

controller.JOINT_SPEED = 1.7
controller.APPROACH_SPEED = 0.7
controller.GRIP_SPEED = 1.4


def frame_of(lab: Lab) -> np.ndarray:
    return np.asarray(lab.scene.render(camera="front", size=SIZE, axes=True)).copy()


def true_projection(lab: Lab) -> np.ndarray:
    """The camera that actually made the frame."""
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
    for _ in range(12):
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

    pick = None
    for name in PICK_CUBES:
        point = pixel(lab, cubes[name])
        tries = [("calibrated", calibrated, point),
                 ("exact", exact, point),
                 ("exact +2", exact, point + np.array([2.0, -2.0])),
                 ("calibrated +2", calibrated, point + np.array([2.0, -2.0]))]
        for label, projection, aim in tries:
            lab.projection = projection
            lab.reset_scene()
            frames = [frame_of(lab)]
            lab.command("pick", float(aim[0]), float(aim[1]))
            drive(lab, frames)
            rise = lab.pick_rise_mm()
            print("pick", name, label, np.round(aim, 1), "->", rise, "mm |", lab.message,
                  flush=True)
            if rise is not None and rise >= 40:
                pick = (name, label, frames, rise)
                break
        if pick is not None:
            break
    if pick is None:
        raise SystemExit("no pick held on any try")

    write_video(pick[2], Path("space/assets/pick.mp4"), fps=FPS)
    print(f"pick clip {pick[0]} ({pick[1]}) {pick[3]:.1f} mm | {len(pick[2])} frames",
          flush=True)

    lab.projection = calibrated
    lab.reset_scene()
    cube = cubes[PUSH_CUBE]
    goal = cube + np.array([0.045, 0.0, 0.0])
    u, v = pixel(lab, cube)
    gu, gv = pixel(lab, goal)
    frames = [frame_of(lab)]
    lab.command("push", float(u), float(v), toward=(float(gu), float(gv)))
    drive(lab, frames)
    write_video(frames, Path("space/assets/push.mp4"), fps=FPS)
    print(f"push clip {PUSH_CUBE} {lab.push_moved:.1f} mm | {lab.message} | "
          f"{len(frames)} frames", flush=True)


if __name__ == "__main__":
    main()
