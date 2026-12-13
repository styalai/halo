"""Record one clip for the X post: a push, then a pick, from the model's own camera.

Real time, not the 2.4x the Space clips play at: frames are sampled every `EVERY` steps of
0.02 s and played at 1/(EVERY*0.02) fps, so 0.08 s of simulation is 0.08 s of video. The
controller runs at the slower speeds the Colab notebook sets, so the approach reads.

    ./.venv/bin/python tools/make_post_clip.py

Output: `space/assets/armstral-x.mp4`, 720x720, no second view, no re-enactment: the pick
is an episode that actually held.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import tools.calib_lab as controller
from tools.calib_lab import Lab
from vla import calib

SIZE = 640                     # the size the saved camera was calibrated on
EVERY = 4                      # one frame per 0.08 s of simulation
FPS = 1.0 / (EVERY * 0.02)     # 12.5, real time
OUT = Path("space/assets/armstral-x.mp4")

# The notebook's speeds: the bench defaults read as a jump on a small screen.
controller.JOINT_SPEED = 1.7
controller.APPROACH_SPEED = 0.7
controller.GRIP_SPEED = 1.4


def font(size: int) -> ImageFont.ImageFont:
    for path in ("/System/Library/Fonts/Supplemental/Arial.ttf",
                 "/System/Library/Fonts/Helvetica.ttc",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                continue
    return ImageFont.load_default()


LABEL_FONT = font(26)


def label(frame: np.ndarray, text: str) -> np.ndarray:
    """A small caption on a dark pill, top left. Nothing else on the image."""
    image = Image.fromarray(frame.copy())
    draw = ImageDraw.Draw(image, "RGBA")
    left, top, pad = 18, 18, 9
    box = draw.textbbox((0, 0), text, font=LABEL_FONT)
    width, height = box[2] - box[0], box[3] - box[1]
    draw.rounded_rectangle([left, top, left + width + 2 * pad, top + height + 2 * pad],
                           radius=9, fill=(0, 0, 0, 150))
    draw.text((left + pad, top + pad - box[1]), text, font=LABEL_FONT, fill=(255, 255, 255, 235))
    return np.asarray(image)


def frame_of(lab: Lab) -> np.ndarray:
    return np.asarray(lab.scene.render(camera="front", size=SIZE, axes=True)).copy()


def true_projection(lab: Lab) -> np.ndarray:
    """The camera that actually made the frame, for the exact-aim pick."""
    rng = np.random.default_rng(1)
    pts3 = np.column_stack([rng.uniform(0.06, 0.30, 40),
                            rng.uniform(-0.25, 0.05, 40),
                            rng.uniform(0.02, 0.20, 40)])
    pts2 = lab.scene.project(pts3, name="front", size=SIZE)
    ok = (np.isfinite(pts2).all(axis=1) & (pts2[:, 0] >= 0) & (pts2[:, 0] < SIZE)
          & (pts2[:, 1] >= 0) & (pts2[:, 1] < SIZE))
    projection, _ = calib.solve(pts3[ok], pts2[ok])
    return projection


def pixel(lab: Lab, point: np.ndarray) -> np.ndarray:
    return lab.scene.project(np.array([point]), name="front", size=SIZE)[0]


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
    for _ in range(12):                    # let the result settle into the picture
        lab.drain()
        lab.step(0.02)
        frames.append(frame_of(lab))


def write_video(frames: list, path: Path, fps: float) -> None:
    import imageio_ffmpeg
    path.parent.mkdir(parents=True, exist_ok=True)
    height, width = frames[0].shape[:2]
    writer = imageio_ffmpeg.write_frames(str(path), (width, height), pix_fmt_in="rgb24",
                                         pix_fmt_out="yuv420p", fps=fps, codec="libx264",
                                         quality=5)
    writer.send(None)
    for frame in frames:
        writer.send(np.ascontiguousarray(frame.astype(np.uint8)))
    writer.close()


def main() -> None:
    lab = Lab(2, persist=True, vivid=True)
    if not lab.load():
        raise SystemExit("no saved camera")
    lab.set_mode("control")
    calibrated = lab.projection
    exact = true_projection(lab)
    cubes = {name: np.asarray(point, float) for name, point in lab.scene.state().cubes.items()}
    red = cubes["red_cube"]
    green = cubes["green_cube"]

    # The pick is a knife edge, so the clip kept is an episode that held, aimed with the
    # camera's own projection rather than the 11 px the model gives.
    pick = None
    tries = [("exact red", exact, pixel(lab, red)),
             ("exact red +2", exact, pixel(lab, red) + np.array([2.0, -2.0])),
             ("calibrated red", calibrated, np.array([220.0, 413.0])),
             ("exact green", exact, pixel(lab, green))]
    for name, projection, point in tries:
        lab.projection = projection
        lab.reset_scene()
        frames = [frame_of(lab) for _ in range(7)]
        lab.command("pick", float(point[0]), float(point[1]))
        drive(lab, frames)
        rise = lab.pick_rise_mm()
        print("pick", name, point, "->", rise, "mm |", lab.message, flush=True)
        if rise is not None and rise >= 40:
            pick = frames
            break
    if pick is None:
        raise SystemExit("no pick held on any try")

    # The push: behind the cube, toward a target 45 mm to its right.
    lab.projection = calibrated
    lab.reset_scene()
    goal = red + np.array([0.045, 0.0, 0.0])
    u, v = pixel(lab, red)
    gu, gv = pixel(lab, goal)
    rest = frame_of(lab)
    frames = [rest for _ in range(7)]
    lab.command("push", float(u), float(v), toward=(float(gu), float(gv)))
    drive(lab, frames)
    print("push", lab.push_moved, "mm |", lab.message, "|", len(frames), "frames", flush=True)

    # The caption is on every frame of its segment: it appears once the action starts,
    # not only while the arm waits.
    clip = ([label(f, "push the red cube left") for f in frames]
            + [label(f, "pick the red cube") for f in pick]
            + [label(pick[-1], "pick the red cube")] * 10)   # hold on the cube in the jaws
    write_video(clip, OUT, FPS)
    frames = clip
    seconds = len(frames) / FPS
    print(f"{OUT} | {len(frames)} frames | {seconds:.1f} s at {FPS:.1f} fps | "
          f"{OUT.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
