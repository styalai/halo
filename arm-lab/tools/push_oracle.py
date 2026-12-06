"""Push with the true pixels, to measure the arm solver alone.

Every pixel here comes from the simulator, not from the model: the cube's own projection
and a destination six centimetres along a camera direction. Whatever fails here is the
planner, the IK or the motion, and no amount of pointing data can fix it.

    ./.venv/bin/python tools/push_oracle.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from tools import calib_lab

SIZE = 640
DIRECTIONS = ("left", "right", "near", "far")


def settle(lab, limit: int = 3000) -> None:
    for _ in range(limit):
        lab.step(1.0 / 240.0)
        if lab.settled(0.02) and not lab.queue and not lab.close_then:
            return


def toward_pixel(lab, centre, direction: str) -> list[int] | None:
    eye, rotation, _ = lab.scene.camera_frame("front")
    right = rotation[:, 0].copy()
    right[2] = 0.0
    right /= np.linalg.norm(right)
    to_eye = eye - np.asarray(centre, dtype=float)
    to_eye[2] = 0.0
    to_eye /= np.linalg.norm(to_eye)
    vector = {"right": right, "left": -right, "near": to_eye, "far": -to_eye}[direction]
    point = np.asarray(centre, dtype=float) + vector * 0.06
    pixel = lab.scene.project(np.array([point]), name="front", size=SIZE)[0]
    if not np.isfinite(pixel).all() or not (0 <= pixel[0] < SIZE and 0 <= pixel[1] < SIZE):
        return None
    return [int(round(pixel[0])), int(round(pixel[1]))]


def main() -> None:
    lab = calib_lab.Lab(0, persist=True)
    if not lab.load():
        raise SystemExit("no saved camera")
    lab.show_props()
    lab.settle()
    lab.render()
    rows = []
    for colour in ("red", "green", "blue", "yellow"):
        for direction in DIRECTIONS:
            lab.home()
            settle(lab)
            lab.render()
            cubes = lab.cube_pixels()
            if colour not in cubes:
                continue
            body = lab.scene._body(f"{colour}_cube")
            centre = lab.scene.data.xpos[body].copy()
            toward = toward_pixel(lab, centre, direction)
            if toward is None:
                rows.append((colour, direction, None, "destination off screen"))
                continue
            object_pixel = cubes[colour]
            lab.request({"primitive": {"action": "push", "object": object_pixel,
                                       "toward": toward}})
            lab.drain()
            settle(lab)
            lab.settle()
            lab.render()
            moved = lab.push_moved
            off = lab.push_off
            row = {
                "colour": colour, "direction": direction,
                "object": object_pixel, "toward": toward,
                "moved_mm": None if moved is None else round(moved, 1),
                "off_mm": None if off is None else round(off, 1),
                "message": lab.message,
            }
            rows.append(row)
            print(f"{colour:7} {direction:6} {object_pixel} -> {toward}  "
                  f"moved {row['moved_mm']}  off {row['off_mm']}  | {lab.message[:60]}",
                  flush=True)

    scored = [row for row in rows if isinstance(row, dict) and row["moved_mm"] is not None]
    passed = [row for row in scored if row["moved_mm"] >= 10.0 and row["off_mm"] <= 10.0]
    print(f"\n{len(passed)} of {len(rows)} pushes passed the move-and-line test")
    if scored:
        moved = [row["moved_mm"] for row in scored]
        off = [row["off_mm"] for row in scored]
        print(f"moved mm: median {np.median(moved):.0f} max {max(moved):.0f}")
        print(f"off line mm: median {np.median(off):.0f} max {max(off):.0f}")


if __name__ == "__main__":
    main()
