"""Sweep the bench and check every point, without a person in the loop.

The lab needs a human to calibrate and to click, which makes it hard to answer "does it
work everywhere?" — so this drives the same Lab object directly: it calibrates itself
from the true fingertip pixels (with a pixel of noise, like a person), then walks a grid
of points on the bench and asks each one to be touched, recording what happened.

A point fails when the fingertips end more than `--limit` mm from it, when the arm stalls
with the target still ahead of it (the "pushing the table" case), or when the arm touches
the bench on the way.

    ./.venv/bin/python tools/lab_selftest.py            # the default grid
    ./.venv/bin/python tools/lab_selftest.py --noise 0  # perfect clicks
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mujoco
import numpy as np

from tools import calib_lab


def calibrate(lab, noise: float, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    for _ in range(len(lab.poses)):
        lab.settle()
        lab.served = (np.asarray(lab.q, dtype=float).copy(), float(lab.grip))
        pixel = lab.scene.project(np.array([lab.tip()]), name="front", size=640)[0]
        lab.click(*(pixel + rng.normal(scale=noise, size=2)))
    lab.set_mode("control")


def bench_contacts(lab) -> int:
    """Contacts between the *moving* part of the arm and the bench.

    The base and the shoulder are bolted to the table, so they are always in contact;
    counting them says nothing. Only the links that should never touch the bench count:
    the forearm, the wrist and the gripper.
    """
    model, data = lab.scene.model, lab.scene.data
    table = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "table")
    if table < 0:
        return 0
    distal = {model.body(name).id for name in
              ("lower_arm", "wrist", "gripper", "moving_jaw_so101_v1")
              if model.body(name).id >= 0}
    hits = 0
    for index in range(data.ncon):
        contact = data.contact[index]
        pair = {contact.geom1, contact.geom2}
        if table not in pair:
            continue
        other = (pair - {table}).pop()
        if model.geom_bodyid[other] in distal:
            hits += 1
    return hits


def run_point(lab, point, action: str, limit: float = 25.0) -> dict:
    lab.settle(limit=20)
    pixel = lab.scene.project(np.array([point]), name="front", size=640)[0]
    lab.click(*pixel, action=action)
    tip_before = lab.tip().copy()
    stalled = 0
    previous = tip_before
    contacts = 0
    below = False
    for step in range(4000):
        lab.step(0.01)
        contacts = max(contacts, bench_contacts(lab))
        if step % 10 == 0:
            moved = float(np.linalg.norm(lab.tip() - previous))
            previous = lab.tip().copy()
            if moved < 0.001 and not lab.settled(0.02):
                stalled += 1
            else:
                stalled = 0
        if float(lab.tip()[2]) < calib_lab.Z_FLOOR - 0.001:
            below = True
        if lab.settled(0.02):
            break
    aimed = float(np.linalg.norm(lab.tip(1.0) - np.asarray(point, dtype=float))) * 1e3
    return {
        "error_mm": aimed,
        "contact_mm": lab.contact_mm,
        "stalled": stalled > 2,
        "through_bench": below,
        "bench_contacts": contacts,
        "message": lab.message,
        "tip": lab.tip().copy(),
        "moved": float(np.linalg.norm(lab.tip() - tip_before)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--noise", type=float, default=1.0, help="pixels of click noise")
    parser.add_argument("--limit", type=float, default=25.0, help="mm that counts as a hit")
    parser.add_argument("--action", default="touch", choices=("touch", "pick"))
    parser.add_argument("--stride", type=float, default=0.06, help="grid spacing, metres")
    args = parser.parse_args()

    lab = calib_lab.Lab(0)
    calibrate(lab, args.noise)
    print(f"calibrated: {len(lab.clicks)} clicks, held-out {lab.held_error:.2f} px, "
          f"camera centre {lab.centre_error:.1f} mm")

    xs = np.arange(0.08, 0.27, args.stride)
    ys = np.arange(-0.17, 0.18, args.stride)
    rows = []
    for x in xs:
        for y in ys:
            point = np.array([x, y, calib_lab.BENCH_Z])
            solution, _ = lab.solve_tip(point, aim=1.0)
            if float(np.linalg.norm(lab.tip(1.0, solution) - point)) > 0.005:
                continue                     # out of reach: not a fair test
            if lab.in_box(point):
                continue                     # the container is a keep-out, not a target
            row = run_point(lab, point, args.action, args.limit)
            row.update({"x": float(x), "y": float(y)})
            rows.append(row)

    print(f"\n  x      y    aim error  stall  bench  message")
    bad = 0
    for row in rows:
        distance = row["error_mm"]
        # the pads touching the bench at the end is what a touch *is*; going through it,
        # stalling with the target ahead, or landing far away are the failures
        failed = (distance > args.limit or row["stalled"] or row["through_bench"])
        bad += int(failed)
        mark = "  FAIL" if failed else ""
        print(f"  {row['x']:.2f}  {row['y']:+.2f}  {distance:6.0f} mm  "
              f"{'yes' if row['stalled'] else ' no':>5}  {row['bench_contacts']:3d}   "
              f"{row['message'][:36]}{mark}")

    print(f"\n{len(rows)} points tried, {bad} failed")
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
