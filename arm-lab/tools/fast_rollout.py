"""Fast in-process rollout of one contract primitive, for GRPO.

`Bench` moves the arm on simulated time, so a rollout needs no render, no HTTP and no
sleep. One instance is reused and the scene resets to its seed between rollouts.

    ./.venv/bin/python tools/fast_rollout.py --seed 2

Prints one line per primitive with the measured result the reward reads.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from tools.calib_lab import CONTACT_MM, HOLD_CLOSURE, PICK_CONTACT_MM, Lab

SIZE = 640
DT = 1.0 / 120.0
MAX_STEPS = 120 * 40          # 40 s of simulated time is far beyond any primitive


class Rollout:
    """One reusable MuJoCo bench that executes primitives without rendering."""

    def __init__(self, seed: int = 2, dt: float = 0.05) -> None:
        self.bench = Lab(seed=seed, persist=True)
        self.bench.load()                     # the saved camera the prompts were made with
        self.bench.set_mode("control")
        self.bench.persist = False            # no trace files during rollouts
        self.seed = seed
        self.dt = float(dt)

    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            self.seed = int(seed)
        self.bench.scene.reset(self.seed)
        self.bench.reset_scene()

    def frame(self):
        from PIL import Image
        return Image.fromarray(self.bench.scene.render(size=SIZE, axes=True))

    def run(self, primitive: dict) -> dict:
        bench = self.bench
        action = str(primitive.get("action", "go"))
        object_pixel = primitive.get("object", [320, 320])
        toward = primitive.get("toward")
        bench.request({"primitive": {"action": action,
                                     "object": list(object_pixel),
                                     "toward": None if toward is None else list(toward)}})
        steps = 0
        for steps in range(MAX_STEPS):
            bench.drain()
            bench.step(self.dt)
            if (bench.settled(0.02) and not bench.queue and not bench.close_then
                    and bench.close_at is None):
                break
        for _ in range(max(1, int(0.25 / self.dt))):   # let a contact settle
            bench.drain()
            bench.step(self.dt)
        ok, note = bench.verified(action)
        if action == "push":
            moved = bench.push_moved
            off = bench.push_off
            ok = (moved is not None and moved >= 10.0
                  and (off is None or off <= 10.0))
        return {
            "action": action,
            "ok": bool(ok),
            "message": note,
            "contact_mm": bench.contact_mm,
            "closed_pct": bench.closed_pct,
            "push_moved_mm": bench.push_moved,
            "push_off_mm": bench.push_off,
            "steps": steps,
        }

    def pixel_of(self, colour: str) -> list[int] | None:
        pixel = self.bench.cube_pixels().get(colour)
        if pixel is None:
            return None
        return [int(round(pixel[0])), int(round(pixel[1]))]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=2)
    parser.add_argument("--dt", type=float, default=0.05)
    args = parser.parse_args()
    rollout = Rollout(args.seed, dt=args.dt)
    started = time.perf_counter()
    rollout.reset(args.seed)
    print("frame", np.asarray(rollout.frame()).shape,
          f"{time.perf_counter() - started:.2f} s")
    for colour in ("red", "green", "blue", "yellow"):
        pixel = rollout.pixel_of(colour)
        if pixel is None:
            continue
        for action in ("go", "touch", "pick"):
            started = time.perf_counter()
            rollout.reset(args.seed)
            result = rollout.run({"action": action, "object": pixel})
            print(f"{colour:6} {action:5} {pixel} ok={result['ok']} "
                  f"contact={result['contact_mm']} closed={result['closed_pct']} "
                  f"{1000 * (time.perf_counter() - started):.0f} ms | {result['message']}")
        pixel = rollout.pixel_of(colour)
        toward = [min(SIZE - 1, pixel[0] + 60), pixel[1]]
        started = time.perf_counter()
        rollout.reset(args.seed)
        result = rollout.run({"action": "push", "object": pixel, "toward": toward})
        print(f"{colour:6} push  {pixel} -> {toward} ok={result['ok']} "
              f"moved={result['push_moved_mm']} off={result['push_off_mm']} "
              f"{1000 * (time.perf_counter() - started):.0f} ms | {result['message']}")


if __name__ == "__main__":
    main()
