"""Run the aim rules with a perfect answer, before any model exists.

The oracle knows the object's true position, projects it into the wrist image, and says
the three words. If the rule table cannot touch the object with perfect words, no model
can — so this tests the controller on its own.

    ./.venv/bin/python tools/oracle_aim.py --episodes 20
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import mj.props as props
from mj.executor import MujocoArm
from mj.scene import Scene
from robot.ego import EgoArm
from robot.kinematics import ready_q
from robot.model import arm_state
from robot.frame import from_graph, to_graph
from vla import aim

SIZE = 320
MAX_TURNS = 24
SUCCESS = 0.010


def episode(seed: int) -> dict | None:
    arm = arm_state()
    scene = Scene(seed=seed, varied=True, physical=True)
    scene.reset(seed)
    rng = np.random.default_rng(seed)
    scene.jitter_view(rng)
    props.recolour_arm(scene, rng)
    for shape in props.SHAPES:
        for colour in props.COLOURS:
            props.park(scene, scene._body(props.name_of(shape, colour)))
    scene.set_joints(np.clip(ready_q(arm) + rng.uniform(-0.15, 0.15, len(arm.axes)),
                             arm.limits[:, 0], arm.limits[:, 1]), 0.0)
    scene.control(1.2)

    shape, colour = "cube", "red"
    scale, _ = props.size_of(rng)
    extent = np.array(props.EXTENT[shape]) * scale
    spot = None
    for _ in range(200):
        candidate = np.array([rng.uniform(-0.18, 0.18), rng.uniform(0.13, 0.26)])
        if np.linalg.norm(candidate) > 0.12:
            spot = candidate
            break
    if spot is None:
        return None
    world = from_graph(float(spot[0]), float(spot[1]), 0.0)
    props.show(scene, scene._body(props.name_of(shape, colour)), list(props.COLOURS[colour]),
               [float(world[0]), float(world[1]), float(extent[2])])
    scene.control(0.6)
    mujoco.mj_forward(scene.model, scene.data)

    body = scene._body(props.name_of(shape, colour))
    centre = np.array(to_graph(scene.data.xpos[body]))
    centre[2] = extent[2]

    hardware = MujocoArm(scene, arm)
    ego = EgoArm(hardware, arm)
    steps = aim.Steps()
    turns = []
    for _ in range(MAX_TURNS):
        gap = float(np.linalg.norm(np.maximum(np.abs(ego.tip() - centre) - extent, 0.0)))
        if gap <= SUCCESS:
            return {"turns": len(turns), "gap": gap, "ok": True}
        p0, p1 = scene.project(np.array([centre - [extent[0], 0, 0],
                                         centre + [extent[0], 0, 0]]),
                               name="wrist_cam", size=SIZE)
        u, v = scene.project(np.array([centre]), name="wrist_cam", size=SIZE)[0]
        if np.isnan(u) or not (0 <= u < SIZE and 0 <= v < SIZE):
            judgement = {"where": "left", "height": "level", "size": "far"}   # search
            turns.append(("search", judgement))
            ego.turn("pan_left", "small")
            scene.control(0.3)
            continue
        judgement = aim.classify(float(u), float(v), float(np.linalg.norm(p1 - p0)))
        size = steps.for_direction(judgement["where"] if judgement["where"] != "centre"
                                   else judgement["height"] if judgement["height"] != "level"
                                   else "forward")
        move = aim.command(judgement, size)
        turns.append((aim.format(judgement), move))
        if move["command"] == "grip":
            ego.gripper(move["state"])
            scene.control(0.3)
            continue
        ego.move(move["direction"], move["size"])
        scene.control(0.3)
    gap = float(np.linalg.norm(np.maximum(np.abs(ego.tip() - centre) - extent, 0.0)))
    return {"turns": len(turns), "gap": gap, "ok": False}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    results = [episode(args.seed + i) for i in range(args.episodes)]
    kept = [r for r in results if r]
    hits = [r for r in kept if r["ok"]]
    print(f"touched {len(hits)}/{len(kept)} with perfect words")
    if hits:
        print("turns to touch:", sorted(r["turns"] for r in hits))
    if kept:
        print("median gap when it failed:",
              round(1e3 * float(np.median([r["gap"] for r in kept if not r["ok"]]) or 0)), "mm")


if __name__ == "__main__":
    main()
