"""Ask a policy where it would go, and measure how close that is to the cube.

The offline half of the eval: same prompt the pilot sends, no arm, no simulator in the
loop. Distance in centimetres between the predicted jaw point and the red cube is the
number that says whether the model learned to *see*; the closed-loop count is the
pilot's job.

    ./.venv/bin/python tools/score_policy.py --model <path> --scenes 10
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mj.scene import Scene
from vla.parse import parse_answer
from vla.policy import Ministral
from vla.prompt import SYSTEM, state_line
from vla.schema import grip_of


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="/Users/arthur/Documents/code/whitecircle/ministral-so101")
    parser.add_argument("--scenes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--size", type=int, default=320)
    args = parser.parse_args()

    policy = Ministral(args.model)
    print(f"model {args.model} | adapter {policy.adapter}")
    misses, heights, thoughts, predicted, actual = [], [], [], [], []
    for index in range(args.scenes):
        scene = Scene(seed=args.seed + index)
        scene.control(0.4)
        image = Image.fromarray(scene.render(size=640)).resize(
            (args.size, args.size), Image.LANCZOS)
        right, forward, _ = scene.control_axes()
        cube = scene.state().cubes["red_cube"]
        target = np.array([float(cube @ right), float(cube @ forward)])
        joints = scene.joints()[:5]
        body = state_line(joints, grip_of(float(scene.joints()[5])), float(joints[4]), "home")
        conversation = [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
            {"role": "user", "content": [{"type": "image"},
                                         {"type": "text", "text": "Task: put the red cube in the box\n" + body}]},
        ]
        answer = parse_answer(policy([image], conversation), fallback_roll=float(joints[4]))
        if not answer.waypoints:
            print(f"  scene {index}: unusable ({answer.error})")
            continue
        point = answer.waypoints[0]
        miss = 1e3 * float(np.linalg.norm(np.array([point.x, point.y]) - target))
        misses.append(miss)
        heights.append(point.z)
        predicted.append([point.x, point.y])
        actual.append([float(target[0]), float(target[1])])
        thoughts.append(answer.thought)
        print(f"  scene {index}: {point.as_object()}  {miss:5.0f} mm from the cube")

    if misses:
        print(f"\n{len(misses)} scenes | median {statistics.median(misses):.0f} mm | "
              f"mean {statistics.fmean(misses):.0f} mm | best {min(misses):.0f} | worst {max(misses):.0f}")
        print("heights:", [round(h, 3) for h in heights])
        # a model that answers the same point everywhere scores the mean and never looks
        spread = np.std(np.asarray(predicted), axis=0)
        truth = np.std(np.asarray(actual), axis=0)
        print("spread of the answers  x %4.1f mm  y %4.1f mm" % (1e3 * spread[0], 1e3 * spread[1]))
        print("spread of the cubes    x %4.1f mm  y %4.1f mm" % (1e3 * truth[0], 1e3 * truth[1]))
        ratio = float(np.mean(spread) / max(np.mean(truth), 1e-9))
        print("answer spread / cube spread: %.2f  %s" % (
            ratio, "(collapsed to a constant)" if ratio < 0.25 else "(it is looking)"))
        print("\nsaid:")
        for thought in thoughts:
            print("  ", thought.replace("\n", " ")[:100])


if __name__ == "__main__":
    main()
