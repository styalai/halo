"""Run the policy closed-loop and count what it actually does.

Two questions in one number each: did it take *the cube it was told to*, and does it do
the same thing every episode? The second matters because a policy that always emits the
same waypoint can still knock a cube into a box by luck.

    ./.venv/bin/python tools/evaluate_closed_loop.py --model <path> --episodes 10
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mj.executor import MujocoArm
from mj.scene import Scene
from robot.control import Executor
from robot.kinematics import ready_q
from robot.model import arm_state
from vla.parse import parse_answer
from vla.policy import Ministral
from vla.prompt import conversation, user_turn
from vla.schema import Answer, grip_of

COLOURS = ("red", "green", "blue", "yellow")


def run_episode(policy, seed: int, colour: str, steps: int, size: int) -> dict:
    arm = arm_state()
    scene = Scene(seed=seed)
    scene.reset(seed)
    scene.set_joints(ready_q(arm), 0.0)
    scene.control(0.8)
    executor = Executor(MujocoArm(scene, arm), arm)
    box = scene.data.xpos[scene._body("box")]
    task = f"put the {colour} cube in the box"

    turns: list[dict] = []
    last, command, previous_image = "home", None, None
    actions, results = [], []
    for _ in range(steps):
        image = Image.fromarray(scene.render(size=640)).resize((size, size), Image.LANCZOS)
        joints = scene.joints()
        grip = grip_of(float(joints[5]))
        chat, pictures = conversation(task, joints[:5], grip, float(joints[4]), last,
                                      turns, keep=3, commanded=command,
                                      previous_image=previous_image)
        text = policy(pictures + [image], chat)
        answer = parse_answer(text, fallback_roll=float(joints[4]))
        if not answer.usable:
            results.append(answer.error or "unusable")
            break
        move = answer.waypoints[0]
        turn_user = user_turn(task, joints[:5], grip, float(joints[4]), last, command,
                              previous=previous_image is not None)
        playback = executor.play(executor.plan(Answer(thought=answer.thought, waypoints=(move,))))
        turns.append({"user": turn_user, "images": [previous_image, image] if previous_image else [image],
                      "assistant": {"role": "assistant", "content": [{"type": "text", "text": text}]}})
        previous_image, command, last = image, move.grip, playback.last
        actions.append(move.as_object())
        results.append(playback.last)
        if scene.cubes_in_box() >= 1:
            break

    placed = {}
    centre = box
    for name, position in scene.state().cubes.items():
        offset = position - centre
        placed[name] = bool(abs(offset[0]) < 0.045 and abs(offset[1]) < 0.045
                            and 0.005 < position[2] < 0.05)
    return {
        "seed": seed,
        "colour": colour,
        "success": placed.get(f"{colour}_cube", False),
        "any_in_box": sum(placed.values()),
        "actions": actions,
        "results": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="/Users/arthur/Documents/code/whitecircle/ministral-so101-v2")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--steps", type=int, default=12, help="decisions per episode")
    parser.add_argument("--seed", type=int, default=500, help="held-out scenes")
    parser.add_argument("--size", type=int, default=320)
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    policy = Ministral(args.model)
    started = time.perf_counter()
    episodes = []
    for index in range(args.episodes):
        colour = COLOURS[index % len(COLOURS)]
        result = run_episode(policy, args.seed + index, colour, args.steps, args.size)
        episodes.append(result)
        print("  scene %3d %-6s success=%-5s in box %d/%d  %2d decisions  %s" % (
            result["seed"], colour, result["success"], result["any_in_box"], 4,
            len(result["actions"]), result["results"][-1] if result["results"] else ""))

    successes = sum(e["success"] for e in episodes)
    firsts = [tuple(e["actions"][0].values()) for e in episodes if e["actions"]]
    distinct = len(set(firsts))
    print("\n%d/%d episodes put the *named* cube in the box (%.0f%%)" % (
        successes, len(episodes), 100 * successes / max(len(episodes), 1)))
    print("first decision: %d distinct points across %d episodes" % (distinct, len(firsts)))
    if firsts:
        spread = np.std(np.asarray(firsts), axis=0)
        print("first decision spread  x %4.0f mm  y %4.0f mm  z %4.0f mm"
              % (1e3 * spread[0], 1e3 * spread[1], 1e3 * spread[2]))
    print("%.0f s total" % (time.perf_counter() - started))
    path = args.out or "/tmp/closed_loop.json"
    Path(path).write_text(json.dumps(episodes, indent=1))
    print("wrote", path)


if __name__ == "__main__":
    main()
