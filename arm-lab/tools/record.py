"""Record demonstrations as the conversation the policy will be asked to continue.

One episode is one conversation: the picture and the measured joints before each move,
and the move the expert made. The moves come from `robot.expert`, which is told where
the cube and the box are — that is what makes it a teacher. The policy is later trained
to produce the same moves *from the picture*, which is the whole task.

    ./.venv/bin/python tools/record.py --episodes 8 --out data/raw
    ./.venv/bin/python tools/record.py --episodes 40 --out data/raw --seed 100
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

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mj.executor import MujocoArm
from mj.scene import Scene
from robot.control import Executor
from robot.expert import pick_and_place
from robot.frame import to_graph
from robot.kinematics import ready_q, tcp_pose
from robot.model import grasp_offset
from robot.model import arm_state
from vla.schema import Answer, Waypoint, grip_of

LABELS = (
    "travel", "descend", "close", "lift", "carry", "lower", "open", "retreat",
)


INSTRUCTIONS = (
    "put the {c} cube in the box",
    "put the {c} one in the box",
    "place the {c} cube in the box",
    "place the {c} cube inside the green box",
    "move the {c} cube into the box",
    "the {c} cube goes in the box",
    "pick up the {c} cube and put it in the box",
    "drop the {c} cube in the box",
    "take the {c} cube to the box",
    "the {c} cube belongs in the box",
    "get the {c} cube into the box",
    "can you put the {c} cube in the box",
)

MOVED = ("I moved the jaws {d} cm {dir}.", "The jaws went {d} cm {dir}.",
         "That was {d} cm {dir}.", "I took the jaws {d} cm {dir}.")
OVER = ("The jaws are over the {c} cube.", "The jaws sit above the {c} cube.",
        "The {c} cube is right under the jaws.")
HOLDING = ("The {c} cube is in the jaws.", "The jaws hold the {c} cube.",
           "The {c} cube came with them.")
FAR = ("The {c} cube is {side} of the jaws, about {d} cm {depth}.",
       "I see the {c} cube {side} of the jaws, roughly {d} cm {depth}.",
       "The {c} cube sits about {d} cm {depth}, {side} of the jaws.")
BOXED = ("The box is {side} of the jaws, about {d} cm {depth}.",
         "The box lies about {d} cm {depth}, {side} of the jaws.")
START = ("The episode starts.", "New episode.", "Starting from the home pose.")


def direction(delta) -> str:
    """Which way the jaws went, in words a person would use."""
    dx, dy, dz = delta
    if abs(dz) > max(abs(dx), abs(dy)):
        return "down" if dz < 0 else "up"
    if abs(dy) > abs(dx):
        return "further from me" if dy > 0 else "back toward me"
    return "to the right" if dx > 0 else "to the left"


def moved(before, now, rng) -> str:
    """How far the jaws travelled since the last picture."""
    delta = np.subtract(now, before)
    distance = float((delta ** 2).sum()) ** 0.5
    return MOVED[rng.integers(len(MOVED))].format(d=round(1e2 * distance), dir=direction(delta))


def observe(cube, jaws, holding, colour, rng, box: bool = False) -> str:
    """What a person would say they see, in one of several ways of saying it.

    A command ("Go above the red cube") teaches the model to narrate; an observation
    teaches it to look. The numbers come from the geometry the teacher already knows —
    the student has to read them off the picture. Several phrasings, because one
    sentence repeated a thousand times is a sentence the model can memorise.
    """
    if holding:
        return HOLDING[rng.integers(len(HOLDING))].format(c=colour)
    dx, dy = cube[0] - jaws[0], cube[1] - jaws[1]
    distance = (dx * dx + dy * dy) ** 0.5
    if distance < 0.02:
        return OVER[rng.integers(len(OVER))].format(c=colour)
    side = "right" if dx > 0.01 else ("left" if dx < -0.01 else "straight ahead")
    depth = "beyond them" if dy > 0.01 else ("before them" if dy < -0.01 else "level with them")
    bank = BOXED if box else FAR
    return bank[rng.integers(len(bank))].format(c=colour, side=side, depth=depth,
                                                d=round(1e2 * distance))


def label_for(phase: str, cube, jaws, box, holding: bool, colour: str, rng) -> str:
    if phase in ("travel", "descend", "close"):
        return observe(cube, jaws, holding, colour, rng)
    if phase == "lift":
        return observe(cube, jaws, True, colour, rng)
    if phase in ("carry", "lower", "open", "retreat"):
        return observe(box, jaws, False, "box", rng, box=True)
    return observe(cube, jaws, holding, colour, rng)

# A miss, then the recovery. Recorded deliberately: every successful episode taught the
# model that a grasp is followed by "lift it", so it narrated a success it never had.
# These turns say the jaws closed on air and what to do about it — and the state line
# handed to the model carries the same fact, because the gripper measures itself.
MISS_OFFSET = 0.03   # metres off the cube: the jaws close on air
MISS_PHASES = ("travel", "close", "lift")
RETRIES = 3


def miss_prelude(cube, roll) -> list[tuple]:
    """Three moves that aim off the cube, so the grasp tells the truth about failing."""
    x, y, _ = cube
    off = y + MISS_OFFSET
    return [
        (Waypoint(x=x, y=off, z=0.07, grip=0.65, roll=roll), "travel"),
        (Waypoint(x=x, y=off, z=0.01, grip=1.0, roll=roll), "close"),
        (Waypoint(x=x, y=off, z=0.07, grip=1.0, roll=roll), "lift"),
    ]


def record_episode(scene: Scene, executor: Executor, arm, colour: str, size: int,
                   folder: Path, miss: bool = False, task: str | None = None) -> dict:
    """Play one pick-and-place and write every turn of it."""
    task = task or f"put the {colour} cube in the box"
    box_id = mujoco.mj_name2id(scene.model, mujoco.mjtObj.mjOBJ_BODY, "box")
    cube = scene.state().cubes[f"{colour}_cube"]
    box = scene.data.xpos[box_id]
    roll = float(scene.joints()[4])
    moves = [(move, label) for move, label in zip(pick_and_place(to_graph(cube), to_graph(box), roll), LABELS)]
    if miss:
        moves = miss_prelude(to_graph(cube), roll) + moves

    sentences = np.random.default_rng(scene.seed + 7919)
    images = folder / "images"
    images.mkdir(parents=True, exist_ok=True)
    turns = []
    last = "home"
    previous_grip = None
    holding = False
    previous_jaws = None
    for index, (move, phase) in enumerate(moves):
        joints = scene.joints()
        tool, rotation = tcp_pose(arm, joints[:5])
        jaws = to_graph(tool + rotation @ grasp_offset(grip_of(float(joints[5]))))
        state = label_for(phase, to_graph(cube), jaws, to_graph(box), holding, colour, sentences)
        if previous_jaws is None:
            thought = f"{START[sentences.integers(len(START))]} {state}"
        else:
            thought = f"{moved(previous_jaws, jaws, sentences)} {state}"
        previous_jaws = jaws
        image = Image.fromarray(scene.render(size=640, axes=True)).resize(
            (size, size), Image.LANCZOS)
        name = f"{index:03d}.jpg"
        image.save(images / name, quality=88)

        turns.append({
            "index": index,
            "image": f"images/{name}",
            "before": f"images/{max(0, index - 1):03d}.jpg" if index else None,
            "joints": [round(float(v), 4) for v in joints[:5]],
            "grip": round(grip_of(float(joints[5])), 3),
            "roll": round(float(joints[4]), 4),
            "last": last,
            "thought": thought,
            "action": move.as_object(),
            "commanded": previous_grip,
        })
        playback = executor.play(executor.plan(Answer(thought="", waypoints=(move,))))
        last = playback.last
        previous_grip = move.grip
        holding = "holding" in last

    with (folder / "turns.jsonl").open("w") as handle:
        for turn in turns:
            handle.write(json.dumps(turn) + "\n")
    meta = {
        "task": task,
        "miss": miss,
        "colour": colour,
        "seed": scene.seed,
        "success": scene.cubes_in_box() >= 1,
        "turns": len(turns),
        "image_size": size,
        "action_frame": {"x": "right of the arm", "y": "away from the arm", "z": "up"},
    }
    (folder / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=8)
    parser.add_argument("--out", default="data/raw")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--size", type=int, default=320, help="pixels the policy sees")
    parser.add_argument("--misses", type=float, default=0.3,
                        help="fraction of episodes that miss first and recover")
    args = parser.parse_args()

    arm = arm_state()
    out = Path(args.out)
    colours = ("red", "green", "blue", "yellow")
    started = time.perf_counter()
    kept = 0
    rng = np.random.default_rng(args.seed)
    for episode in range(args.episodes):
        seed = args.seed + episode
        colour = colours[episode % len(colours)]
        miss = bool(rng.random() < args.misses)
        for attempt in range(RETRIES):
            attempts = seed + attempt * 1000
            scene = Scene(seed=attempts)
            scene.reset(attempts)
            rng = np.random.default_rng(attempts + 31)
            # a sliver of camera wobble, fixed for the episode, and a start pose that is
            # not always home: without either the policy can key on one pixel or one posture
            scene.jitter_view(rng)
            start = np.clip(ready_q(arm) + rng.uniform(-0.15, 0.15, len(arm.axes)),
                            arm.limits[:, 0], arm.limits[:, 1])
            scene.set_joints(start, 0.0)
            scene.control(0.8)
            task = INSTRUCTIONS[episode % len(INSTRUCTIONS)].format(c=colour)
            executor = Executor(MujocoArm(scene, arm), arm)
            folder = out / f"{episode:04d}"
            meta = record_episode(scene, executor, arm, colour, args.size, folder,
                                  miss=miss, task=task)
            if meta["success"]:
                kept += 1
                tag = "miss+recover" if meta["miss"] else "clean"
                print(f"  {folder.name}  {meta['task']:<34} turns {meta['turns']}  {tag}")
                break
            print(f"  {folder.name}  {meta['task']:<34} turns {meta['turns']}  FAILED, retry")
        else:
            print(f"  {folder.name}  gave up after {RETRIES} tries")
    took = time.perf_counter() - started
    print(f"\n{kept}/{args.episodes} episodes recorded in {took:.1f} s -> {out}")


if __name__ == "__main__":
    main()
