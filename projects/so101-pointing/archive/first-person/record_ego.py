"""Record touch as ego commands: one small command per turn, from the wrist camera's view.

The expert here is a servo, not a script: look at where the object is relative to the
jaws, pick the axis with the largest error, and issue the word-sized command for it. That
is the same loop the model has to learn, and it makes the data a sequence of choices
(`move right medium`, `move forward small`) rather than a coordinate to regress.

Each turn carries two pictures — the front camera for context, the wrist camera for
precision — because the target is often outside the wrist view at the start.

    ./.venv/bin/python tools/record_ego.py --episodes 40 --out data/ego
    ./.venv/bin/python tools/halo_dataset.py --rows data/ego/rows.jsonl --root data/ego --out data/ego/halo
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import mj.props as props
from mj.executor import MujocoArm
from mj.scene import Scene
from robot.ego import EgoArm
from robot.frame import from_graph, to_graph
from robot.kinematics import ready_q, tcp_pose
from robot.model import arm_state
from vla import ego_text
from vla.prompt import state_line
from vla.schema import grip_of

from robot.ego import SIZE as WORD_SIZE


def props_size(word: str) -> float:
    return WORD_SIZE[word]


FAR_SHARE = 0.60
FAR_MIN = 0.16
NEAR_MIN, NEAR_MAX = 0.06, 0.14
SUCCESS = 0.010
MAX_TURNS = 14
FAULT = 0.33


class Recorder:
    def __init__(self, out: Path, size: int) -> None:
        self.out = out
        self.size = size
        self.arm = arm_state()
        self.scene = Scene(seed=0, varied=True, physical=True)
        self.hardware = MujocoArm(self.scene, self.arm)
        self.ego = EgoArm(self.hardware, self.arm)
        (out / "images").mkdir(parents=True, exist_ok=True)

    def tip(self) -> np.ndarray:
        joints = self.scene.joints()
        tool, rotation = tcp_pose(self.arm, joints[:5])
        from robot.model import grasp_offset

        return np.array(to_graph(tool + rotation @ grasp_offset(float(self.ego.grip()))))

    def state(self) -> str:
        joints = self.scene.joints()
        return state_line(joints[:5], grip_of(float(joints[5])), float(joints[4]), "ok")

    def shot(self, camera: str) -> Image.Image:
        return Image.fromarray(self.scene.render(camera=camera, size=640, axes=True)).resize(
            (self.size, self.size), Image.LANCZOS)

    def place(self, rng, shape: str, colour: str, far: bool):
        scene, model = self.scene, self.scene.model
        scale, size_word = props.size_of(rng)
        extent = np.array(props.EXTENT[shape]) * (scale if shape != "prism" else 1.0)
        start = self.tip()
        spot = None
        for _ in range(300):
            if far:
                sign = -1.0 if start[0] > 0 else 1.0
                candidate = np.array([sign * rng.uniform(0.08, 0.18), rng.uniform(0.15, 0.27)])
                ok = float(np.linalg.norm(candidate - start[:2])) >= FAR_MIN
            else:
                candidate = np.array([rng.uniform(-0.20, 0.20), rng.uniform(0.12, 0.27)])
                ok = NEAR_MIN <= float(np.linalg.norm(candidate - start[:2])) <= NEAR_MAX
            if ok:
                spot = candidate
                break
        if spot is None:
            return None
        pool = [(s, c) for s in props.SHAPES for c in props.COLOURS
                if (s, c) != (shape, colour) and c != scene.box_colour]
        companions = rng.choice(len(pool), size=3, replace=False)
        avoid = np.vstack([to_graph(scene.data.xpos[scene._body("box")])[:2], spot])
        others = props.scatter(rng, 3, {"x": (-0.20, 0.20), "y": (0.12, 0.27)}, avoid=avoid)
        if len(others) < 3:
            return None
        for (shp, col), position in zip([(shape, colour)] + [pool[int(i)] for i in companions],
                                        [spot] + others):
            height = props.EXTENT[shp][2] * (scale if shp == shape else 1.0) + 0.003
            world = from_graph(float(position[0]), float(position[1]), 0.0)
            props.show(scene, scene._body(props.name_of(shp, col)), list(props.COLOURS[col]),
                       [float(world[0]), float(world[1]), float(height)],
                       float(rng.uniform(-np.pi, np.pi)))
        scene.control(0.8)
        mujoco.mj_forward(model, scene.data)
        body = scene._body(props.name_of(shape, colour))
        centre = np.array(to_graph(scene.data.xpos[body]))
        centre[2] = extent[2]
        return {"centre": centre, "extent": extent, "size_word": size_word}

    def candidates(self, centre, extent):
        """Commands to try, largest error first."""
        tip = self.tip()
        right, up, forward = self.ego.axes()
        offset = centre - tip
        axes = (("forward", float(offset @ forward)), ("right", float(offset @ right)),
                ("up", float(offset @ up)))
        opposite = {"forward": "back", "right": "left", "up": "down"}
        for axis, signed in sorted(axes, key=lambda item: -abs(item[1])):
            magnitude = abs(signed)
            if magnitude < 0.012:
                continue
            # never more than 60% of what is left: a 6 cm lunge at a 4 cm gap overshoots,
            # and an overshoot costs two turns to undo
            step = 0.6 * magnitude
            size = ("large" if step >= props_size("large") else
                    ("medium" if step >= props_size("medium") else "small"))
            direction = axis if signed >= 0 else opposite[axis]
            yield {"command": "move", "direction": direction, "size": size}

    def command_for(self, centre, extent) -> dict | None:
        """The first candidate the arm can actually follow from here.

        The largest error is not always reachable — a sideways move at full stretch is
        short no matter how it is asked for — so the axes are tried in order until one
        produces a real joint move.
        """
        now = self.ego.joints()
        for candidate in self.candidates(centre, extent):
            planned = self.ego.plan_move(candidate["direction"], candidate["size"])
            if planned is None:
                continue
            q, note = planned
            if q is None:                      # refused: the table is in the way
                continue
            if float(np.abs(np.asarray(q) - now).max()) > 0.05:
                return candidate
        return None

    def episode(self, seed: int, fault: bool) -> dict | None:
        rng = np.random.default_rng(seed)
        scene = self.scene
        scene.reset(seed)
        scene.jitter_view(rng)
        props.recolour_arm(scene, rng)
        scene.set_joints(np.clip(ready_q(self.arm) + rng.uniform(-0.15, 0.15, len(self.arm.axes)),
                                 self.arm.limits[:, 0], self.arm.limits[:, 1]), 0.0)
        scene.control(1.2)
        mujoco.mj_forward(scene.model, scene.data)

        shape = str(rng.choice(props.SHAPES))
        colour = str(rng.choice(list(props.COLOURS)))
        placed = self.place(rng, shape, colour, bool(rng.random() < FAR_SHARE))
        if placed is None:
            return None
        centre, extent, size_word = placed["centre"], placed["extent"], placed["size_word"]
        task = f"touch the {size_word} {colour} {shape}"
        turns, fault_at = [], None
        if fault:
            fault_at = int(rng.integers(2, 6))

        for index in range(MAX_TURNS):
            gap = float(np.linalg.norm(np.maximum(np.abs(self.tip() - centre) - extent, 0.0)))
            if gap <= SUCCESS:
                return None if len(turns) < 2 else {"turns": turns, "task": task, "seed": seed}
            command = self.command_for(centre, extent)
            if command is None:
                command = {"command": "move", "direction": "forward", "size": "small"}
            front, wrist = self.shot("front"), self.shot("wrist_cam")
            thought = {"forward": "It is beyond the jaws; a little closer.",
                       "back": "Too close; backing off.",
                       "left": "It is off to the left of the jaws.",
                       "right": "It is off to the right of the jaws.",
                       "up": "It sits higher than the jaws.",
                       "down": "It sits lower than the jaws."}.get(
                command.get("direction", ""), "Closing the gap.")
            turns.append({"state": self.state(), "thought": thought, "command": command,
                          "front": front, "wrist": wrist})
            self.ego.move(command["direction"], command["size"])
            scene.control(0.35)
            mujoco.mj_forward(scene.model, scene.data)
            if fault and index == fault_at:
                # the scene nudges the object: a new picture and state, no reply to learn
                body = scene._body(props.name_of(shape, colour))
                joint = scene.model.body_jntadr[body]
                qadr = scene.model.jnt_qposadr[joint]
                scene.data.qpos[qadr] += float(rng.uniform(-0.04, 0.04))
                scene.data.qpos[qadr + 1] += float(rng.uniform(-0.04, 0.04))
                scene.data.qvel[scene.model.jnt_dofadr[joint]:
                                scene.model.jnt_dofadr[joint] + 6] = 0.0
                scene.control(0.2)
                mujoco.mj_forward(scene.model, scene.data)
                centre = np.array(to_graph(scene.data.xpos[body]))
                centre[2] = extent[2]
                front, wrist = self.shot("front"), self.shot("wrist_cam")
                turns.append({"state": self.state() + "\nThe last move ended somewhere else: "
                              "the object is not where it was.", "thought": None,
                              "command": None, "front": front, "wrist": wrist})
        return None


def row_of(episode: dict, root: Path) -> dict:
    messages, images = [], []
    for index, turn in enumerate(episode["turns"]):
        front = f"images/{episode['seed']:05d}_{index:02d}_front.jpg"
        wrist = f"images/{episode['seed']:05d}_{index:02d}_wrist.jpg"
        turn["front"].save(root / front, quality=88)
        turn["wrist"].save(root / wrist, quality=88)
        images += [front, wrist]
        messages.append({"role": "user", "content": [
            {"type": "image", "image": front}, {"type": "image", "image": wrist},
            {"type": "text", "text": f"Task: {episode['task']}\n{turn['state']}"}]})
        if turn["command"] is not None:
            messages.append({"role": "assistant", "content": [
                {"type": "text", "text": f"{turn['thought']}\n{ego_text.to_text(turn['command'])}"}]})
    return {"messages": messages, "images": images, "task": episode["task"],
            "episode": episode["seed"], "turns": len(episode["turns"])}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=40)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--size", type=int, default=320)
    parser.add_argument("--fault", type=float, default=FAULT)
    parser.add_argument("--out", default="data/ego")
    args = parser.parse_args()

    out = ROOT / args.out
    recorder = Recorder(out, args.size)
    rng = np.random.default_rng(args.seed)
    rows, kept, draws = [], 0, 0
    for episode in range(args.episodes):
        for attempt in range(6):
            draws += 1
            seed = args.seed + episode * 1000 + attempt * 37
            result = recorder.episode(seed, bool(rng.random() < args.fault))
            if result is not None:
                rows.append(row_of(result, out))
                kept += 1
                print(f"  {episode:4d}  {result['task']:<36} turns {len(result['turns'])}")
                break
        else:
            print(f"  {episode:4d}  gave up")
    with (out / "rows.jsonl").open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    print(f"kept {kept} of {args.episodes} from {draws} draws -> {out / 'rows.jsonl'}")


if __name__ == "__main__":
    main()
