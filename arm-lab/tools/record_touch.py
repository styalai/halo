"""Record touch episodes: approach the named object and make contact, from any side.

One episode is two to five turns. Every assistant turn is a correct action — the miss is
made by the environment between turns and shows up only as a new picture and a new state,
so the model learns the recovery and is never trained on the mistake.

    ./.venv/bin/python tools/record_touch.py --episodes 40 --out data/touch
    ./.venv/bin/python tools/halo_dataset.py --rows data/touch/rows.jsonl \
        --root data/touch --out data/touch/halo

A scene is kept only if the arm actually arrives: the fingertip has to land within 20 mm
of the pre-touch pose and the last move within 12 mm of the contact point, measured, not
assumed. The executor's `reached` flag is its own IK's opinion and is not enough — a scene
that "reaches" and ends 9 cm away was recorded before this check existed.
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
from robot.control import Executor
from robot.kinematics import ready_q, tcp_pose
from robot.model import arm_state, grasp_offset
from robot.frame import from_graph, to_graph
from vla import touch
from vla.prompt import state_line
from vla.schema import Answer, Waypoint, grip_of

X_LIM, Y_LIM, Z_LIM = (-0.24, 0.24), (0.06, 0.30), (0.008, 0.12)
FAR_SHARE = 0.60          # episodes where the object is put across the table
FAR_MIN = 0.16            # metres between the jaws and a "far" target
NEAR_MIN, NEAR_MAX = 0.06, 0.14   # a near target is near, not underneath
TWO_STEP = 0.10           # metres of reach that is too far for one move
PROBE_TOL = 0.020         # a pre-touch pose the arm misses by more is not recorded
CONTACT_TOL = 0.012       # the same for the touch itself
MISS_CLEAR = 0.020        # a miss must be this far clear of the object
MISS_GAP = 0.012          # and measure at least this far off after the move


def clamp(point) -> np.ndarray:
    return np.array([np.clip(point[0], *X_LIM), np.clip(point[1], *Y_LIM),
                     np.clip(point[2], *Z_LIM)])


def gap_of(point, centre, extent) -> float:
    return float(np.linalg.norm(np.maximum(np.abs(point - centre) - extent, 0.0)))


def extent_of(shape: str, scale: float) -> np.ndarray:
    return np.array(props.EXTENT[shape]) * (scale if shape != "prism" else 1.0)


class Recorder:
    def __init__(self, arm, out: Path, size: int, fault_share: float) -> None:
        self.arm = arm
        self.out = out
        self.size = size
        self.fault_share = fault_share
        self.scene = Scene(seed=0, varied=True, physical=True)
        (out / "images").mkdir(parents=True, exist_ok=True)

    # --- the arm, and what it can see of itself -------------------------------------
    def tip(self, grip: float = 0.8) -> np.ndarray:
        """The grasp point the waypoint means, at the grip every touch move commands.

        Measured at the *commanded* grip, not the measured jaw: closing from 0.0 to 0.8
        moves the point between the fingers 18 mm, and comparing a tip taken before the
        close with one taken after makes every move look 18 mm short.
        """
        joints = self.scene.joints()
        tool, rotation = tcp_pose(self.arm, joints[:5])
        return np.array(to_graph(tool + rotation @ grasp_offset(grip)))

    def picture(self):
        from PIL import Image

        return Image.fromarray(self.scene.render(size=640, axes=True)).resize(
            (self.size, self.size), Image.LANCZOS)

    def state(self, last: str, note: str = "") -> str:
        joints = self.scene.joints()
        text = state_line(joints[:5], grip_of(float(joints[5])), float(joints[4]), last)
        return text + ("\n" + note if note else "")

    def move(self, point, executor) -> tuple[float, Waypoint, str]:
        waypoint = Waypoint(x=float(point[0]), y=float(point[1]), z=float(point[2]),
                            grip=0.8, roll=0.0)
        step = executor.plan(Answer(thought="", waypoints=(waypoint,)))[0]
        playback = executor.play([step])
        err = float(np.linalg.norm(self.tip() - point))
        return err, waypoint, (playback.last if step.reached else step.note)

    # --- one scene ------------------------------------------------------------------
    def place(self, rng, target: tuple[str, str], far: bool) -> tuple[dict, float, str] | None:
        scene, model = self.scene, self.scene.model
        shape, colour = target
        scale, size_word = props.size_of(rng)
        start = self.tip()

        if far:
            sign = -1.0 if start[0] > 0 else 1.0
            spot = None
            for _ in range(200):
                candidate = np.array([sign * rng.uniform(0.10, 0.20), rng.uniform(0.18, 0.27)])
                if float(np.linalg.norm(candidate - start[:2])) >= FAR_MIN:
                    spot = candidate
                    break
            if spot is None:
                return None
        else:
            # never right under the jaws: a target 4 mm away teaches nothing about
            # finding an object, and it makes the "far" wording meaningless
            spot = None
            for _ in range(200):
                candidate = np.array([rng.uniform(-0.20, 0.20), rng.uniform(0.12, 0.27)])
                if NEAR_MIN <= float(np.linalg.norm(candidate - start[:2])) <= NEAR_MAX:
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

        placed = []
        for (shp, col), position in zip([(shape, colour)] + [pool[int(i)] for i in companions],
                                        [spot] + others):
            height = props.EXTENT[shp][2] * (scale if shp == shape else 1.0) + 0.003
            world = from_graph(float(position[0]), float(position[1]), 0.0)
            props.show(scene, scene._body(props.name_of(shp, col)), list(props.COLOURS[col]),
                       [float(world[0]), float(world[1]), float(height)],
                       float(rng.uniform(-np.pi, np.pi)))
            placed.append((shp, col))
        scene.control(0.8)
        mujoco.mj_forward(model, scene.data)

        body = scene._body(props.name_of(shape, colour))
        centre = np.array(to_graph(scene.data.xpos[body]))
        extent = extent_of(shape, scale)
        centre[2] = extent[2]
        return {"centre": centre, "extent": extent, "size_word": size_word,
                "start": start}, scale, size_word

    # --- one episode ----------------------------------------------------------------
    def episode(self, seed: int, fault: bool) -> dict | None:
        self.reason = "ok"
        rng = np.random.default_rng(seed)
        scene = self.scene
        scene.reset(seed)
        scene.jitter_view(rng)
        props.recolour_arm(scene, rng)
        scene.set_joints(np.clip(ready_q(self.arm) + rng.uniform(-0.15, 0.15, len(self.arm.axes)),
                                 self.arm.limits[:, 0], self.arm.limits[:, 1]), 0.0)
        scene.control(1.2)
        mujoco.mj_forward(scene.model, scene.data)

        shape, colour = (str(rng.choice(props.SHAPES)), str(rng.choice(list(props.COLOURS))))
        far = bool(rng.random() < FAR_SHARE)
        placed = self.place(rng, (shape, colour), far)
        if placed is None:
            self.reason = "place"
            return None
        data, scale, size_word = placed
        centre, extent, start = data["centre"], data["extent"], data["start"]

        # a far target is reached from the side: a top approach needs the arm high over
        # the far edge, which is exactly where the wrist runs out
        approach = str(rng.choice(("left", "right", "front") if far
                                  else ("top", "top", "left", "right", "front")))
        standoff = float(rng.uniform(0.03, 0.08))
        lift = float(rng.uniform(0.0, 0.04))
        if approach == "top":
            normal = np.array([0, 0, 1.0])
            final = centre + np.array([0, 0, extent[2] + 0.0015])
            miss_dir = np.array([0.7, 0.7, 0.0])
        elif approach in ("left", "right"):
            sign = -1.0 if approach == "left" else 1.0
            normal = np.array([sign, 0, 0])
            final = centre + normal * (extent[0] + 0.0015)
            miss_dir = np.array([0.0, 1.0, 0.0])
        else:
            normal = np.array([0, -1.0, 0])
            final = centre + normal * (extent[1] + 0.0015)
            miss_dir = np.array([1.0, 0.0, 0.0])
        pre = clamp(final + normal * standoff + np.array([0, 0, lift]))

        miss = None
        for magnitude in (0.030, 0.045, 0.060, 0.080, 0.100):
            candidate = clamp(final + miss_dir * magnitude)
            if gap_of(candidate, centre, extent) > MISS_CLEAR:
                miss = candidate
                break
        if fault and miss is None:
            self.reason = "no-miss-point"
            return None

        executor = Executor(MujocoArm(scene, self.arm), self.arm)
        task = touch.instruction(rng, size_word, colour, shape)
        turns: list[dict] = []
        spans: list[float] = []

        def turn(point, thought: str) -> float:
            before = self.tip()
            err, waypoint, last = self.move(point, executor)
            spans.append(float(np.linalg.norm(point - before)))
            # the picture belongs to this moment: rendered at the end of the episode it
            # would show the arm where it finished, not where it was when it decided
            turns.append({"state": self.state(last), "thought": thought,
                          "picture": self.picture(), "move": waypoint.as_object(),
                          "gap": gap_of(self.tip(), centre, extent), "err": err})
            return err

        # a long reach is done in two moves: clear the table, then cross. Judged by the
        # distance to the object, not to the pre-touch pose — the standoff and the lift
        # are part of every approach, and measuring from them made a 4 mm target "far".
        if far and float(np.linalg.norm((centre - start)[:2])) > TWO_STEP:
            lift_point = clamp(np.array([start[0], start[1], max(start[2], 0.095)]))
            if turn(lift_point, str(rng.choice(touch.LIFT))) > PROBE_TOL:
                self.reason = "lift"
                return None

        thought = touch.approach(rng, approach)
        side, depth = self.words(centre)
        if rng.random() < 0.5:
            thought += f" It is {side}, {depth}."
        if turn(pre, thought) > PROBE_TOL:
            self.reason = "approach"
            return None
        approach_turn = len(turns) - 1

        if fault:
            # the environment does this: no assistant turn, no target, no training signal
            err, waypoint, last = self.move(miss, executor)
            if gap_of(self.tip(), centre, extent) < MISS_GAP:
                self.reason = "miss-touched"
                return None
            note = f"The last move ended {1e3 * err:.0f} mm from where it was sent."
            turns.append({"state": self.state(last, note), "thought": None,
                          "picture": self.picture(), "move": waypoint.as_object(),
                          "gap": gap_of(self.tip(), centre, extent), "err": err})
            back = pre if approach != "top" else clamp(pre + np.array([0, 0, 0.02]))
            if turn(back, str(rng.choice(touch.MISS))) > PROBE_TOL:
                self.reason = "recover-out"
                return None
            if turn(pre, str(rng.choice(touch.REALIGN))) > PROBE_TOL:
                self.reason = "realign"
                return None

        if turn(final, str(rng.choice(touch.FINAL))) > CONTACT_TOL:
            self.reason = "touch"
            return None
        if turns[-1]["gap"] > 0.01:
            self.reason = "touch-gap"
            return None

        # written last, so a rejected scene leaves nothing behind
        for index, item in enumerate(turns):
            name = f"images/{seed:05d}_{index:02d}.jpg"
            item["picture"].save(self.out / name, quality=88)
            item["image"] = name
            del item["picture"]
        return {"turns": turns, "task": task, "episode": seed, "approach": approach,
                "distance": float(np.linalg.norm((centre - start)[:2])),
                "fault": fault, "size_word": size_word, "colour": colour, "shape": shape,
                "span": float(np.mean(spans)) if spans else 0.0}

    def words(self, centre: np.ndarray) -> tuple[str, str]:
        tip = self.tip()
        dx, dy = centre[0] - tip[0], centre[1] - tip[1]
        side = "left of the jaws" if dx < -0.02 else (
            "right of the jaws" if dx > 0.02 else "straight ahead")
        reach = float(np.hypot(dx, dy))
        depth = "close to the jaws" if reach < 0.112 else (
            "at middle distance from the jaws" if reach < 0.209 else "far from the jaws")
        return side, depth


def rows_of(episode: dict) -> dict:
    messages = []
    for item in episode["turns"]:
        messages.append({"role": "user", "content": [
            {"type": "image", "image": item["image"]},
            {"type": "text", "text": f"Task: {episode['task']}\n{item['state']}"}]})
        if item["thought"] is not None:      # the fault turn has no assistant reply
            messages.append({"role": "assistant", "content": [
                {"type": "text", "text": thought_and_move(item)}]})
    images = [item["image"] for item in episode["turns"]]
    return {"messages": messages, "images": images, "task": episode["task"],
            "episode": episode["episode"], "turns": len(episode["turns"])}


def thought_and_move(item: dict) -> str:
    return f"{item['thought']}\n{json.dumps(item['move'])}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=40)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--size", type=int, default=320)
    parser.add_argument("--fault", type=float, default=0.33, help="share with a miss")
    parser.add_argument("--out", default="data/touch")
    args = parser.parse_args()

    out = ROOT / args.out
    arm = arm_state()
    recorder = Recorder(arm, out, args.size, args.fault)
    rows, kept, attempts = [], 0, 0
    rng = np.random.default_rng(args.seed)

    for episode in range(args.episodes):
        for attempt in range(8):
            attempts += 1
            seed = args.seed + episode * 1000 + attempt * 37
            fault = bool(rng.random() < args.fault)
            result = recorder.episode(seed, fault)
            if result is not None:
                rows.append(rows_of(result))
                kept += 1
                print(f"  {episode:4d}  {result['size_word']} {result['colour']} "
                      f"{result['shape']:<8} {result['approach']:<5} "
                      f"{'fault' if result['fault'] else 'clean':<5} "
                      f"turns {len(result['turns'])}  distance {result['distance']*100:.0f} cm")
                break
        else:
            print(f"  {episode:4d}  gave up after 8 draws ({recorder.reason})")

    target = out / "rows.jsonl"
    with target.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    (out / "preview.json").write_text(json.dumps(
        [{"episode": r["episode"], "turns": r["turns"]} for r in rows], indent=1))
    print(f"\nkept {kept} of {args.episodes} episodes from {attempts} draws -> {target}")
    print("last rejection:", recorder.reason)


if __name__ == "__main__":
    main()
