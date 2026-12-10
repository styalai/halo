"""Build the first 500 rows of the thinking contract set.

Each scene is a varied pointing-style tabletop: cube/slab/prism/cylinder, six colours,
three sizes, an open box, jittered camera and a sampled arm pose. Every scene teaches
pick/touch/go with both the bench wording ("pick the ...", "go the ...") and the older
one ("grab", "hover over"), plus the four push directions the bench uses (left, right,
near, far). The first assistant turn carries a prose scene description and a plan;
later turns carry the updated scene and the remaining plan. No pixel, distance or joint
angle goes in the think block.

    ./.venv/bin/python tools/build_contract_thinking.py

Rows are kept only when the fixed, non-moving jaw tip can reach the target. Pick→place
episodes are rendered twice: the object is moved to the fixed tip above the box for the
second frame, then the model is asked to lower it.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mujoco
import numpy as np
from PIL import Image

from mj import props
from mj.scene import Scene
from robot.kinematics import reach, tcp_pose
from robot.model import arm_state, fixed_tip_offset
from tools.make_descriptions import jaws3_of, place, projection_ok, sample_pose
from vla.primitives import SYSTEM, state_line

SIZE = 640
OUT = Path(__file__).resolve().parents[1] / "data" / "pointing-contract-thinking"
TRAIN_SEED = 9000
VAL_SEED = 9200
TRAIN_ROWS = 3000
VAL_ROWS = 300


def fixed_tip(arm, q) -> np.ndarray:
    tool, rotation = tcp_pose(arm, np.asarray(q)[:5])
    return tool + rotation @ fixed_tip_offset()


def solve_fixed(arm, point, seed):
    offset = fixed_tip_offset()
    point = np.asarray(point, dtype=float)
    solution, _ = reach(arm, seed, point - offset, roll=0.0)
    _, rotation = tcp_pose(arm, solution.q[:5])
    solution, _ = reach(arm, solution.q, point - rotation @ offset, roll=0.0)
    return solution.q, float(np.linalg.norm(fixed_tip(arm, solution.q) - point))


def visible(image: Image.Image, pixel, colour: str, radius: int = 5) -> bool:
    u, v = int(round(pixel[0])), int(round(pixel[1]))
    if not (radius <= u < SIZE - radius and radius <= v < SIZE - radius):
        return False
    patch = np.asarray(image.crop((u - radius, v - radius, u + radius + 1,
                                   v + radius + 1)), dtype=float)
    wanted = np.asarray(props.COLOURS[colour][:3], dtype=float) * 255.0
    return bool((np.linalg.norm(patch - wanted, axis=2) < 120.0).sum() >= 4)


def object_name(prop: dict) -> str:
    return f"{prop['size']} {prop['colour']} {prop['shape']}"


def scene_sentence(visible_props: list[tuple[dict, np.ndarray, np.ndarray]],
                   box_pixel: np.ndarray) -> str:
    parts = []
    for prop, _world, pixel in visible_props[:3]:
        side = "left" if pixel[0] < box_pixel[0] else "right"
        parts.append(f"a {object_name(prop)} {side} of the box")
    return "I see " + ", ".join(parts) + "."


def think(scene: str, plan: str) -> str:
    return f"[THINK]\nscene: {scene}\nplan: {plan}\n[/THINK]"


def action_json(action: str, u: float | None = None, v: float | None = None,
                toward=None, closed: bool | None = None,
                rotation: float | None = None) -> str:
    if action == "jaw":
        body = {"action": "jaw", "closed": bool(closed),
                "rotation": round(float(rotation), 1)}
    else:
        # A projection just inside the frame can round to 640, which the contract refuses.
        # Clamping keeps every label inside the picture the model is asked about.
        body = {"action": action, "object": [int(min(round(u), SIZE - 1)),
                                             int(min(round(v), SIZE - 1))]}
        if toward is not None:
            body["toward"] = [int(min(round(toward[0]), SIZE - 1)),
                              int(min(round(toward[1]), SIZE - 1))]
    return json.dumps(body, separators=(",", ":"))


def assistant(scene: str, plan: str, action: str, **kwargs) -> dict:
    text = think(scene, plan) + "\n" + action_json(action, **kwargs)
    return {"role": "assistant", "content": [{"type": "text", "text": text}]}


def assistant_plain(action: str, **kwargs) -> dict:
    """A later turn: the plan is already in the history, so answer with the JSON alone."""
    return {"role": "assistant", "content": [{"type": "text", "text": action_json(action, **kwargs)}]}


def user(image: str, task: str, state: str) -> dict:
    return {"role": "user", "content": [
        {"type": "image", "image": image},
        {"type": "text", "text": f"Task: {task}\n{state}"},
    ]}


def rows_for_scene(seed: int, images: Path, mount: str) -> list[dict]:
    rng = np.random.default_rng(seed)
    arm = arm_state()
    scene = Scene(seed=seed, varied=True)
    scene.reset(seed)
    scene.jitter_view(rng)
    props.recolour_arm(scene, rng)
    shown, box = place(scene, rng, 4)
    for _ in range(8):
        joints, grip = sample_pose(
            arm, rng, avoid=[(prop["x"], prop["y"]) for prop in shown])
        scene.set_joints(joints, grip)
        scene.control(0.5)
        if projection_ok(scene, shown, jaws3_of(scene, arm), size=SIZE):
            break
    mujoco.mj_forward(scene.model, scene.data)
    first = Image.fromarray(scene.render(size=SIZE, axes=True))

    visible_props = []
    for prop in shown:
        body = scene._body(props.name_of(prop["shape"], prop["colour"]))
        world = scene.data.mocap_pos[scene.model.body_mocapid[body]].copy()
        pixel = scene.project(np.array([world]), name="front", size=SIZE)[0]
        if visible(first, pixel, prop["colour"]):
            visible_props.append((prop, world, pixel))
    if not visible_props:
        return []

    target_prop, target_world, target_pixel = visible_props[seed % len(visible_props)]
    q, residual = solve_fixed(arm, target_world, np.asarray(joints, dtype=float))
    if residual > 0.020:
        return []
    box_world = scene.data.xpos[scene._body("box")].copy()
    box_pixel = scene.project(np.array([box_world]), name="front", size=SIZE)[0]
    first_path = images / f"seed-{seed:04d}-a.jpg"
    first.save(first_path, quality=90)
    first_rel = f"{mount}/images/{first_path.name}"
    scene_text = scene_sentence(visible_props, box_pixel)
    target = object_name(target_prop)
    state = state_line(np.asarray(joints, dtype=float), float(grip),
                       float(joints[4]), "control: camera ready")
    rows = []

    # The bench and the lab ask with short verbs ("pick", "go", "touch", "push");
    # the earlier rows only taught "grab" and "hover over", so the model answered
    # pick on "go the ..." tasks. Both wordings are in the set now.
    for action, task, plan in (
        ("pick", f"pick the {target}", f"Pick the {target} and lift it clear."),
        ("pick", f"grab the {target}", f"Pick the {target} and lift it clear."),
        ("touch", f"touch the {target}", f"Move down and touch the {target}."),
        ("go", f"go the {target}", f"Move above the {target} and hover there."),
        ("go", f"hover over the {target}", f"Hover over the {target}."),
    ):
        rows.append({"seed": seed, "messages": [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
            user(first_rel, task, state),
            assistant(scene_text, plan, action, u=target_pixel[0], v=target_pixel[1]),
        ]})

    # The four push directions the bench uses, in the camera's own frame: right and
    # left along the picture's x axis, near toward the camera and far away from it.
    eye, rotation, _ = scene.camera_frame("front")
    right = rotation[:, 0].copy()
    right[2] = 0.0
    right /= np.linalg.norm(right)
    to_eye = eye - target_world
    to_eye[2] = 0.0
    to_eye /= np.linalg.norm(to_eye)
    vectors = {"left": -right, "right": right, "near": to_eye, "far": -to_eye}
    for direction, vector in vectors.items():
        toward_world = target_world + vector * 0.06
        toward = scene.project(np.array([toward_world]), name="front", size=SIZE)[0]
        if not (np.isfinite(toward).all()
                and 0 <= toward[0] < SIZE and 0 <= toward[1] < SIZE):
            continue
        rows.append({"seed": seed, "messages": [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
            user(first_rel, f"push the {target} {direction}", state),
            assistant(scene_text, f"Move behind the {target} and push it {direction}.",
                      "push", u=target_pixel[0], v=target_pixel[1], toward=toward),
        ]})

    # A jaw row: opening/closing and absolute wrist roll, no pixel.
    closed = bool(seed % 2)
    rotation_deg = float(np.rad2deg(joints[4])) + (30.0 if seed % 3 else -30.0)
    rotation_deg = float(np.clip(rotation_deg, -150.0, 150.0))
    jaw_plan = ("Close the jaws and rotate the wrist."
                if closed else "Open the jaws and rotate the wrist.")
    rows.append({"seed": seed, "messages": [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
        user(first_rel, "adjust the jaws", state),
        assistant(scene_text, jaw_plan, "jaw", closed=closed, rotation=rotation_deg),
    ]})

    # Pick then place, twice: two turns per episode and only the first one thinks.
    # The second episode runs from the same pristine scene, so its first frame is the
    # first frame again; only the held object above the box differs.
    LATER = ("continue with the plan", "keep going", "do the next step",
             "finish the plan")
    PUT = ("put the {} in the box", "place the {} in the box",
           "move the {} into the box")
    pristine = []
    for prop in shown:
        body = scene._body(props.name_of(prop["shape"], prop["colour"]))
        pristine.append((body, scene.data.mocap_pos[
            scene.model.body_mocapid[body]].copy()))

    def restore() -> None:
        for body, position in pristine:
            scene.data.mocap_pos[scene.model.body_mocapid[body]] = position
        scene.set_joints(np.asarray(joints, dtype=float), float(grip))
        mujoco.mj_forward(scene.model, scene.data)

    place_world = box_world + np.array([0.0, 0.0, 0.07])
    for number, (prop, _world, pixel) in enumerate(visible_props[:2]):
        restore()
        place_q, place_residual = solve_fixed(arm, place_world,
                                              np.asarray(q, dtype=float))
        place_pixel = scene.project(np.array([place_world]), name="front",
                                    size=SIZE)[0]
        if not (place_residual <= 0.020 and np.isfinite(place_pixel).all()
                and 0 <= place_pixel[0] < SIZE and 0 <= place_pixel[1] < SIZE):
            continue
        name = object_name(prop)
        task = PUT[(seed + number) % len(PUT)].format(name)
        head = [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
            user(first_rel, task, state),
            assistant(scene_text, f"Pick the {name} and place it in the box.",
                      "pick", u=pixel[0], v=pixel[1]),
        ]
        scene.set_joints(place_q, 1.0)
        body = scene._body(props.name_of(prop["shape"], prop["colour"]))
        scene.data.mocap_pos[scene.model.body_mocapid[body]] = place_world
        mujoco.mj_forward(scene.model, scene.data)
        second = Image.fromarray(scene.render(size=SIZE, axes=True))
        letter = "b" if number == 0 else "c"
        second_path = images / f"seed-{seed:04d}-{letter}.jpg"
        second.save(second_path, quality=90)
        held_state = state_line(np.asarray(place_q, dtype=float), 1.0,
                                float(place_q[4]),
                                f"holding the {name} above the box, jaws closed")
        head.append(user(f"{mount}/images/{second_path.name}",
                         LATER[(seed + number) % len(LATER)], held_state))
        head.append(assistant_plain("place", u=place_pixel[0], v=place_pixel[1]))
        rows.append({"seed": seed, "messages": head})

    # Compound episode: put A beside B, then push C. One plan in the first think,
    # JSON only on the later turns, a fresh frame after each step.
    if len(visible_props) >= 2:
        prop_a, _world_a, pixel_a = visible_props[0]
        prop_b, world_b, _pixel_b = visible_props[1]
        eye, rotation, _ = scene.camera_frame("front")
        right = rotation[:, 0].copy()
        right[2] = 0.0
        right /= np.linalg.norm(right)
        to_eye = eye - world_b
        to_eye[2] = 0.0
        to_eye /= np.linalg.norm(to_eye)
        vectors = {"left": -right, "right": right, "near": to_eye, "far": -to_eye}
        direction = ("left", "right", "near", "far")[seed % 4]
        place_point = None
        place_pixel = None
        for turn in range(4):
            candidate_dir = ("left", "right", "near", "far")[(seed + turn) % 4]
            # A narrow band of gaps taught one distance; a close "right next to" and a
            # far "across from" are both asked for, so the model sees the range.
            for offset in (0.05, 0.07, 0.09, 0.12, 0.16):
                candidate = np.asarray(world_b, dtype=float).copy()
                candidate[:2] += vectors[candidate_dir][:2] * offset
                candidate[2] = 0.019
                pixel = scene.project(np.array([candidate]), name="front", size=SIZE)[0]
                if not (np.isfinite(pixel).all() and 0 <= pixel[0] < SIZE
                        and 0 <= pixel[1] < SIZE):
                    continue
                if float(np.linalg.norm(candidate[:2] - box_world[:2])) <= 0.10:
                    continue
                place_point, place_pixel, direction = candidate, pixel, candidate_dir
                break
            if place_point is not None:
                break
        if place_point is not None:
            restore()
            place_q, place_residual = solve_fixed(arm, place_point,
                                                  np.asarray(q, dtype=float))
            if place_residual <= 0.020:
                name_a = object_name(prop_a)
                name_b = object_name(prop_b)
                third = visible_props[2] if len(visible_props) > 2 else None
                # "near of the prism" is not English: near and far take their own phrasing.
                relation = {"left": f"left of the {name_b}", "right": f"right of the {name_b}",
                            "near": f"near the {name_b}",
                            "far": f"far from the {name_b}"}[direction]
                wording = ("put the {a} {d}", "place the {a} {d}", "move the {a} {d}",
                           "set the {a} {d}")
                task = wording[seed % len(wording)].format(a=name_a, d=relation)
                plan = (f"Pick the {name_a}, carry it {relation}, "
                        f"lower it, and release it.")
                if third is not None:
                    task += f", then push the {object_name(third[0])} near the box"
                    plan += f" Then push the {object_name(third[0])} near the box."
                head = [
                    {"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
                    user(first_rel, task, state),
                    assistant(scene_text, plan, "pick", u=pixel_a[0], v=pixel_a[1]),
                ]
                scene.set_joints(place_q, 1.0)
                body_a = scene._body(props.name_of(prop_a["shape"], prop_a["colour"]))
                held = place_point + np.array([0.0, 0.0, 0.07])
                scene.data.mocap_pos[scene.model.body_mocapid[body_a]] = held
                mujoco.mj_forward(scene.model, scene.data)
                shot = Image.fromarray(scene.render(size=SIZE, axes=True))
                shot_path = images / f"seed-{seed:04d}-d.jpg"
                shot.save(shot_path, quality=90)
                held_state = state_line(np.asarray(place_q, dtype=float), 1.0,
                                        float(place_q[4]),
                                        f"holding the {name_a} above the bench "
                                        f"{direction} of the {name_b}, jaws closed")
                head.append(user(f"{mount}/images/{shot_path.name}",
                                 LATER[(seed + 2) % len(LATER)], held_state))
                head.append(assistant_plain("place", u=place_pixel[0], v=place_pixel[1]))
                if third is not None:
                    prop_c, world_c, pixel_c = third
                    push_dir = ("left", "right", "near", "far")[(seed + 1) % 4]
                    toward_world = np.asarray(world_c, dtype=float) + vectors[push_dir] * 0.06
                    toward = scene.project(np.array([toward_world]), name="front",
                                           size=SIZE)[0]
                    if (np.isfinite(toward).all() and 0 <= toward[0] < SIZE
                            and 0 <= toward[1] < SIZE):
                        scene.data.mocap_pos[scene.model.body_mocapid[body_a]] = place_point
                        mujoco.mj_forward(scene.model, scene.data)
                        shot = Image.fromarray(scene.render(size=SIZE, axes=True))
                        shot_path = images / f"seed-{seed:04d}-e.jpg"
                        shot.save(shot_path, quality=90)
                        push_state = state_line(np.asarray(place_q, dtype=float), 1.0,
                                                float(place_q[4]),
                                                f"the {name_a} is on the bench "
                                                f"{direction} of the {name_b}, jaws open")
                        head.append(user(f"{mount}/images/{shot_path.name}",
                                         LATER[(seed + 3) % len(LATER)], push_state))
                        head.append(assistant_plain("push", u=pixel_c[0], v=pixel_c[1],
                                                    toward=toward))
                rows.append({"seed": seed, "messages": head})

    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args()
    out = Path(args.out)
    images = out / "images"
    images.mkdir(parents=True, exist_ok=True)
    train, val = [], []
    seed = TRAIN_SEED
    while len(train) < TRAIN_ROWS:
        train += rows_for_scene(seed, images, "/data")
        seed += 1
    seed = VAL_SEED
    while len(val) < VAL_ROWS:
        val += rows_for_scene(seed, images, "/data")
        seed += 1
    train, val = train[:TRAIN_ROWS], val[:VAL_ROWS]
    for name, part in (("train", train), ("validation", val)):
        (out / f"{name}.jsonl").write_text(
            "\n".join(json.dumps(row) for row in part) + "\n")
        halo = out / "halo"
        halo.mkdir(exist_ok=True)
        (halo / f"{name}.jsonl").write_text(
            "\n".join(json.dumps({"messages": row["messages"]}) for row in part) + "\n")
    (out / "README.md").write_text(card(len(train), len(val)))
    print(f"{len(train)} train + {len(val)} validation = {len(train) + len(val)} rows")


def card(train: int, validation: int) -> str:
    return f"""---
license: apache-2.0
task_categories:
- image-text-to-text
language:
- en
tags:
- robotics
- so-101
- pointing
- contract
- white-circle-halo-competition
pretty_name: Pointing Contract Thinking
---

# Pointing Contract Thinking

The first {train + validation} rows of the thinking contract set: {train} train and
{validation} validation conversations, split by scene seed.

Each row is one 640 by 640 MuJoCo tabletop scene with varied cubes, slabs, prisms,
cylinders, six colours and three sizes. The assistant starts the first decision with a
prose scene description and a plan, then writes one JSON action:

```text
[THINK]
scene: I see a large red cube left of the box and a small blue cylinder right of it.
plan: Pick the red cube and place it in the box.
[/THINK]
{{"action":"pick","object":[u,v]}}
```

The think block contains no pixels, distances or joint angles, and appears only on the
first decision. Later turns answer with the JSON alone. Pick→place episodes have two
turns; the second one continues the plan.

Actions: `pick`, `place`, `touch`, `go`, `push`, `jaw`.

Instructions cover both the bench wording (`pick the ...`, `go the ...`, `touch the ...`,
`push the ... left/right/near/far`) and the older wording (`grab`, `hover over`), so the
model does not bind an action to a single verb. Push rows are about a third of the set.

The aim point is the fixed, non-moving jaw tip. Rows are kept only when that tip can
reach the target.
"""


if __name__ == "__main__":
    main()
