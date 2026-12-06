"""Build a small contract SFT set: the model's own {"action", "object"} answer.

Each row is the exact conversation the lab sends: the contract system prompt, one image
per decision, the measured state line, and one JSON action. Multi-turn rows carry a
second decision after the first action has run, from a freshly rendered frame.

    ./.venv/bin/python tools/build_contract_sft.py --scenes 40 --start 5000
    open data/contract-sft/index.html
"""

from __future__ import annotations

import argparse
import html
import io
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from robot.model import arm_state
from tools import calib_lab
from PIL import Image

from mj import props
from tools.make_descriptions import sample_pose
from vla.primitives import SYSTEM, state_line

OUT = Path(__file__).resolve().parents[1] / "data" / "contract-sft"
SIZE = 640
STEPS = 2400                      # simulated steps to settle one action
DIRECTIONS = ("left", "right", "near", "far")
PUSH_METRES = 0.06


def settle(lab) -> None:
    for _ in range(STEPS):
        lab.step(1.0 / 240.0)
        if lab.settled(0.02) and not lab.queue and not lab.close_then:
            return


def act(lab, action: str, u: int, v: int, toward=None) -> None:
    lab.request({"primitive": {"action": action, "object": [int(u), int(v)],
                               **({"toward": [int(toward[0]), int(toward[1])]}
                                  if toward else {})}})
    lab.drain()
    settle(lab)
    lab.settle()
    lab.render()


def visible(image: Image.Image, pixel, colour: str, radius: int = 5) -> bool:
    """The cube is actually its colour where the label says it is."""
    u, v = int(round(pixel[0])), int(round(pixel[1]))
    if not (radius <= u < SIZE - radius and radius <= v < SIZE - radius):
        return False
    patch = np.asarray(image.crop((u - radius, v - radius, u + radius + 1,
                                   v + radius + 1)), dtype=float)
    wanted = np.asarray(props.COLOURS[colour][:3], dtype=float) * 255.0
    return bool((np.linalg.norm(patch - wanted, axis=2) < 120.0).sum() >= 4)


def state_of(lab) -> str:
    return state_line(np.asarray(lab.q[:5], dtype=float), lab.measured_grip(),
                      float(lab.q[4]), str(lab.message))


def answer(action: str, u: int, v: int, toward=None) -> str:
    body = {"action": action, "object": [int(round(u)), int(round(v))]}
    if toward is not None:
        body["toward"] = [int(round(toward[0])), int(round(toward[1]))]
    return json.dumps(body, separators=(",", ":"))


def push_destination(lab, centre, direction: str):
    """Six centimetres along a direction read from the camera, not from the bench frame.

    Left and right are what the picture calls left and right: the camera's own right
    axis, flattened onto the table. Near is toward the camera, far is away from it.
    """
    eye, rotation, _ = lab.scene.camera_frame("front")
    right = rotation[:, 0].copy()
    right[2] = 0.0
    right /= np.linalg.norm(right)
    to_eye = eye - np.asarray(centre, dtype=float)      # from the cube to the camera
    to_eye[2] = 0.0
    to_eye /= np.linalg.norm(to_eye)
    vector = {"right": right, "left": -right,
              "near": to_eye, "far": -to_eye}[direction]
    point = np.asarray(centre, dtype=float) + vector * PUSH_METRES
    box = lab.scene.data.xpos[lab.scene._body("box")].copy()
    if np.linalg.norm((point - box)[:2]) < 0.11:      # a destination inside the box is unreachable
        return None
    pixel = lab.scene.project(np.array([point]), name="front", size=SIZE)[0]
    if not np.isfinite(pixel).all():
        return None
    if not (0 <= pixel[0] < SIZE and 0 <= pixel[1] < SIZE):
        return None
    return [float(pixel[0]), float(pixel[1])]


def row(seed: int, messages: list[dict]) -> dict:
    return {"seed": seed, "messages": messages}


def data_uri(path: Path) -> str:
    """A self-contained image: Halo decodes a data URI with no path to resolve."""
    import base64

    return "data:image/jpeg;base64," + base64.b64encode(path.read_bytes()).decode()


def user_turn(image: str, text: str) -> dict:
    return {"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": text}]}


def assistant_turn(text: str) -> dict:
    return {"role": "assistant", "content": [{"type": "text", "text": text}]}


def single(seed, lab, image, cubes, colour, centre, out_dir) -> list[dict]:
    u, v = cubes[colour]
    rows = []
    for action, phrase in (("pick", "grab"), ("touch", "touch"), ("go", "hover over")):
        task = f"{phrase} the {colour} cube"
        rows.append(row(seed, [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
            user_turn(image, f"Task: {task}\n{state_of(lab)}"),
            assistant_turn(answer(action, u, v)),
        ]))
    # Two push directions per scene, so push stays at 40% of the rows while every
    # direction still appears across the set.
    directions = ("left", "right") if seed % 2 == 0 else ("near", "far")
    for direction in directions:
        toward = push_destination(lab, centre[colour], direction)
        if toward is None or np.hypot(toward[0] - u, toward[1] - v) < 40:
            continue
        task = f"push the {colour} cube {direction}"
        rows.append(row(seed, [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
            user_turn(image, f"Task: {task}\n{state_of(lab)}"),
            assistant_turn(answer("push", u, v, toward)),
        ]))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenes", type=int, default=40)
    parser.add_argument("--start", type=int, default=5000)
    parser.add_argument("--split", type=int, default=5032)
    parser.add_argument("--multi-share", type=float, default=0.35)
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args()
    out = Path(args.out)
    images = out / "images"
    images.mkdir(parents=True, exist_ok=True)
    rows = []
    for index in range(args.scenes):
        seed = args.start + index
        lab = calib_lab.Lab(seed, persist=True)
        if not lab.load():
            print(f"seed {seed}: no saved camera, skipped", flush=True)
            continue
        lab.show_props()
        lab.settle()
        # A different pose in every scene, spread across the bench and up the height
        # range, so the frames cover the space the arm works in. One fixed pose teaches
        # "the arm is always here", which is the shortcut the pointing sets avoid.
        arm = arm_state()
        spots = [(float(p[0]), float(p[1]))
                 for p in lab.scene.state().cubes.values()]
        joints, grip = sample_pose(arm, np.random.default_rng(seed + 7),
                                   avoid=spots, spread=1.4)
        lab.place(joints, grip)
        lab.settle()
        lab.render()
        first = images / f"seed-{seed:04d}-a.jpg"
        first.write_bytes(lab.frame if lab.frame else b"")
        if not lab.frame:
            continue
        frame = Image.open(io.BytesIO(lab.frame)).convert("RGB")
        cubes = {colour: pixel for colour, pixel in lab.cube_pixels().items()
                 if visible(frame, pixel, colour)}
        if len(cubes) < 3:
            continue
        centres = {}
        for colour in cubes:
            body = lab.scene._body(f"{colour}_cube")
            centres[colour] = lab.scene.data.xpos[body].copy()
        relative = data_uri(first)
        colours = list(cubes)
        for colour in colours:
            rows += single(seed, lab, relative, cubes, colour, centres, out)

        # a two-action row: run the first pick, render the frame the second turn sees
        if np.random.default_rng(seed).random() < args.multi_share and len(colours) >= 2:
            first_colour, second_colour = colours[0], colours[1]
            u1, v1 = cubes[first_colour]
            plan = f"grab the {first_colour} cube, then the {second_colour} cube"
            head = [
                {"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
                user_turn(relative, f"Task: {plan}\n{state_of(lab)}"),
                assistant_turn(answer("pick", u1, v1)),
            ]
            act(lab, "pick", u1, v1)
            second = images / f"seed-{seed:04d}-b.jpg"
            second.write_bytes(lab.frame)
            cubes_after = lab.cube_pixels()
            if second_colour not in cubes_after:
                continue
            u2, v2 = cubes_after[second_colour]
            head.append(user_turn(data_uri(second),
                                  f"{lab.message}\nTask: continue\n{state_of(lab)}"))
            head.append(assistant_turn(answer("pick", u2, v2)))
            rows.append(row(seed, head))
        if (index + 1) % 5 == 0:
            print(f"{index + 1}/{args.scenes} scenes, {len(rows)} rows", flush=True)

    train = [{k: v for k, v in item.items() if k != "seed"}
             for item in rows if item["seed"] < args.split]
    validation = [{k: v for k, v in item.items() if k != "seed"}
                  for item in rows if item["seed"] >= args.split]
    for name, part in (("train", train), ("validation", validation)):
        (out / f"{name}.jsonl").write_text(
            "\n".join(json.dumps(item) for item in part) + "\n")
    (out / "README.md").write_text(card(len(train), len(validation), args.scenes))
    (out / "index.html").write_text(page(rows[:12], out))
    print(f"{len(rows)} rows: {len(train)} train, {len(validation)} validation", flush=True)


def card(train: int, validation: int, scenes: int) -> str:
    return f"""---
license: apache-2.0
task_categories:
- image-text-to-text
language:
- en
tags:
- robotics
- pointing
- white-circle-halo-competition
pretty_name: Pointing Contract SFT
---

# Pointing Contract SFT

Private working dataset for the White Circle Halo Competition.

Small set for the full primitive contract: one image, one instruction, one JSON action.
The system prompt and the state line are the exact ones the lab sends.

- `train.jsonl`: {train} rows
- `validation.jsonl`: {validation} rows
- {scenes} scenes, split by scene seed

Each row is `messages`, with images embedded as `{{"type": "image", "image": "<path>"}}`
parts. A single-action row has one user turn and one assistant turn. A two-action row has
a second user turn carrying the frame rendered after the first action ran, and a second
assistant answer.

The answer is one JSON object: `{{"action": "pick", "object": [u, v]}}`, with `toward`
added for a push. `object` is the projected cube centre, and `toward` is six centimetres
along the asked direction on the bench.
"""


def page(rows: list[dict], out: Path) -> str:
    cards = []
    for item in rows:
        messages = item["messages"]
        image = ""
        for part in messages[1]["content"]:
            if part.get("type") == "image":
                image = part["image"]
        turns = "".join(
            f'<div class="turn {message["role"]}">'
            + " ".join(part.get("text", "") for part in message["content"]
                       if part.get("type") == "text")
            + "</div>" for message in messages[2:])
        task = " ".join(part.get("text", "") for part in messages[1]["content"]
                        if part.get("type") == "text")
        cards.append(f"""
<article>
  <img src="{html.escape(image)}" alt="">
  <div class="body">
    <div class="task">{html.escape(task.splitlines()[0])}</div>
    <div class="state">{html.escape(" · ".join(task.splitlines()[1:]))}</div>
    {turns}
  </div>
</article>""")
    return f"""<!doctype html>
<meta charset="utf-8">
<title>contract sft samples</title>
<style>
 body {{ margin:0; background:#0d0f14; color:#d8dee9; font:13px/1.5 system-ui,sans-serif; }}
 header {{ padding:20px 24px; border-bottom:1px solid #232838; }}
 h1 {{ margin:0 0 4px; font-size:19px; }}
 header p {{ color:#9aa3b8; margin:3px 0; }}
 main {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(320px,1fr)); gap:16px;
   padding:18px 24px 40px; }}
 article {{ background:#151a22; border:1px solid #232a35; border-radius:10px; overflow:hidden; }}
 img {{ display:block; width:100%; height:auto; }}
 .body {{ padding:10px 12px 14px; }}
 .task {{ font-weight:600; margin-bottom:4px; }}
 .state {{ color:#7d869a; font-size:11px; margin-bottom:8px; }}
 .turn {{ border-left:2px solid #2a3140; padding-left:8px; margin:6px 0; font-size:12px; }}
 .turn.assistant {{ color:#ffd400; font-family:ui-monospace,monospace; }}
</style>
<header>
  <h1>contract sft samples</h1>
  <p>image, instruction, and the JSON action the row teaches. two-turn rows show the
     frame rendered after the first action.</p>
</header>
<main>{''.join(cards)}</main>
"""


if __name__ == "__main__":
    main()
