"""Build the full image-only pointing dataset and its Hugging Face card.

One image per scene, one row per visible object. Labels come from the MuJoCo projection
of the object centre, so they are exact and need no detector.

    ./.venv/bin/python tools/build_visual_pointing.py --scenes 300 --split 240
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
from robot.model import arm_state
from tools.make_descriptions import jaws3_of, place, projection_ok, sample_pose
from tools.make_pointing_dataset import SIZE, instruction, prompt_for, visible

OUT = Path(__file__).resolve().parents[1] / "data" / "visual-pointing"


def card(train: int, validation: int, scenes: int) -> str:
    return f"""---
license: apache-2.0
task_categories:
- other
language:
- en
tags:
- robotics
- pointing
- vision-language
- white-circle-halo-competition
pretty_name: Visual Pointing
---

# Visual Pointing

Synthetic 640 by 640 MuJoCo renders of a SO-101 arm and small tabletop objects. Each row
asks where one named object is. The answer is the exact integer pixel of its centre.

This dataset is for the White Circle Halo Competition.

## Splits

- `train.jsonl`: {train} rows
- `validation.jsonl`: {validation} rows
- {scenes} rendered scenes, split by scene seed so no scene appears in both splits.

## Objects

- cube
- slab (rectangle)
- prism
- cylinder

Six colours: red, green, blue, yellow, orange, purple.
Three sizes: small, medium, large.

## Row format

```json
{{
 "seed": 12,
 "image": "images/seed-0012.png",
 "instruction": "point to the large red cylinder",
 "prompt": "You are the pointing module ...\\nTask: point to the large red cylinder",
 "shape": "cylinder",
 "colour": "red",
 "size": "large",
 "point": [431, 319],
 "point_exact": [431.2, 318.7],
 "target": "{{\\"point\\":[431,319]}}"
}}
```

`point` is the training target: two integers in `0..639`. `point_exact` is the unrounded
simulator projection, kept only for measuring subpixel error. `prompt` is the exact
system-plus-user text; the image is the 640 by 640 RGB input.

The model should answer with exactly one JSON object:

```json
{{"point": [431, 319]}}
```

No action, joint angle, distance or trajectory is part of the answer.

## Labels

The label is the projection of the object body centre through the fixed front camera.
Rows are kept only when the rendered pixel at that projection matches the object colour,
which removes occluded objects. The arm pose, camera jitter and arm tint vary by scene.

## Limits

These are simulator images, not photographs. The set covers the four prop shapes and the
six colours above; it does not cover arbitrary objects, real camera noise, motion blur or
heavy occlusion.
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenes", type=int, default=300)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--split", type=int, default=240,
                        help="seeds at or above this go to validation")
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args()
    out = Path(args.out)
    images = out / "images"
    images.mkdir(parents=True, exist_ok=True)
    arm = arm_state()
    rows = []
    for index in range(args.scenes):
        seed = args.start + index
        rng = np.random.default_rng(seed)
        scene = Scene(seed=seed, varied=True)
        scene.reset(seed)
        scene.jitter_view(rng)
        props.recolour_arm(scene, rng)
        shown, _box = place(scene, rng, 4)
        for _ in range(6):
            joints, grip = sample_pose(
                arm, rng, avoid=[(prop["x"], prop["y"]) for prop in shown])
            scene.set_joints(joints, grip)
            scene.control(0.5)
            if projection_ok(scene, shown, jaws3_of(scene, arm), size=SIZE):
                break
        mujoco.mj_forward(scene.model, scene.data)
        image = Image.fromarray(scene.render(size=SIZE, axes=True))
        found = []
        for prop in shown:
            body = scene._body(props.name_of(prop["shape"], prop["colour"]))
            centre = scene.data.mocap_pos[scene.model.body_mocapid[body]].copy()
            exact = scene.project(np.array([centre]), name="front", size=SIZE)[0]
            if visible(image, exact, prop["colour"]):
                found.append((prop, exact))
        if not found:
            continue
        path = images / f"seed-{seed:04d}.png"
        image.save(path)
        split = "train" if seed < args.split else "validation"
        for prop, exact in found:
            point = [int(round(exact[0])), int(round(exact[1]))]
            text = instruction(rng, prop["shape"], prop["colour"], prop["size"])
            rows.append({
                "seed": seed,
                "split": split,
                "image": str(path.relative_to(out)),
                "instruction": text,
                "prompt": prompt_for(text),
                "shape": prop["shape"],
                "colour": prop["colour"],
                "size": prop["size"],
                "point": point,
                "point_exact": [round(float(exact[0]), 2), round(float(exact[1]), 2)],
                "target": json.dumps({"point": point}, separators=(",", ":")),
            })
        if (index + 1) % 25 == 0:
            print(f"{index + 1}/{args.scenes} scenes, {len(rows)} rows", flush=True)

    for split, name in (("train", "train.jsonl"), ("validation", "validation.jsonl")):
        part = [row for row in rows if row["split"] == split]
        (out / name).write_text("\n".join(json.dumps(row) for row in part) + "\n")
    (out / "all.jsonl").write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    train = sum(row["split"] == "train" for row in rows)
    validation = len(rows) - train
    (out / "README.md").write_text(card(train, validation, args.scenes))
    print(f"{len(rows)} rows: {train} train, {validation} validation", flush=True)


if __name__ == "__main__":
    main()
