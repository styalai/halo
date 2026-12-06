"""Build visual-pointing v2: more scenes, prompt variants and precise object features.

Each object contributes a centre row and one precise feature row: top tip for a prism,
closest corner for a cube or slab, top centre for a cube or cylinder, closest top rim
point for a cylinder. The target is the exact simulator projection.

Two options place the scenes a real bench shows: `--close-share` puts props closer
together than the bench gap, and `--over-share` lets the jaws sit over a prop.

    ./.venv/bin/python tools/build_visual_pointing_v2.py --scenes 600 --split 480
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
from tools.answer_formats import FORMATS, answer, format_for, system_prompt, variant_for
from tools.make_descriptions import jaws3_of, place, projection_ok, sample_pose
from tools.make_pointing_dataset import SIZE, visible

OUT = Path(__file__).resolve().parents[1] / "data" / "visual-pointing-v2"


def prompt_for(system: str, instruction: str) -> str:
    return system + "\n\n[image 640x640]\nTask: " + instruction


def visible_near(image: Image.Image, pixel, colour: str, radius: int = 4) -> bool:
    u, v = int(round(pixel[0])), int(round(pixel[1]))
    if not (radius <= u < SIZE - radius and radius <= v < SIZE - radius):
        return False
    patch = np.asarray(image.crop((u - radius, v - radius, u + radius + 1,
                                   v + radius + 1)), dtype=float)
    wanted = np.asarray(props.COLOURS[colour][:3], dtype=float) * 255.0
    return bool((np.linalg.norm(patch - wanted, axis=2) < 135.0).sum() >= 3)


def features_for(shape: str, scale: float, body_pos, scene: Scene):
    """(feature name, world point) for the centre and one precise feature."""
    hx, hy, hz = props.scaled_extent(shape, scale)
    pos = np.asarray(body_pos, dtype=float)
    eye = scene.camera_frame("front")[0]
    if shape in ("cube", "slab"):
        corners = np.array([pos + np.array([sx * hx, sy * hy, sz * hz])
                            for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
        closest = corners[int(np.argmin(np.linalg.norm(corners - eye, axis=1)))]
        return [("centre", pos), ("top centre", pos + np.array([0.0, 0.0, hz])),
                ("closest corner", closest)]
    if shape == "prism":
        vertices = np.array([[0.0, 0.017, -0.008], [-0.014722, -0.0085, -0.008],
                             [0.014722, -0.0085, -0.008], [0.0, 0.017, 0.008],
                             [-0.014722, -0.0085, 0.008], [0.014722, -0.0085, 0.008]])
        vertices = pos + scale * vertices
        closest = vertices[int(np.argmin(np.linalg.norm(vertices - eye, axis=1)))]
        top = pos + scale * np.array([0.0, 0.017, 0.008])
        return [("centre", pos), ("top tip", top), ("closest corner", closest)]
    radius = props.EXTENT["cylinder"][0] * scale
    half = props.EXTENT["cylinder"][2] * scale
    angles = np.linspace(0.0, 2.0 * np.pi, 24, endpoint=False)
    rim = np.array([pos + [radius * np.cos(a), radius * np.sin(a), half] for a in angles])
    closest = rim[int(np.argmin(np.linalg.norm(rim - eye, axis=1)))]
    return [("centre", pos), ("top centre", pos + np.array([0.0, 0.0, half])),
            ("closest rim point", closest)]


def phrase(feature: str, shape: str, colour: str, size: str, rng) -> str:
    target = f"{size} {colour} {shape}"
    if feature == "centre":
        forms = (f"point to the centre of the {target}",
                 f"where is the centre of the {target}?",
                 f"put the jaw tip on the centre of the {target}")
    else:
        forms = (f"point to the {feature} of the {target}",
                 f"where is the {feature} of the {target}?",
                 f"put the jaw tip on the {feature} of the {target}",
                 f"find the {feature} of the {target}")
    return forms[int(rng.integers(len(forms)))]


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
pretty_name: Visual Pointing v2
---

# Visual Pointing v2

Synthetic 640 by 640 MuJoCo renders of a SO-101 arm and tabletop objects. Each row asks
for the exact pixel where the jaw tip should go.

This dataset is for the White Circle Halo Competition.

## Splits

- `train.jsonl`: {train} rows
- `validation.jsonl`: {validation} rows
- {scenes} scenes, split by scene seed.

## Targets

Every object contributes a centre row and a precise feature row:

- top tip of a prism
- closest corner of a cube or slab
- top centre of a cube or cylinder
- closest point on a cylinder's top rim

The label is the simulator projection of that 3D point. `point` is the integer target;
`point_exact` is the unrounded projection kept for evaluation.

## Prompt variants

Rows carry one of three `system` prompts. All ask for the exact input-image pixel of the
jaw tip.

## Answer shapes

Rows also vary the answer shape, so the model does not tie the point to one key name.
Every shape carries the same two integers:

```json
{{"point": [u, v]}}
{{"pixel": [u, v]}}
{{"target": [u, v]}}
{{"object": [u, v]}}
{{"u": 431, "v": 319}}
{{"col": 431, "row": 319}}
```

`answer_key` names the shape and `answer_style` is `list` or `pair`. The `prompt` field is
the exact system-plus-user text, and it states the shape it expects.

## Limits

Synthetic images only. Four shapes, six colours, three sizes. No real camera noise,
motion blur, heavy occlusion or arbitrary objects.
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenes", type=int, default=600)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--split", type=int, default=480)
    parser.add_argument("--out", default=str(OUT))
    parser.add_argument("--close-share", type=float, default=0.0,
                        help="share of scenes whose props sit closer than the bench gap")
    parser.add_argument("--spacing", type=float, default=0.045,
                        help="prop gap in those close scenes, in metres")
    parser.add_argument("--over-share", type=float, default=0.0,
                        help="share of scenes whose jaws may sit over a prop")
    parser.add_argument("--clear", type=float, default=0.04,
                        help="jaw-to-prop distance allowed in those scenes, in metres")
    parser.add_argument("--keep-edge", type=float, default=0.0,
                        help="keep only rows whose target is this close to a border, in px")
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
        close = rng.random() < args.close_share
        shown, _box = place(scene, rng, 4,
                            spacing=args.spacing if close else None)
        over = rng.random() < args.over_share
        for _ in range(8):
            joints, grip = sample_pose(
                arm, rng, avoid=[(prop["x"], prop["y"]) for prop in shown],
                clear=args.clear if over else 0.11)
            scene.set_joints(joints, grip)
            scene.control(0.5)
            if over or projection_ok(scene, shown, jaws3_of(scene, arm), size=SIZE):
                break
        mujoco.mj_forward(scene.model, scene.data)
        image = Image.fromarray(scene.render(size=SIZE, axes=True))
        found = []
        for prop in shown:
            body = scene._body(props.name_of(prop["shape"], prop["colour"]))
            centre = scene.data.mocap_pos[scene.model.body_mocapid[body]].copy()
            for feature, point in features_for(prop["shape"], prop["scale"], centre, scene):
                exact = scene.project(np.array([point]), name="front", size=SIZE)[0]
                if visible_near(image, exact, prop["colour"]):
                    found.append((prop, feature, exact))
        if args.keep_edge:
            found = [item for item in found
                     if min(item[2][0], SIZE - item[2][0],
                            item[2][1], SIZE - item[2][1]) <= args.keep_edge]
        if not found:
            continue
        path = images / f"seed-{seed:04d}.png"
        image.save(path)
        split = "train" if seed < args.split else "validation"
        for prop, feature, exact in found:
            point = [int(round(exact[0])), int(round(exact[1]))]
            text = phrase(feature, prop["shape"], prop["colour"], prop["size"], rng)
            fmt = format_for(len(rows))
            variant = variant_for(len(rows))
            system = system_prompt(fmt, variant)
            rows.append({
                "seed": seed, "split": split, "image": str(path.relative_to(out)),
                "instruction": text, "system": system,
                "system_variant": variant,
                "prompt": prompt_for(system, text),
                "shape": prop["shape"], "colour": prop["colour"],
                "size": prop["size"], "feature": feature,
                "point": point,
                "point_exact": [round(float(exact[0]), 2), round(float(exact[1]), 2)],
                "answer_key": fmt["answer_key"],
                "answer_style": fmt["answer_style"],
                "target": answer(fmt, point),
            })
        if (index + 1) % 50 == 0:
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
