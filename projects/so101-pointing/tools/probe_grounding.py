"""Ask the same cube under different information conditions and measure pixel error.

The goal is to find what the model needs before training. Conditions range from the raw
frame to labelled rulers, an 8 by 8 grid, an oracle cell hint, a previous red cross and an
oracle zoom crop. Oracle conditions are diagnostic only; they are not deployable.

    ./.venv/bin/python tools/probe_grounding.py --colors green red --conditions all
"""

from __future__ import annotations

import argparse
import json
import sys
from io import BytesIO
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from PIL import Image, ImageDraw

from tools.calib_lab import Lab
from vla.policy import VlmPolicy
from vla.primitives import SYSTEM, parse_primitive, state_line

SIZE = 640
COLOURS = ("red", "green", "blue", "yellow")
CONDITIONS = ("plain", "state", "rulers", "grid8", "cell_hint", "cross", "crop")


def cell_name(pixel) -> str:
    col = min(7, max(0, int(pixel[0] // 80)))
    row = min(7, max(0, int(pixel[1] // 80)))
    return f"{'ABCDEFGH'[col]}{row + 1}"


def draw_grid(image: Image.Image, cells: bool = True) -> Image.Image:
    out = image.copy()
    draw = ImageDraw.Draw(out)
    for index in range(9):
        value = min(SIZE - 1, index * 80)
        draw.line((value, 0, value, SIZE - 1), fill=(255, 255, 255), width=1)
        draw.line((0, value, SIZE - 1, value), fill=(255, 255, 255), width=1)
    if cells:
        for col in range(8):
            for row in range(8):
                draw.text((col * 80 + 3, row * 80 + 2),
                          f"{'ABCDEFGH'[col]}{row + 1}", fill=(255, 255, 0))
    return out


def draw_cross(image: Image.Image, pixel=(320, 320)) -> Image.Image:
    out = image.copy()
    draw = ImageDraw.Draw(out)
    u, v = pixel
    draw.ellipse((u - 14, v - 14, u + 14, v + 14), outline=(255, 45, 85), width=4)
    draw.line((u - 10, v, u + 10, v), fill=(255, 45, 85), width=3)
    draw.line((u, v - 10, u, v + 10), fill=(255, 45, 85), width=3)
    return out


def conversation(system: str, task: str, text: str = "") -> list[dict]:
    return [
        {"role": "system", "content": [{"type": "text", "text": system}]},
        {"role": "user", "content": [
            {"type": "image"},
            {"type": "text", "text": (text + "\n" if text else "") + f"Task: {task}"},
        ]},
    ]


def run_condition(policy, condition, image, lab, colour):
    task = f"touch the {colour} cube"
    cube = np.asarray(lab.scene.state().cubes[f"{colour}_cube"], dtype=float)
    state = state_line(lab.scene.joints()[:5], lab.measured_grip(),
                       float(lab.scene.joints()[4]), lab.message)
    system = SYSTEM
    text = ""
    mapper = None
    shown = image
    if condition == "plain":
        pass
    elif condition == "state":
        text = state
    elif condition == "rulers":
        shown = draw_grid(image, cells=False)
        system = SYSTEM + ("\nThe image has white rulers every 80 pixels. Use them to give "
                           "the exact pixel in the original 640 by 640 picture.")
    elif condition == "grid8":
        shown = draw_grid(image, cells=True)
        system = SYSTEM + ("\nThe image has an 8 by 8 grid with cell labels. Use the grid "
                           "to give the exact pixel in the original 640 by 640 picture.")
    elif condition == "cell_hint":
        shown = draw_grid(image, cells=True)
        text = f"The {colour} cube is in cell {cell_name(cube)}."
    elif condition == "cross":
        shown = draw_cross(image)
        text = "The red cross is your previous point. Correct it onto the cube."
    elif condition == "crop":
        x0 = int(np.clip(cube[0] - 100, 0, SIZE - 200))
        y0 = int(np.clip(cube[1] - 100, 0, SIZE - 200))
        shown = image.crop((x0, y0, x0 + 200, y0 + 200)).resize((SIZE, SIZE),
                                                                Image.Resampling.LANCZOS)
        system = SYSTEM + (f"\nThis is a 200 by 200 crop from the original picture at "
                           f"({x0}, {y0}), enlarged to 640. Return the object pixel in "
                           f"crop coordinates, from 0 to 199.")
        mapper = (x0, y0)
    answer = policy([shown], conversation(system, task, text), max_new_tokens=192)
    parsed = parse_primitive(answer)
    if not parsed.usable:
        return None, answer, parsed.error
    u, v = parsed.primitive.object
    if mapper is not None:
        u += mapper[0]
        v += mapper[1]
    return (u, v), answer, None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--colors", nargs="+", default=["green", "red"])
    parser.add_argument("--conditions", nargs="+", default=list(CONDITIONS))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--model", default="mistralai/Ministral-3-3B-Reasoning-2512")
    parser.add_argument("--out", default="data/grounding-probe.json")
    args = parser.parse_args()
    lab = Lab(args.seed, persist=True)
    if not lab.load():
        raise SystemExit("this probe needs a saved camera in data/camera.json")
    lab.render()
    image = Image.open(BytesIO(lab.frame)).convert("RGB")
    policy = VlmPolicy(args.model, max_new_tokens=192, dtype="bfloat16")
    processor = getattr(policy.processor, "image_processor", None)
    if processor is not None and hasattr(processor, "size"):
        processor.size = {"longest_edge": SIZE}
    rows = []
    for colour in args.colors:
        cube = np.asarray(lab.scene.state().cubes[f"{colour}_cube"], dtype=float)
        print(f"\n{colour} cube at pixel "
              f"{lab.scene.project(np.array([cube]), name='front', size=SIZE)[0]}", flush=True)
        for condition in args.conditions:
            pixel, answer, error = run_condition(policy, condition, image, lab, colour)
            if pixel is None:
                print(f"  {condition:10} invalid: {error}", flush=True)
                rows.append({"colour": colour, "condition": condition,
                             "error": error, "answer": answer})
                continue
            point = lab.bench_point(*pixel)
            distance = (float(np.linalg.norm(point - cube)) * 1000
                        if point is not None else float("inf"))
            print(f"  {condition:10} pixel [{pixel[0]:.0f}, {pixel[1]:.0f}]  "
                  f"{distance:.0f} mm", flush=True)
            rows.append({"colour": colour, "condition": condition,
                         "pixel": [pixel[0], pixel[1]], "mm": distance,
                         "answer": answer})
    Path(args.out).write_text(json.dumps(rows, indent=1) + "\n")
    print(f"\nwrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
