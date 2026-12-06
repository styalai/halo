"""Render simulator frames with exact cube pixels for supervised pointing.

Each row holds one image, one instruction and the precise pixel of the named cube. The
simulator projection is the label; no human click and no detector is involved. Scenes are
split by seed so training and evaluation never share a scene.

    ./.venv/bin/python tools/make_primitive_dataset.py --scenes 40
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from PIL import Image

from mj.props import COLOURS
from tools.calib_lab import Lab

OUT = Path(__file__).resolve().parents[1] / "data" / "primitive-sft"
SIZE = 640


def visible(image: Image.Image, pixel, colour: str) -> bool:
    u, v = int(round(pixel[0])), int(round(pixel[1]))
    if not (8 <= u < SIZE - 8 and 8 <= v < SIZE - 8):
        return False
    actual = np.asarray(image.getpixel((u, v)), dtype=float)
    wanted = np.asarray(COLOURS[colour][:3], dtype=float) * 255.0
    return float(np.linalg.norm(actual - wanted)) < 125.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenes", type=int, default=40)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--split", type=int, default=100,
                        help="seeds at or above this go to validation")
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args()
    out = Path(args.out)
    images = out / "images"
    images.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in range(args.start, args.start + args.scenes):
        lab = Lab(seed, persist=False)
        lab.show_props()
        cubes = lab.scene.state().cubes
        pose = lab.poses[seed % len(lab.poses)]
        lab.place(pose, 1.0)
        image = Image.fromarray(lab.scene.render(camera="front", size=SIZE))
        for colour in ("red", "green", "blue", "yellow"):
            name = f"{colour}_cube"
            if name not in cubes:
                continue
            pixel = lab.scene.project(np.array([cubes[name]]), name="front",
                                      size=SIZE)[0]
            if not visible(image, pixel, colour):
                continue
            path = images / f"seed-{seed:04d}-{colour}.png"
            image.save(path)
            joints = lab.scene.joints()[:5].astype(float).tolist()
            rows.append({
                "seed": seed,
                "image": str(path),
                "instruction": f"touch the {colour} cube",
                "joints": joints,
                "grip": round(float(lab.measured_grip()), 3),
                "roll": round(float(lab.scene.joints()[4]), 3),
                "pixel": [round(float(pixel[0]), 1), round(float(pixel[1]), 1)],
                "target": (f"[THINK]\n"
                           f"target: {colour} cube\n"
                           f"previous cross: none\n"
                           f"correction: none\n"
                           f"pixel: [{pixel[0]:.0f}, {pixel[1]:.0f}]\n"
                           f"[/THINK]\n"
                           f'{{"action": "touch", "object": '
                           f"[{pixel[0]:.0f}, {pixel[1]:.0f}]}}"),
            })
        print(f"seed {seed}: {len(rows)} rows", flush=True)
    (out / "all.jsonl").write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    train = [row for row in rows if row["seed"] < args.split]
    val = [row for row in rows if row["seed"] >= args.split]
    (out / "train.jsonl").write_text("\n".join(json.dumps(row) for row in train) + "\n")
    (out / "val.jsonl").write_text("\n".join(json.dumps(row) for row in val) + "\n")
    print(f"{len(rows)} rows: {len(train)} train, {len(val)} validation", flush=True)


if __name__ == "__main__":
    main()
