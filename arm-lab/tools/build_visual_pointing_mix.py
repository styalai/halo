"""Mix 5% visual-basics description rows into the pointing dataset.

Point rows come from one or more pointing datasets, merged in the order given.
Description rows are the first user/assistant turn of a visual-basics episode, with its
image extracted to a JPEG. Rows are interleaved so a sequential training loop sees about
one description row in twenty.

    ./.venv/bin/python tools/build_visual_pointing_mix.py
"""

from __future__ import annotations

import argparse
import base64
import json
import shutil
import sys
from io import BytesIO
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from huggingface_hub import hf_hub_download
from PIL import Image

POINT = Path(__file__).resolve().parents[1] / "data" / "visual-pointing-crop"
OUT = Path(__file__).resolve().parents[1] / "data" / "visual-pointing-mix"
DESCRIBE_SYSTEM = """You describe a SO-101 tabletop scene. Answer the question in one short
sentence. Every depth statement names what it is measured against: the gripper, the
arm's base, or the arm's foot. Do not use digits."""


def visual_basics_rows():
    path = hf_hub_download("styal/visual-basics", "train.jsonl", repo_type="dataset")
    rows = [json.loads(line) for line in Path(path).read_text().splitlines()]
    out = []
    for row in rows:
        messages = row["messages"]
        user = messages[0]
        assistant = messages[1]
        content = user["content"]
        image_part = next(part for part in content if part.get("type") == "image")
        text_part = next(part for part in content if part.get("type") == "text")
        raw = image_part["image"].split(",", 1)[1]
        image = Image.open(BytesIO(base64.b64decode(raw))).convert("RGB")
        out.append({
            "episode": row["episode"],
            "image": image,
            "instruction": text_part["text"],
            "target": assistant["content"][0]["text"],
        })
    return out


def interleave(points: list[dict], descriptions: list[dict]) -> list[dict]:
    result = []
    sent = 0
    for index, row in enumerate(points):
        result.append(row)
        wanted = int((index + 1) * len(descriptions) / len(points))
        while sent < wanted:
            result.append(descriptions[sent])
            sent += 1
    result.extend(descriptions[sent:])
    return result


def card(train: int, validation: int, text_train: int, text_val: int,
         source: str = "styal/visual-pointing-crop") -> str:
    return f"""---
license: apache-2.0
task_categories:
- image-text-to-text
language:
- en
tags:
- robotics
- pointing
- vision-language
- white-circle-halo-competition
pretty_name: Visual Pointing Mix
---

# Visual Pointing Mix

Private working dataset for the White Circle Halo Competition.

- `train.jsonl`: {train} rows, including {text_train} description rows
- `validation.jsonl`: {validation} rows, including {text_val} description rows
- Description share: **5%** of rows, interleaved through the training order.
- Point rows come from `{source}`.
- Description rows are first turns from `styal/visual-basics`.

Point rows ask for an exact pixel and answer in one of six shapes: `{{"point": [u, v]}}`,
`{{"pixel": [u, v]}}`, `{{"target": [u, v]}}`, `{{"object": [u, v]}}`, `{{"u": 431, "v":
319}}` or `{{"col": 431, "row": 319}}`. The row's `answer_key` says which. Description rows
ask about the tabletop and answer in words. `kind` is `point` or `describe`.

For point rows, `point_global` is the original-image coordinate. Crop rows also carry
`crop_origin` and `crop_size`.
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(OUT))
    parser.add_argument("--point", nargs="+", default=[str(POINT)],
                        help="one or more point datasets to merge, in order")
    parser.add_argument("--source-name", default=None,
                        help="the names the card gives the point-row datasets")
    args = parser.parse_args()
    points, out = [Path(item) for item in args.point], Path(args.out)
    source_name = args.source_name or ", ".join(path.name for path in points)
    images = out / "images"
    images.mkdir(parents=True, exist_ok=True)
    train_points, val_points = [], []
    for point in points:
        shutil.copytree(point / "images", images, dirs_exist_ok=True)
        source_train = [json.loads(line) for line in
                        (point / "train.jsonl").read_text().splitlines()]
        source_val = [json.loads(line) for line in
                      (point / "validation.jsonl").read_text().splitlines()]
        train_points += [{**row, "kind": "point", "source": point.name}
                         for row in source_train]
        val_points += [{**row, "kind": "point", "source": point.name}
                       for row in source_val]
    text_train_n = int(round(len(train_points) * 0.05 / 0.95))
    text_val_n = int(round(len(val_points) * 0.05 / 0.95))
    basics = visual_basics_rows()
    order = np.random.default_rng(0).permutation(len(basics))
    selected = [basics[int(i)] for i in order[: text_train_n + text_val_n]]
    text_rows = []
    for index, row in enumerate(selected):
        split = "train" if index < text_train_n else "validation"
        path = images / f"visual-basics-{row['episode']:04d}.jpg"
        row["image"].save(path, quality=92)
        text_rows.append({
            "kind": "describe", "source": "visual-basics", "split": split,
            "image": str(path.relative_to(out)),
            "instruction": row["instruction"],
            "system": DESCRIBE_SYSTEM,
            "prompt": (DESCRIBE_SYSTEM + "\n\n[image 640x640]\nTask: "
                       + row["instruction"]),
            "target": row["target"],
        })
    text_train = [row for row in text_rows if row["split"] == "train"]
    text_val = [row for row in text_rows if row["split"] == "validation"]
    train = interleave(train_points, text_train)
    validation = interleave(val_points, text_val)
    for name, rows in (("train", train), ("validation", validation)):
        (out / f"{name}.jsonl").write_text(
            "\n".join(json.dumps(row) for row in rows) + "\n")
    (out / "all.jsonl").write_text(
        "\n".join(json.dumps(row) for row in train + validation) + "\n")
    (out / "README.md").write_text(card(len(train), len(validation),
                                        len(text_train), len(text_val),
                                        source_name))
    print(f"train {len(train)} rows ({len(text_train)} describe), "
          f"validation {len(validation)} rows ({len(text_val)} describe)")
    print(f"description share {100 * len(text_train + text_val) / (len(train) + len(validation)):.2f}%")


if __name__ == "__main__":
    main()
