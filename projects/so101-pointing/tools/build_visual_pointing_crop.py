"""Add 320x320 crop rows to visual-pointing v2.

Every source row becomes two rows: the original full image and a 320x320 crop centred on
the target, resized to 640. The crop target is remapped to crop pixels; `point_global`
keeps the original coordinate for mapping back.

    ./.venv/bin/python tools/build_visual_pointing_crop.py
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image

from tools.answer_formats import answer, format_of, system_prompt

SOURCE = Path(__file__).resolve().parents[1] / "data" / "visual-pointing-v2"
OUT = Path(__file__).resolve().parents[1] / "data" / "visual-pointing-crop"
SIZE = 640
CROP = 320


def crop_prompt(system: str, instruction: str, x0: int, y0: int) -> str:
    return (system + f"\n\n[image 640x640; crop origin ({x0}, {y0})]\n"
            "Task: " + instruction)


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
pretty_name: Visual Pointing Crop
---

# Visual Pointing Crop

Private working dataset for the White Circle Halo Competition.

This is `styal/visual-pointing-v2` with a 320 by 320 crop row added for every source row.
The crop is centred on the target point, clamped at the image edge, and resized to
640 by 640.

## Splits

- `train.jsonl`: {train} rows
- `validation.jsonl`: {validation} rows
- {scenes} scenes, split by scene seed.

## Row kinds

`kind: full` is the original 640 by 640 image. `kind: crop` is the 320 by 320 crop.

For crop rows:

```json
{{
 "kind": "crop",
 "image": "images/crop-0007-000123.jpg",
 "crop_size": 320,
 "crop_origin": [x0, y0],
 "point": [u_crop, v_crop],
 "point_global": [u_full, v_full],
 "answer_key": "pixel",
 "answer_style": "list",
 "target": "{{\\"pixel\\":[u_crop,v_crop]}}"
}}
```

Mapping back:

```text
u_full = x0 + u_crop * 320 / 640
v_full = y0 + v_crop * 320 / 640
```

The crop target is the exact simulator projection of the requested object feature. Crop
rows keep the answer shape of their source row, so `target` follows `answer_key`.
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default=str(SOURCE))
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args()
    source, out = Path(args.source), Path(args.out)
    images = out / "images"
    images.mkdir(parents=True, exist_ok=True)
    for image in (source / "images").iterdir():
        shutil.copy2(image, images / image.name)
    rows = []
    crop_index = 0
    for split in ("train", "validation"):
        source_rows = [json.loads(line) for line in
                       (source / f"{split}.jsonl").read_text().splitlines()]
        for row in source_rows:
            rows.append({**row, "kind": "full", "crop_size": None,
                         "crop_origin": None, "point_global": row["point"]})
            u, v = row["point"]
            x0 = int(min(max(round(u - CROP / 2), 0), SIZE - CROP))
            y0 = int(min(max(round(v - CROP / 2), 0), SIZE - CROP))
            full = Image.open(source / row["image"]).convert("RGB")
            crop = full.crop((x0, y0, x0 + CROP, y0 + CROP)).resize(
                (SIZE, SIZE), Image.Resampling.LANCZOS)
            crop_index += 1
            shard = images / "crops" / f"{row['seed'] // 100:02d}"
            shard.mkdir(parents=True, exist_ok=True)
            path = shard / f"crop-{row['seed']:04d}-{crop_index:06d}.jpg"
            crop.save(path, quality=92)
            local = [(u - x0) * SIZE / CROP, (v - y0) * SIZE / CROP]
            point = [int(round(local[0])), int(round(local[1]))]
            fmt = format_of(row)
            system = system_prompt(fmt, int(row.get("system_variant", 0)), crop=CROP)
            rows.append({
                **row, "kind": "crop", "image": str(path.relative_to(out)),
                "system": system,
                "prompt": crop_prompt(system, row["instruction"], x0, y0),
                "crop_size": CROP, "crop_origin": [x0, y0],
                "point": point,
                "point_exact": [round(float(local[0]), 2), round(float(local[1]), 2)],
                "point_global": row["point"],
                "target": answer(fmt, point),
            })
        print(f"{split}: {len(rows)} rows", flush=True)
    for split, name in (("train", "train.jsonl"), ("validation", "validation.jsonl")):
        part = [row for row in rows if row["split"] == split]
        (out / name).write_text("\n".join(json.dumps(row) for row in part) + "\n")
    (out / "all.jsonl").write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    train = sum(row["split"] == "train" for row in rows)
    validation = len(rows) - train
    (out / "README.md").write_text(card(train, validation, len({row["seed"] for row in rows})))
    print(f"{len(rows)} rows: {train} train, {validation} validation", flush=True)


if __name__ == "__main__":
    main()
