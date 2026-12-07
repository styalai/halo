"""One self-contained pointing set: the v3 mix and the edge scenes, images included.

The training runs mount their sources, which leaves the rows pointing at `/mix` and
`/edge`. This copies the images in and writes the mount path into every row, so the set
stands alone on Hugging Face and survives the source repositories being removed.

    ./.venv/bin/python tools/build_merged_pointing.py
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCES = (("mix", ROOT / "data" / "visual-pointing-v3-mix"),
           ("edge", ROOT / "data" / "visual-pointing-edges"))
OUT = ROOT / "data" / "pointing-merged"
# Halo's dataloader workers do not run in the dataset directory, so a relative image path
# resolves nowhere. The mount prefix is written into the rows; override it if the set is
# ever mounted somewhere other than /data.
MOUNT = os.environ.get("POINTING_MOUNT", "/data")


def main() -> None:
    images = OUT / "images"
    for name, source in SOURCES:
        target = images / name
        target.mkdir(parents=True, exist_ok=True)
        shutil.copytree(source / "images", target, dirs_exist_ok=True)
        print(f"{name}: images copied")

    halo = OUT / "halo"
    halo.mkdir(parents=True, exist_ok=True)
    for split in ("train", "validation"):
        rows = []
        for name, source in SOURCES:
            for line in (source / f"{split}.jsonl").read_text().splitlines():
                row = json.loads(line)
                if row.get("point") is None:
                    continue                      # a 336 px description row
                image = f"{MOUNT}/images/{name}/{row['image'].removeprefix('images/')}"
                rows.append({
                    "messages": conversation(row, image),
                    "image_path": image,
                    "system": row.get("system") or "",
                    "instruction": row["instruction"],
                    "target": row["target"],
                    "point": row["point"],
                    "feature": row.get("feature"),
                    "answer_key": row.get("answer_key"),
                    "answer_style": row.get("answer_style"),
                    "seed": row.get("seed"),
                    "source": name,
                })
        (OUT / f"{split}.jsonl").write_text(
            "\n".join(json.dumps(row) for row in rows) + "\n")
        # Halo reads an `image` column as a second image source and expands the pixels
        # twice, so its copy carries the conversation alone.
        (halo / f"{split}.jsonl").write_text(
            "\n".join(json.dumps({"messages": row["messages"]}) for row in rows) + "\n")
        print(f"{split}: {len(rows)} rows, {len(rows)} halo rows")
    (OUT / "README.md").write_text(card())


def conversation(row: dict, image: str) -> list[dict]:
    return [
        {"role": "system", "content": [{"type": "text", "text": row.get("system") or ""}]},
        {"role": "user", "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": "Task: " + row["instruction"]}]},
        {"role": "assistant", "content": [{"type": "text", "text": row["target"]}]},
    ]


def card() -> str:
    return """---
license: apache-2.0
task_categories:
- image-text-to-text
language:
- en
tags:
- robotics
- pointing
- white-circle-halo-competition
pretty_name: Pointing Merged
---

# Pointing Merged

Private working dataset for the White Circle Halo Competition.

Synthetic 640 by 640 MuJoCo renders of a SO-101 arm and tabletop objects. Every row asks
for the exact integer pixel where the jaw tip should go, and answers with one JSON
object whose shape the system prompt names.

Two sources, images included:

Rows name their image as `/data/images/...`, the mount the training command uses; a
different mount needs `POINTING_MOUNT` at build time.

`halo/train.jsonl` and `halo/validation.jsonl` carry the conversation alone, the shape
Halo's SFT reads: an `image` column beside it would be read as a second image and the
pixels expanded twice.

- `images/mix/`: 900 scenes drawn at random, props 45 mm apart in half of them and the
  jaws above a target in 40%. Half the rows are full frames, half are 320 pixel crops
  enlarged to 640.
- `images/edge/`: 900 scenes whose targets sit within 120 pixels of a frame border,
  full frames only.

`answer_key` shapes cycle through `point`, `pixel`, `target`, `object`, `u/v` and
`col/row`, with three system-prompt voices. `point` is the integer label; `point_exact`
the unrounded projection. Splits are by scene seed, so no scene appears in both.

The arm's own images never appear here: this is simulator output only.
"""


if __name__ == "__main__":
    main()
