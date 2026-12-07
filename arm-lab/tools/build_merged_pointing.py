"""One self-contained pointing set: the v3 mix and the edge scenes, images included.

The training runs mount their sources, which leaves the rows pointing at `/mix` and
`/edge`. This copies the images in and writes the mount path into every row, so the set
stands alone on Hugging Face and survives the source repositories being removed.

The v3 mix includes its 5% description rows, and they train with it: dropping them
changes the recipe. They arrive at 320 by 320 while v3's loader resized every row to
640 by 640, so their copies are upscaled here and the row points at the 640 copy.

    ./.venv/bin/python tools/build_merged_pointing.py
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SOURCES = (("mix", ROOT / "data" / "visual-pointing-v3-mix"),
           ("edge", ROOT / "data" / "visual-pointing-edges"))
OUT = ROOT / "data" / "pointing-merged"
SIZE = 640
# Halo's dataloader workers do not run in the dataset directory, so a relative image path
# resolves nowhere. The mount prefix is written into the rows; override it if the set is
# ever mounted somewhere other than /data.
MOUNT = os.environ.get("POINTING_MOUNT", "/data")


def image_path(name: str, row: dict, source: Path) -> Path:
    """The copied image a row reads, resized to 640 when v3's loader would have resized it."""
    relative = Path(row["image"]).relative_to("images")
    target = OUT / "images" / name / relative
    if row.get("point") is not None:
        return target
    target = target.parent / "descriptions-640" / target.name
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        image = Image.open(source / row["image"]).convert("RGB")
        if image.size != (SIZE, SIZE):
            image = image.resize((SIZE, SIZE), Image.Resampling.LANCZOS)
        image.save(target, quality=95)
    return target


def row_for(name: str, row: dict, source: Path) -> dict:
    image = f"{MOUNT}/images/{name}/{image_path(name, row, source).relative_to(OUT / 'images' / name)}"
    return {
        "messages": conversation(row, image),
        "image_path": image,
        "system": row.get("system") or "",
        "instruction": row["instruction"],
        "target": row["target"],
        "point": row.get("point"),
        "feature": row.get("feature"),
        "answer_key": row.get("answer_key"),
        "answer_style": row.get("answer_style"),
        "seed": row.get("seed"),
        "source": name,
    }


def halo_row(row: dict) -> dict:
    return {"messages": row["messages"]}


def main() -> None:
    images = OUT / "images"
    for name, source in SOURCES:
        shutil.copytree(source / "images", images / name, dirs_exist_ok=True)
        print(f"{name}: images copied")

    halo = OUT / "halo"
    halo.mkdir(parents=True, exist_ok=True)
    splits = {}
    for split in ("train", "validation"):
        rows = []
        for name, source in SOURCES:
            for line in (source / f"{split}.jsonl").read_text().splitlines():
                rows.append(row_for(name, json.loads(line), source))
        splits[split] = rows
        (OUT / f"{split}.jsonl").write_text(
            "\n".join(json.dumps(row) for row in rows) + "\n")
        print(f"{split}: {len(rows)} rows")

    # v3's exact training split, descriptions included, and the mix-plus-edges split.
    mix = {split: [row for row in rows if row["source"] == "mix"]
           for split, rows in splits.items()}
    for split, rows in splits.items():
        (halo / f"{split}.jsonl").write_text(
            "\n".join(json.dumps(halo_row(row)) for row in rows) + "\n")
        (halo / f"{split}-mix.jsonl").write_text(
            "\n".join(json.dumps(halo_row(row)) for row in mix[split]) + "\n")
        (halo / f"{split}-points.jsonl").write_text(
            "\n".join(json.dumps(halo_row(row)) for row in rows if row["point"] is not None) + "\n")
        (halo / f"{split}-mix-points.jsonl").write_text(
            "\n".join(json.dumps(halo_row(row)) for row in mix[split]
                      if row["point"] is not None) + "\n")
    (OUT / "README.md").write_text(
        card(len(mix["train"]), len(mix["validation"]), len(splits["train"]), len(splits["validation"]))
    )


def conversation(row: dict, image: str) -> list[dict]:
    return [
        {"role": "system", "content": [{"type": "text", "text": row.get("system") or ""}]},
        {"role": "user", "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": "Task: " + row["instruction"]}]},
        {"role": "assistant", "content": [{"type": "text", "text": row["target"]}]},
    ]


def card(mix_train: int, mix_validation: int, all_train: int, all_validation: int) -> str:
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
pretty_name: Pointing Merged
---

# Pointing Merged

Private working dataset for the White Circle Halo Competition.

Synthetic 640 by 640 MuJoCo renders of a SO-101 arm and tabletop objects. Every pointing
row asks for the exact integer pixel where the jaw tip should go and answers with one
JSON object whose shape the system prompt names. The mix also carries its description
rows, 5% of the split, answered in one sentence.

Two sources, images included:

- `images/mix/`: 900 scenes drawn at random, props 45 mm apart in half of them and the
  jaws above a target in 40%. Half the rows are full frames, half are 320 pixel crops
  enlarged to 640.
- `images/edge/`: 900 scenes whose targets sit within 120 pixels of a frame border,
  full frames only.
- `images/mix/*/descriptions-640/`: the description rows' 320 pixel frames, enlarged to
  640 so the training recipe sees the same geometry as the source trainer.

Rows name their image as `/data/images/...`, the mount the training command uses; a
different mount needs `POINTING_MOUNT` at build time.

`halo/` carries the conversation-only copies Halo's SFT reads; an `image` column beside
one would be read as a second image and the pixels expanded twice.

- `halo/train-mix.jsonl` and `halo/validation-mix.jsonl`: the v3 split exactly, descriptions
  included ({mix_train} train, {mix_validation} validation rows).
- `halo/train.jsonl` and `halo/validation.jsonl`: mix plus edge scenes
  ({all_train} train, {all_validation} validation rows).
- `*-points.jsonl`: the same rows with the description rows removed, for a pointing-only
  run.

`answer_key` shapes cycle through `point`, `pixel`, `target`, `object`, `u/v` and
`col/row`, with three system-prompt voices. `point` is the integer label; `point_exact`
the unrounded projection. Splits are by scene seed, so no scene appears in both.

The arm's own images never appear here: this is simulator output only.
"""


if __name__ == "__main__":
    main()
