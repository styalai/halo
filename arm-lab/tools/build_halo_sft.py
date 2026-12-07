"""The pointing rows in Halo's conversation shape, for one SFT run.

Images stay in the mix repository and are referenced at ``/mix/images/...``, which the job
mounts; nothing is copied. Each row is the contract-free pointing prompt the dataset was
built for: a system prompt, the image, the task, and the JSON pixel answer.

    ./.venv/bin/python tools/build_halo_sft.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
POINTING = ROOT / "data" / "visual-pointing-v3-mix"
EDGES = ROOT / "data" / "visual-pointing-edges"
OUT = ROOT / "data" / "halo-sft"
# Each source is mounted at its own path: the images stay in their Hub repositories.
SOURCES = ((POINTING, "/mix"), (EDGES, "/edge"))


def rows_for(split: str) -> list[dict]:
    rows = []
    for source, mount in SOURCES:
        rows += source_rows(source, mount, split)
    return rows


def source_rows(source: Path, mount: str, split: str) -> list[dict]:
    rows = []
    for line in (source / f"{split}.jsonl").read_text().splitlines():
        row = json.loads(line)
        # Pointing frames only: the description rows are 336 px, and a batch that mixes
        # them with the 640 px renders cannot stack into one pixel_values tensor.
        if row.get("point") is None:
            continue
        rows.append({"messages": [
            {"role": "system",
             "content": [{"type": "text", "text": row.get("system") or ""}]},
            {"role": "user", "content": [
                {"type": "image", "image": f"{mount}/{row['image']}"},
                {"type": "text", "text": "Task: " + row["instruction"]},
            ]},
            {"role": "assistant", "content": [{"type": "text", "text": row["target"]}]},
        ]})
    return rows


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for split in ("train", "validation"):
        rows = rows_for(split)
        (OUT / f"{split}.jsonl").write_text(
            "\n".join(json.dumps(row) for row in rows) + "\n")
        print(f"{split}: {len(rows)} rows, "
              f"{(OUT / f'{split}.jsonl').stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
