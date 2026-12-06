"""Repack the recordings into the row Halo's VLM path reads.

Halo refuses an image part with no payload (`halo/data/vlm_render.py`), so the pictures
have to travel inside the conversation rather than as a list of paths beside it:

    {"messages": [
       {"role": "user", "content": [
          {"type": "image", "image": "data:image/jpeg;base64,..."},
          {"type": "text",  "text": "Picture 1 is before your last move, ..."}]},
       {"role": "assistant", "content": "I moved the jaws 6 cm down. ...\n{...}"}]}

    ./.venv/bin/python tools/halo_dataset.py --rows data/sft/rows.jsonl --out data/halo
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def embed(path: Path) -> dict:
    payload = base64.b64encode(path.read_bytes()).decode("ascii")
    return {"type": "image", "image": f"data:image/jpeg;base64,{payload}"}


def convert(row: dict, root: Path) -> dict:
    messages = []
    image = iter(row["images"])
    for message in row["messages"]:
        content = []
        for part in message["content"]:
            if part["type"] == "image":
                content.append(embed(root / next(image)))
            else:
                content.append(part)
        messages.append({"role": message["role"], "content": content})
    return {"messages": messages, "task": row["task"], "episode": row["episode"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", default="data/sft/rows.jsonl")
    parser.add_argument("--root", default=".", help="where the row's picture paths start")
    parser.add_argument("--out", default="data/halo")
    args = parser.parse_args()

    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    root = ROOT / args.root
    rows = [json.loads(line) for line in (ROOT / args.rows).read_text().splitlines() if line]
    converted = [convert(row, root) for row in rows]

    target = out / "train.jsonl"
    with target.open("w") as handle:
        for row in converted:
            handle.write(json.dumps(row) + "\n")

    pictures = sum(1 for row in converted for message in row["messages"]
                   for part in message["content"] if part["type"] == "image")
    print(f"{len(converted)} conversations, {pictures} pictures embedded -> {target}")
    print(f"  {target.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
