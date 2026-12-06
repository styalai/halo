"""Turn recorded episodes into the conversations the policy is trained on.

Each episode is one conversation: the system prompt, then for every move a user turn
carrying the picture and the measured state, and the assistant turn the expert wrote.
That is exactly the shape the pilot feeds the model at run time, which is the point —
a policy trained on these rows is being asked the question it was trained on.

    ./.venv/bin/python tools/build_dataset.py --raw data/raw --out data/sft
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vla.prompt import SYSTEM, user_turn


def episode_row(folder: Path, prefix: str = "") -> dict:
    meta = json.loads((folder / "meta.json").read_text())
    turns = [json.loads(line) for line in (folder / "turns.jsonl").read_text().splitlines() if line]
    messages = [{"role": "system", "content": [{"type": "text", "text": SYSTEM}]}]
    images = []
    for turn in turns:
        before = turn.get("before")
        messages.extend(user_turn(meta["task"], turn["joints"], turn["grip"], turn["roll"],
                                  turn["last"], turn.get("commanded"), previous=bool(before)))
        messages.append({"role": "assistant", "content": [
            {"type": "text", "text": f"{turn['thought']}\n{json.dumps(turn['action'])}"},
        ]})
        if before:
            images.append(f"{prefix}{folder.name}/{before}")
        images.append(f"{prefix}{folder.name}/{turn['image']}")
    return {
        "messages": messages,
        "images": images,
        "task": meta["task"],
        "episode": folder.name,
        "success": meta["success"],
        "turns": len(turns),
    }


def load_rows(path: Path, root: Path | None = None) -> list[dict]:
    """The rows with their pictures loaded, ready for `apply_chat_template`."""
    root = path.parent if root is None else root
    rows = []
    for line in path.read_text().splitlines():
        if not line:
            continue
        row = json.loads(line)
        row["images"] = [Image.open(root / image).convert("RGB") for image in row["images"]]
        rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", default="data/raw")
    parser.add_argument("--out", default="data/sft")
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for folder in sorted(Path(args.raw).iterdir()):
        if not (folder / "turns.jsonl").exists():
            continue
        row = episode_row(folder)
        if row["success"]:
            rows.append(row)
    (out / "rows.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))

    turns = sum(row["turns"] for row in rows)
    pictures = sum(len(row["images"]) for row in rows)
    print(f"{len(rows)} conversations, {turns} turns, {pictures} pictures -> {out / 'rows.jsonl'}")


if __name__ == "__main__":
    main()
