"""Turn the contract conversations into the trainer's one-turn rows.

Each assistant message becomes a row: the image that sits in front of it, the user text
that asked for it, and the JSON it answered. A two-turn conversation yields two rows, so
the second one trains on the frame rendered after the first action ran.

    ./.venv/bin/python tools/contract_to_pointing.py
"""

from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "data" / "contract-sft"
OUT = ROOT / "sft"


def images_of(message: dict) -> list[str]:
    return [part["image"] for part in message["content"] if part.get("type") == "image"]


def main() -> None:
    (OUT / "images").mkdir(parents=True, exist_ok=True)
    counts = {}
    for split in ("train", "validation"):
        source = ROOT / f"{split}.jsonl"
        rows = [json.loads(line) for line in source.read_text().splitlines()]
        out = []
        for row in rows:
            messages = row["messages"]
            system = messages[0]["content"][0]["text"]
            image = None
            answered = False
            for message in messages[1:]:
                found = images_of(message)
                if found:
                    image = found[0]
                if message["role"] != "assistant":
                    text = next(part["text"] for part in message["content"]
                                if part.get("type") == "text")
                    continue
                if image is None or answered:
                    # The trainer prefixes "Task: ", so a second turn cannot be expressed
                    # as one of its rows. Those stay in the conversation set for a trainer
                    # that takes messages.
                    answered = True
                    continue
                answered = True
                raw = base64.b64decode(image.split(",", 1)[1])
                name = hashlib.sha1(raw).hexdigest()[:16] + ".jpg"
                path = OUT / "images" / name
                if not path.exists():
                    path.write_bytes(raw)
                target = next(part["text"] for part in message["content"]
                              if part.get("type") == "text")
                out.append({"image": f"images/{name}", "system": system,
                            "instruction": text.removeprefix("Task: "),
                            "target": target})
        (OUT / f"{split}.jsonl").write_text(
            "\n".join(json.dumps(item) for item in out) + "\n")
        counts[split] = len(out)
    print(counts, "rows")


if __name__ == "__main__":
    main()
