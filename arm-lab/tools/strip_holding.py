"""Strip the "holding ..." claim from multi-turn rows, so the picture has to decide.

The training conversations said `Last command: holding the small blue cube above the bench,
jaws closed`. The model learned to read that sentence instead of looking at the jaws. This
rewrites every such sentence to a neutral one, keeping the measured state (joints, closure)
and the images exactly as they were.

    python tools/strip_holding.py --rows /data/halo/train.jsonl --out /output/halo/train.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# "holding the small blue cube above the bench left of the green prism, jaws closed"
HOLDING = re.compile(r"holding the [^.]*?jaws closed")
# "the small blue cube is on the bench left of the green prism, jaws open"
PLACED = re.compile(r"the [a-z ]+ is on the bench[^.]*?jaws open")

NEUTRAL_HOLD = "the jaws are closed"
NEUTRAL_PLACE = "the jaws are open"


def rewrite(text: str) -> str:
    text = HOLDING.sub(NEUTRAL_HOLD, text)
    return PLACED.sub(NEUTRAL_PLACE, text)


def convert(rows: list[dict]) -> tuple[list[dict], int]:
    changed = 0
    for row in rows:
        for message in row["messages"]:
            if message["role"] == "system":
                continue
            for part in message["content"]:
                if part.get("type") != "text":
                    continue
                before = part["text"]
                part["text"] = rewrite(before)
                if part["text"] != before:
                    changed += 1
    return rows, changed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    source = Path(args.rows)
    rows = [json.loads(line) for line in source.read_text().splitlines() if line.strip()]
    rows, changed = convert(rows)
    left = sum(1 for row in rows for message in row["messages"]
               for part in message["content"]
               if part.get("type") == "text" and "holding the " in part["text"])
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, separators=(",", ":")) + "\n")
    print(f"{len(rows)} rows, {changed} text parts rewritten, {left} still say holding",
          flush=True)
    if left:
        raise SystemExit("some rows still claim a hold")


if __name__ == "__main__":
    main()
