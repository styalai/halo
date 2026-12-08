"""Score the thinking contract model on held-out rows.

For each row: build the first user turn, let the model answer, then check the think
block, the JSON, the action and the distance from the labelled pixel.

    ./.venv/bin/python tools/probe_thinking.py \
        --model styal/pointing-halo-contract-thinking-merged \
        --data /data --rows 24 --device cuda
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from PIL import Image

from vla.policy import VlmPolicy
from vla.primitives import parse_primitive


def image_of(message: dict) -> str | None:
    for part in message.get("content", []):
        if isinstance(part, dict) and part.get("type") == "image":
            return part.get("image")
    return None


def text_of(message: dict) -> str:
    for part in message.get("content", []):
        if isinstance(part, dict) and part.get("type") == "text":
            return part.get("text", "")
    return ""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="styal/pointing-halo-contract-thinking-merged")
    parser.add_argument("--data", default="data/pointing-contract-thinking")
    parser.add_argument("--split", default="validation")
    parser.add_argument("--rows", type=int, default=24)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--show", type=int, default=2, help="print this many full answers")
    parser.add_argument("--multi", type=int, default=0,
                        help="also replay this many two-turn rows and check the second turn is JSON only")
    args = parser.parse_args()

    root = Path(args.data)
    rows = [json.loads(line) for line in
            (root / f"{args.split}.jsonl").read_text().splitlines()][:args.rows]
    policy = VlmPolicy(args.model, device=args.device,
                       max_new_tokens=args.max_new_tokens)

    think = json_ok = action_ok = 0
    errors = []
    for index, row in enumerate(rows):
        messages = row["messages"]
        image_path = image_of(messages[1])
        image = Image.open(str(image_path).replace("/data", str(root)))
        conversation = [
            messages[0],
            {"role": "user", "content": [
                {"type": "image"},
                {"type": "text", "text": text_of(messages[1])},
            ]},
        ]
        answer = policy([image], conversation)
        parsed = parse_primitive(answer)
        label = parse_primitive(text_of(messages[2]))

        if "[THINK]" in answer and "[/THINK]" in answer:
            think += 1
        if parsed.usable:
            json_ok += 1
        if parsed.usable and label.usable and parsed.primitive.action == label.primitive.action:
            action_ok += 1
        if (parsed.usable and label.usable and parsed.primitive.object is not None
                and label.primitive.object is not None):
            errors.append(float(np.hypot(
                parsed.primitive.object[0] - label.primitive.object[0],
                parsed.primitive.object[1] - label.primitive.object[1])))
        if index < args.show:
            print(f"--- row {index} label: {text_of(messages[2]).splitlines()[-1]}")
            print(answer)
            print()

    if args.multi:
        replay = [row for row in rows if len(row["messages"]) > 3][:args.multi]
        quiet, usable, matched = 0, 0, 0
        for row in replay:
            messages = row["messages"]
            image1 = Image.open(str(image_of(messages[1])).replace("/data", str(root)))
            image2 = Image.open(str(image_of(messages[3])).replace("/data", str(root)))
            conversation = [
                messages[0],
                {"role": "user", "content": [
                    {"type": "image"},
                    {"type": "text", "text": text_of(messages[1])},
                ]},
            ]
            first = policy([image1], conversation)
            conversation += [
                {"role": "assistant", "content": [{"type": "text", "text": first}]},
                {"role": "user", "content": [
                    {"type": "image"},
                    {"type": "text", "text": text_of(messages[3])},
                ]},
            ]
            second = policy([image1, image2], conversation)
            parsed = parse_primitive(second)
            label = parse_primitive(text_of(messages[4]))
            if "[THINK]" not in second:
                quiet += 1
            if parsed.usable:
                usable += 1
            if parsed.usable and label.usable and parsed.primitive.action == label.primitive.action:
                matched += 1
            if quiet < 2 and len(replay) >= 2:
                print(f"--- second turn: {second.strip()[:200]}")
        print(f"multi {len(replay)} second-turn quiet {quiet}/{len(replay)} "
              f"json {usable}/{len(replay)} action {matched}/{len(replay)}")

    total = len(rows)
    print(f"rows {total}")
    print(f"think {think}/{total}")
    print(f"json {json_ok}/{total}")
    print(f"action {action_ok}/{total}")
    if errors:
        print(f"pixel mean {statistics.mean(errors):.1f} "
              f"median {statistics.median(errors):.1f} "
              f"p90 {np.percentile(errors, 90):.1f} px")


if __name__ == "__main__":
    main()
