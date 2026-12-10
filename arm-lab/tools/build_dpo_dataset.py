"""Build the VLM DPO dataset in the shape TRL's vision path expects.

`images` holds PIL images, the prompt carries a bare {"type":"image"} placeholder, and
chosen/rejected are assistant message lists.

    python tools/build_dpo_dataset.py --pairs /tmp/rejection/dpo.jsonl --data /data \
        --repo styal/pointing-contract-dpo
    python tools/build_dpo_dataset.py --smoke --data /data --limit 8 \
        --repo styal/pointing-contract-dpo-smoke
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from PIL import Image
from datasets import Dataset, Image as HFImage, Sequence


def with_placeholder(messages: list[dict]) -> list[dict]:
    """Same prompt, image part reduced to the bare placeholder TRL counts."""
    out = []
    for message in messages:
        content = []
        for part in message["content"]:
            if part.get("type") == "image":
                content.append({"type": "image"})
            else:
                content.append(part)
        out.append({"role": message["role"], "content": content})
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", default="")
    parser.add_argument("--data", default="/data")
    parser.add_argument("--repo", required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--limit", type=int, default=8)
    args = parser.parse_args()
    data = Path(args.data)
    rows = []
    if args.smoke:
        raw = [json.loads(line) for line in
               (data / "validation.jsonl").read_text().splitlines()][:args.limit]
        for item in raw:
            messages = item["messages"]
            image_path = next(part["image"] for part in messages[1]["content"]
                              if part["type"] == "image")
            image = Image.open(str(image_path).replace("/data", str(data))).convert("RGB")
            label = messages[2]["content"][0]["text"]
            match = re.search(r"\[(\d+), ?(\d+)\]", label)
            if match is None:
                continue
            u, v = int(match.group(1)), int(match.group(2))
            rejected = label.replace(f"[{u}, {v}]", f"[{(u + 60) % 640}, {v}]")
            rejected = rejected.replace(f"[{u},{v}]", f"[{(u + 60) % 640},{v}]")
            if rejected == label:
                continue
            rows.append({
                "images": [image],
                "prompt": with_placeholder([messages[0], messages[1]]),
                "chosen": [{"role": "assistant", "content": [{"type": "text", "text": label}]}],
                "rejected": [{"role": "assistant", "content": [{"type": "text", "text": rejected}]}],
            })
    else:
        pairs = [json.loads(line) for line in Path(args.pairs).read_text().splitlines()]
        for pair in pairs:
            image = Image.open(str(pair["images"][0]).replace("/data", str(data))).convert("RGB")
            rows.append({
                "images": [image],
                "prompt": with_placeholder(pair["prompt"]),
                "chosen": [{"role": "assistant", "content": [{"type": "text", "text": pair["chosen"]}]}],
                "rejected": [{"role": "assistant", "content": [{"type": "text", "text": pair["rejected"]}]}],
            })
    dataset = Dataset.from_list(rows).cast_column("images", Sequence(HFImage()))
    dataset.push_to_hub(args.repo, private=True)
    print(f"pushed {len(rows)} rows to {args.repo}", flush=True)


if __name__ == "__main__":
    main()
