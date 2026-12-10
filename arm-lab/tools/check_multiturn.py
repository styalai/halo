"""Preflight every multi-turn row with the real Ministral processor.

Halo does not truncate overlong VLM conversations: it refuses them at collation. This
check measures text plus expanded image tokens and counts every assistant marker before
training starts.

    python tools/check_multiturn.py --data /data --model /tmp/merged --max-length 4096
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from PIL import Image
from transformers import AutoProcessor

from tools.eval_multiturn import image_paths, prompt_of


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--split", default="train")
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--out", default="/tmp/multiturn-lengths.json")
    args = parser.parse_args()
    try:
        processor = AutoProcessor.from_pretrained(args.model, fix_mistral_regex=True)
    except TypeError:
        processor = AutoProcessor.from_pretrained(args.model)
    rows = [json.loads(line) for line in
            (Path(args.data) / f"{args.split}.jsonl").read_text().splitlines()]
    lengths = []
    turns = Counter()
    for index, row in enumerate(rows):
        messages = row["messages"]
        assistant_count = sum(message["role"] == "assistant" for message in messages)
        text = processor.apply_chat_template(prompt_of(messages), tokenize=False)
        if text.count("[/INST]") != assistant_count:
            raise ValueError(f"row {index}: assistant marker count differs from its turns")
        paths = [path for message in messages for path in image_paths(message)]
        images = [Image.open(str(path).replace("/data", args.data)).convert("RGB")
                  for path in paths]
        inputs = processor(text=[text], images=[images], return_tensors="pt")
        length = int(inputs["attention_mask"].shape[1])
        lengths.append(length)
        turns[assistant_count] += 1
        if length > args.max_length:
            raise ValueError(f"row {index} expands to {length} tokens, over {args.max_length}")
        if (index + 1) % 100 == 0:
            print(f"{index + 1}/{len(rows)} rows, max {max(lengths)} tokens", flush=True)
    result = {
        "rows": len(rows),
        "max_length": args.max_length,
        "observed_max": max(lengths),
        "observed_p95": float(np.percentile(lengths, 95)),
        "observed_mean": float(np.mean(lengths)),
        "assistant_turns": dict(turns),
        "overlong": 0,
    }
    Path(args.out).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
