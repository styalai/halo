"""Offline contract eval: one command, no MuJoCo, no installs.

Scores a model on the held-out rows and on the alternate wording of each row's
instruction ("pick" vs "grab", "go" vs "hover over"), so a model that only learned one
phrase is visible. Reports usable JSON, action match and pixel error.

    python tools/eval_offline.py --data /data --model styal/pointing-halo-contract-thinking-merged
    python tools/eval_offline.py --data /data --model mistralai/Ministral-3-3B-Reasoning-2512

The images and rows come from the public dataset; the base model needs no token.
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

ALTERNATE = (("pick the ", "grab the "), ("grab the ", "pick the "),
             ("go the ", "hover over the "), ("hover over the ", "go the "))


def alternate(task: str) -> str | None:
    for prefix, replacement in ALTERNATE:
        if task.startswith(prefix):
            return replacement + task[len(prefix):]
    return None


def row_text(message: dict, task: str) -> str:
    text = next(part["text"] for part in message["content"] if part["type"] == "text")
    head, _, rest = text.partition("\n")
    return f"Task: {task}\n{rest}"


def image_of(message: dict) -> str:
    return next(part["image"] for part in message["content"] if part["type"] == "image")


def score(policy, data: Path, rows: list[dict], batch: int) -> dict:
    records = []
    for row in rows:
        messages = row["messages"]
        image = Image.open(str(image_of(messages[1])).replace("/data", str(data)))
        label = parse_primitive(messages[2]["content"][0]["text"])
        if not label.usable:
            continue
        task = messages[1]["content"][-1]["text"].splitlines()[0].removeprefix("Task: ")
        wanted = label.primitive.action
        target = label.primitive.object
        variants = [task]
        other = alternate(task)
        if other is not None:
            variants.append(other)
        for variant in variants:
            conversation = [
                messages[0],
                {"role": "user", "content": [
                    {"type": "image"},
                    {"type": "text", "text": row_text(messages[1], variant)},
                ]},
            ]
            records.append({"image": image, "conversation": conversation,
                            "task": variant, "wanted": wanted,
                            "target": target, "label_action": wanted})
    answers = []
    for start in range(0, len(records), max(1, batch)):
        chunk = records[start:start + max(1, batch)]
        answers.extend(policy.batch([([item["image"]], item["conversation"])
                                     for item in chunk], max_new_tokens=192))
    per = {}
    for record, answer in zip(records, answers):
        parsed = parse_primitive(answer)
        usable = parsed.usable
        match = bool(usable and parsed.primitive.action == record["wanted"])
        error = None
        if usable and parsed.primitive.object is not None and record["target"] is not None:
            error = float(np.hypot(parsed.primitive.object[0] - record["target"][0],
                                   parsed.primitive.object[1] - record["target"][1]))
        key = record["wanted"]
        bucket = per.setdefault(key, {"n": 0, "usable": 0, "match": 0, "errors": []})
        bucket["n"] += 1
        bucket["usable"] += int(usable)
        bucket["match"] += int(match)
        if error is not None:
            bucket["errors"].append(error)
    summary = {}
    for key, bucket in per.items():
        errors = bucket["errors"]
        summary[key] = {
            "n": bucket["n"],
            "usable_pct": round(100.0 * bucket["usable"] / bucket["n"], 1),
            "action_match_pct": round(100.0 * bucket["match"] / bucket["n"], 1),
            "pixel_mean": round(statistics.mean(errors), 1) if errors else None,
            "pixel_median": round(statistics.median(errors), 1) if errors else None,
            "pixel_p90": round(float(np.percentile(errors, 90)), 1) if errors else None,
        }
    total = {"n": sum(v["n"] for v in summary.values()),
             "usable_pct": round(100.0 * sum(v["usable"] for v in per.values())
                                 / max(1, sum(v["n"] for v in summary.values())), 1),
             "action_match_pct": round(100.0 * sum(v["match"] for v in per.values())
                                       / max(1, sum(v["n"] for v in summary.values())), 1)}
    return {"total": total, "by_action": summary}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/pointing-contract-thinking")
    parser.add_argument("--model", required=True)
    parser.add_argument("--split", default="validation")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", default="/tmp/contract-offline")
    args = parser.parse_args()
    data = Path(args.data)
    rows = [json.loads(line) for line in
            (data / f"{args.split}.jsonl").read_text().splitlines()][:args.limit]
    print(f"{len(rows)} rows from {args.split}, model {args.model}", flush=True)
    policy = VlmPolicy(args.model, device=args.device,
                       max_new_tokens=args.max_new_tokens)
    result = score(policy, data, rows, args.batch)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps(
        {"model": args.model, "split": args.split, "summary": result}, indent=1) + "\n")
    print(json.dumps(result, indent=1), flush=True)


if __name__ == "__main__":
    main()
