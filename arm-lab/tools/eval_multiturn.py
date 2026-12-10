"""Teacher-forced multi-turn contract eval, with no MuJoCo and no installs.

Every assistant decision is scored from its real conversation prefix, not just the first
one. The next image and execution feedback are teacher-forced from held-out episodes;
this isolates sequencing, recovery and completion from low-level controller success.

    python tools/eval_multiturn.py --data /data \
        --model styal/pointing-halo-contract-thinking-merged --limit 120
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from PIL import Image

from vla.policy import VlmPolicy
from vla.primitives import parse_primitive


def text_of(message: dict) -> str:
    return next(part["text"] for part in message["content"] if part["type"] == "text")


def image_paths(message: dict) -> list[str]:
    return [part["image"] for part in message["content"] if part.get("type") == "image"]


def prompt_of(messages: list[dict]) -> list[dict]:
    prompt = []
    for message in messages:
        content = []
        for part in message["content"]:
            if part.get("type") == "image":
                content.append({"type": "image"})
            else:
                content.append(part)
        prompt.append({"role": message["role"], "content": content})
    return prompt


def records_for(rows: list[dict], data: Path) -> list[dict]:
    records = []
    for episode_index, row in enumerate(rows):
        messages = row["messages"]
        for index, message in enumerate(messages):
            if message["role"] != "assistant":
                continue
            label = parse_primitive(text_of(message))
            if not label.usable:
                raise ValueError(f"unusable label in episode {row.get('episode', episode_index)}")
            paths = [path for previous in messages[:index] for path in image_paths(previous)]
            images = [Image.open(str(path).replace("/data", str(data)) + "")
                      .convert("RGB") for path in paths]
            records.append({
                "episode": str(row.get("episode", episode_index)),
                "seed": row.get("seed"),
                "recovery": row.get("recovery", "none"),
                "turn": len([item for item in records if item["episode"] ==
                             str(row.get("episode", episode_index))]),
                "first": index == 2,
                "images": images,
                "conversation": prompt_of(messages[:index]),
                "wanted": label.primitive.action,
                "target": label.primitive.object,
                "toward": label.primitive.toward,
            })
    return records


def distance(predicted, target) -> float | None:
    if predicted is None or target is None:
        return None
    return float(np.hypot(predicted[0] - target[0], predicted[1] - target[1]))


def bucket_summary(records: list[dict]) -> dict:
    errors = [record["error"] for record in records if record["error"] is not None]
    toward = [record["toward_error"] for record in records
              if record["toward_error"] is not None]
    return {
        "n": len(records),
        "usable_pct": round(100 * np.mean([record["usable"] for record in records]), 1),
        "action_match_pct": round(100 * np.mean([record["match"] for record in records]), 1),
        "pixel_mean": round(statistics.mean(errors), 1) if errors else None,
        "pixel_median": round(statistics.median(errors), 1) if errors else None,
        "pixel_p90": round(float(np.percentile(errors, 90)), 1) if errors else None,
        "toward_mean": round(statistics.mean(toward), 1) if toward else None,
    }


def score(policy, data: Path, rows: list[dict], batch: int) -> tuple[dict, list[dict]]:
    records = records_for(rows, data)
    answers = []
    for start in range(0, len(records), max(1, batch)):
        chunk = records[start:start + max(1, batch)]
        answers.extend(policy.batch([(record["images"], record["conversation"])
                                     for record in chunk], max_new_tokens=192))
        print(f"{min(start + len(chunk), len(records))}/{len(records)} decisions", flush=True)
    scored = []
    for record, answer in zip(records, answers):
        parsed = parse_primitive(answer)
        primitive = parsed.primitive if parsed.usable else None
        item = {key: value for key, value in record.items()
                if key not in ("images", "conversation")}
        item.update({
            "answer": answer,
            "usable": parsed.usable,
            "predicted": primitive.action if primitive else None,
            "match": bool(primitive and primitive.action == record["wanted"]),
            "error": distance(primitive.object if primitive else None, record["target"]),
            "toward_error": distance(primitive.toward if primitive else None,
                                     record["toward"]),
            "think_violation": bool(not record["first"] and "[THINK]" in answer),
            "think_missing": bool(record["first"] and "[THINK]" not in answer),
        })
        scored.append(item)
    by_episode = defaultdict(list)
    by_turn = defaultdict(list)
    by_action = defaultdict(list)
    for record in scored:
        by_episode[record["episode"]].append(record)
        by_turn[str(record["turn"] + 1)].append(record)
        by_action[record["wanted"]].append(record)
    recovery = [record for record in scored
                if record["recovery"] not in ("none", "replay")]
    total = bucket_summary(scored)
    total.update({
        "episodes": len(by_episode),
        "sequence_match_pct": round(100 * np.mean([
            all(record["match"] for record in episode) for episode in by_episode.values()]), 1),
        "later_think_violation_pct": round(100 * np.mean([
            record["think_violation"] for record in scored if not record["first"]]), 1),
        "first_think_missing_pct": round(100 * np.mean([
            record["think_missing"] for record in scored if record["first"]]), 1),
        "recovery_action_match_pct": bucket_summary(recovery)["action_match_pct"] if recovery else None,
    })
    summary = {
        "total": total,
        "by_turn": {key: bucket_summary(value) for key, value in sorted(by_turn.items())},
        "by_action": {key: bucket_summary(value) for key, value in sorted(by_action.items())},
    }
    return summary, scored


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/pointing-multiturn")
    parser.add_argument("--model", required=True)
    parser.add_argument("--split", default="validation")
    parser.add_argument("--limit", type=int, default=120)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--image-size", type=int, default=0,
                        help="longest_edge override; 0 keeps the processor default the "
                             "model was trained with (1540 for Ministral)")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    data = Path(args.data)
    rows = [json.loads(line) for line in
            (data / f"{args.split}.jsonl").read_text().splitlines()][:args.limit]
    print(f"{len(rows)} episodes from {args.split}, model {args.model}", flush=True)
    policy = VlmPolicy(args.model, device=args.device, max_new_tokens=192)
    if args.image_size:
        policy.processor.image_processor.size = {"longest_edge": int(args.image_size)}
        print(f"image longest_edge forced to {args.image_size}", flush=True)
    summary, records = score(policy, data, rows, args.batch)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps(
        {"model": args.model, "split": args.split, "summary": summary}, indent=1) + "\n")
    (out / "rows.json").write_text(json.dumps(records, indent=1) + "\n")
    print(json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    main()
