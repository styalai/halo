"""Autoregressive multi-turn eval on held-out oracle-replay episodes.

The model writes every assistant answer. A correct action advances to the recorded next
observation; a wrong action receives failure feedback and retries the same goal. Oracle
replay isolates planning from physical control: action completion and pixel accuracy are
reported separately and this score is not a claim of physical episode success.

    python tools/replay_multiturn.py --data /data --model /tmp/merged \
        --limit 40 --out /tmp/replay-base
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

from tools.eval_multiturn import distance, image_paths, prompt_of
from tools.multiturn_format import feedback, text_of
from vla.policy import VlmPolicy
from vla.primitives import parse_primitive


def load_image(path: str, data: Path, cache: dict[str, Image.Image]) -> Image.Image:
    if path not in cache:
        cache[path] = Image.open(str(path).replace("/data", str(data))).convert("RGB")
    return cache[path]


def run_episode(policy, row: dict, data: Path, cache: dict, max_attempts: int) -> dict:
    messages = row["messages"]
    assistant_indices = [index for index, message in enumerate(messages)
                         if message["role"] == "assistant"]
    conversation = [messages[0]]
    images = []
    records = []
    retries = 0
    for step, index in enumerate(assistant_indices):
        label = parse_primitive(text_of(messages[index]))
        if not label.usable:
            raise ValueError("the replay label must satisfy the primitive contract")
        current_user = messages[index - 1]
        for path in image_paths(current_user):
            images.append(load_image(path, data, cache))
        conversation.append(current_user)
        attempt = 0
        advanced = False
        while attempt < max_attempts:
            answer = policy(images, prompt_of(conversation), max_new_tokens=192)
            parsed = parse_primitive(answer)
            primitive = parsed.primitive if parsed.usable else None
            match = bool(primitive and primitive.action == label.primitive.action)
            record = {
                "episode": str(row.get("episode", row.get("seed", "unknown"))),
                "step": step,
                "attempt": attempt,
                "wanted": label.primitive.action,
                "predicted": primitive.action if primitive else None,
                "usable": parsed.usable,
                "match": match,
                "error": distance(primitive.object if primitive else None,
                                  label.primitive.object),
                "toward_error": distance(primitive.toward if primitive else None,
                                         label.primitive.toward),
                "think_violation": bool(step > 0 and "[THINK]" in answer),
                "answer": answer,
            }
            records.append(record)
            conversation.append({"role": "assistant", "content": [
                {"type": "text", "text": answer}]})
            attempt += 1
            if match:
                advanced = True
                break
            retries += 1
            if attempt < max_attempts:
                last = (f"the previous answer did not complete the current "
                        f"{label.primitive.action} goal; retry without advancing the plan")
                conversation.append(feedback(current_user, last, "continue with the plan"))
        if not advanced:
            break
    completed = bool(len(assistant_indices) and advanced
                     and len([record for record in records if record["match"]])
                     == len(assistant_indices))
    return {
        "episode": str(row.get("episode", row.get("seed", "unknown"))),
        "seed": row.get("seed"),
        "recovery": row.get("recovery", "none"),
        "goals": len(assistant_indices),
        "completed": completed,
        "retries": retries,
        "records": records,
    }


def summarise(episodes: list[dict]) -> dict:
    records = [record for episode in episodes for record in episode["records"]]
    errors = [record["error"] for record in records if record["error"] is not None]
    later = [record for record in records if record["step"] > 0]
    return {
        "episodes": len(episodes),
        "oracle_replay_completed_pct": round(100 * np.mean(
            [episode["completed"] for episode in episodes]), 1) if episodes else None,
        "decisions": len(records),
        "usable_pct": round(100 * np.mean([record["usable"] for record in records]), 1)
        if records else None,
        "action_match_pct": round(100 * np.mean([record["match"] for record in records]), 1)
        if records else None,
        "retries": sum(episode["retries"] for episode in episodes),
        "pixel_mean": round(statistics.mean(errors), 1) if errors else None,
        "pixel_p90": round(float(np.percentile(errors, 90)), 1) if errors else None,
        "later_think_violation_pct": round(100 * np.mean(
            [record["think_violation"] for record in later]), 1) if later else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--split", default="validation")
    parser.add_argument("--limit", type=int, default=40)
    parser.add_argument("--max-attempts", type=int, default=2)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    data = Path(args.data)
    rows = [json.loads(line) for line in
            (data / f"{args.split}.jsonl").read_text().splitlines()][:args.limit]
    policy = VlmPolicy(args.model, device=args.device, max_new_tokens=192)
    cache = {}
    episodes = []
    for index, row in enumerate(rows):
        episode = run_episode(policy, row, data, cache, args.max_attempts)
        episodes.append(episode)
        print(f"{index + 1}/{len(rows)} episodes; completed "
              f"{sum(item['completed'] for item in episodes)}", flush=True)
    result = {"model": args.model, "split": args.split, "summary": summarise(episodes)}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps(result, indent=1) + "\n")
    (out / "episodes.json").write_text(json.dumps(episodes, indent=1) + "\n")
    print(json.dumps(result, indent=1), flush=True)


if __name__ == "__main__":
    main()
