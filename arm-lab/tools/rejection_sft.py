"""Best-of-K rejection set: sample answers, keep only the ones that pass the arm.

    python tools/rejection_sft.py --data /data --model styal/pointing-halo-contract-thinking-merged \
        --prompts 120 --k 8 --workers 4 --out /tmp/rejection

Writes `<out>/train.jsonl` in the Halo `messages` shape, referencing the original
images under `/data/images`. The SFT config trains on that file with the thinking
dataset mounted at `/data`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image

from tools.grpo_contract import (RolloutPool, load_prompts, prompt_parts, reward,
                                 sample_answers)
from vla.policy import VlmPolicy
from vla.primitives import parse_primitive


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="styal/pointing-halo-contract-thinking-merged")
    parser.add_argument("--data", default="/data")
    parser.add_argument("--prompts", type=int, default=120)
    parser.add_argument("--k", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--actions", default="pick,push,touch")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="/tmp/rejection")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    data = Path(args.data)
    actions = tuple(part.strip() for part in args.actions.split(",") if part.strip())
    rows = load_prompts(data, args.prompts, args.seed, actions)
    print(f"{len(rows)} prompts, k={args.k}", flush=True)
    policy = VlmPolicy(args.model, device=args.device, max_new_tokens=192)
    policy.processor.image_processor.size = {"longest_edge": 640}
    pool = RolloutPool(args.workers)
    kept, pairs, tried = [], [], 0
    try:
        for number, row in enumerate(rows):
            image, conversation = prompt_parts(row, data)
            answers = sample_answers(policy, image, conversation, args.k, 8)
            parsed = [parse_primitive(answer) for answer in answers]
            primitives = [item.primitive.as_object() if item.usable else None
                          for item in parsed]
            label = parse_primitive(
                row["messages"][2]["content"][0]["text"]).primitive.action
            jobs = [(f"{number}:{index}", row["seed"], primitive)
                    for index, primitive in enumerate(primitives) if primitive]
            results = pool.collect(pool.submit(jobs)) if jobs else {}
            tried += len(answers)
            passes, fails = [], []
            for index, answer in enumerate(answers):
                score = reward(primitives[index],
                               results.get(f"{number}:{index}", {}), label, answer)
                if score >= 0.999:
                    passes.append(answer)
                    kept.append({"messages": [row["messages"][0], row["messages"][1],
                                              {"role": "assistant", "content": [
                                                  {"type": "text", "text": answer}]}]})
                else:
                    fails.append(answer)
            if passes and fails:
                image = next(part["image"] for part in row["messages"][1]["content"]
                             if part["type"] == "image")
                pairs.append({"prompt": [row["messages"][0], row["messages"][1]],
                              "chosen": passes[0], "rejected": fails[0],
                              "images": [image]})
            if (number + 1) % 10 == 0:
                print(f"{number + 1}/{len(rows)} prompts, {len(kept)} kept", flush=True)
    finally:
        pool.close()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "train.jsonl").write_text(
        "\n".join(json.dumps(row) for row in kept) + "\n")
    (out / "dpo.jsonl").write_text(
        "\n".join(json.dumps(row) for row in pairs) + "\n")
    print(f"kept {len(kept)} of {tried} samples ({100.0 * len(kept) / max(1, tried):.1f}%), "
          f"{len(pairs)} preference pairs", flush=True)


if __name__ == "__main__":
    main()
