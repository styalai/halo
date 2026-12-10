"""Multi-goal preference pairs: run the whole plan, keep the best and worst first turn.

For each compound prompt, sample K first-turn answers, execute the plan (pick, place,
push) with the model's own later turns, score the episode, and pair the first-turn answer
of the best episode against the worst.

    python tools/episode_pairs.py --data /data --episodes 12 --k 4 --out /tmp/episodes
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from PIL import Image

from tools.fast_rollout import Rollout
from vla.policy import VlmPolicy
from vla.primitives import parse_primitive, state_line

SIZE = 640


def load_episodes(data: Path, count: int, seed: int) -> list[dict]:
    rows = [json.loads(line) for line in (data / "train.jsonl").read_text().splitlines()]
    episodes = [row for row in rows if len(row["messages"]) >= 5
                and (" of the " in row["messages"][1]["content"][-1]["text"]
                     or "then push" in row["messages"][1]["content"][-1]["text"])]
    random.Random(seed).shuffle(episodes)
    return episodes[:count]


def image_of(message: dict) -> str:
    return next(part["image"] for part in message["content"] if part["type"] == "image")


def text_of(message: dict) -> str:
    return next(part["text"] for part in message["content"] if part["type"] == "text")


def held_state(rollout: Rollout, note: str) -> str:
    bench = rollout.bench
    return state_line(np.asarray(bench.q[:5], dtype=float), bench.measured_grip(),
                      float(bench.q[4]), note)


def place_ok(rollout: Rollout, primitive: dict, before: np.ndarray) -> bool:
    """The cube ends near the place pixel's bench point."""
    bench = rollout.bench
    point = bench.bench_point(primitive["object"][0], primitive["object"][1])
    if point is None:
        return False
    cube = bench.scene.state().cubes.get(rollout.last_cube)
    if cube is None:
        return False
    return float(np.linalg.norm(np.asarray(cube) - np.asarray(point))) <= 0.06


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="styal/pointing-halo-contract-thinking-merged")
    parser.add_argument("--data", default="/data")
    parser.add_argument("--episodes", type=int, default=12)
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="/tmp/episodes")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    data = Path(args.data)
    episodes = load_episodes(data, args.episodes, args.seed)
    print(f"{len(episodes)} compound episodes, k={args.k}", flush=True)
    policy = VlmPolicy(args.model, device=args.device, max_new_tokens=192)
    policy.processor.image_processor.size = {"longest_edge": SIZE}
    rollout = Rollout(seed=2, dt=0.0125)
    pairs, done = [], 0
    for row in episodes:
        seed = int(row["seed"])
        rollout.reset(seed)
        first_image = Image.open(str(image_of(row["messages"][1]))
                                 .replace("/data", str(data))).convert("RGB")
        first_user = {"role": "user", "content": [
            {"type": "image"},
            {"type": "text", "text": text_of(row["messages"][1])},
        ]}
        base = [row["messages"][0], first_user]
        answers = policy.batch([([first_image], base)] * args.k, do_sample=True,
                               temperature=1.0, top_p=0.95, max_new_tokens=192)
        scored = []
        for answer in answers:
            rollout.reset(seed)
            first = parse_primitive(answer)
            if not first.usable:
                scored.append((0.0, answer))
                continue
            first_primitive = first.primitive.as_object()
            point = rollout.bench.bench_point(first_primitive["object"][0],
                                              first_primitive["object"][1])
            cubes = rollout.bench.scene.state().cubes
            rollout.last_cube = (min(cubes, key=lambda name: float(np.linalg.norm(
                np.asarray(cubes[name]) - np.asarray(point))))
                if point is not None and cubes else None)
            pick = rollout.run(first_primitive)
            score = 1.0 if pick["ok"] else 0.0
            images = [first_image]
            conversation = list(base) + [{"role": "assistant", "content": [
                {"type": "text", "text": answer}]}]
            # later turns: the model continues, the simulator executes each step
            for turn in row["messages"][3::2]:
                frame = rollout.frame()
                images.append(frame)
                conversation.append({"role": "user", "content": [
                    {"type": "image"},
                    {"type": "text", "text": f"Task: continue with the plan\n"
                                             f"{held_state(rollout, 'continuing the plan')}"},
                ]})
                later = policy(images, conversation)
                conversation.append({"role": "assistant", "content": [
                    {"type": "text", "text": later}]})
                parsed = parse_primitive(later)
                if not parsed.usable:
                    score = 0.0
                    break
                primitive = parsed.primitive.as_object()
                if primitive["action"] == "place":
                    before = rollout.bench.scene.state().cubes.get(rollout.last_cube)
                    result = rollout.run(primitive)
                    ok = bool(before is not None and place_ok(rollout, primitive, before))
                else:
                    result = rollout.run(primitive)
                    ok = bool(result["ok"])
                score += 1.0 if ok else 0.0
                if not ok:
                    score = min(score, 0.5)   # a failed step ends the episode's success
                    break
            scored.append((score, answer))
            done += 1
        best = max(scored, key=lambda item: item[0])
        worst = min(scored, key=lambda item: item[0])
        if best[0] > worst[0]:
            pairs.append({"prompt": base, "chosen": best[1], "rejected": worst[1],
                          "images": [image_of(row["messages"][1])]})
        print(f"{done} episodes run, {len(pairs)} pairs", flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "dpo.jsonl").write_text("\n".join(json.dumps(pair) for pair in pairs) + "\n")
    print(f"{len(pairs)} pairs", flush=True)


if __name__ == "__main__":
    main()
