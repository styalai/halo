"""Sample a group of primitive candidates, score them in simulation, execute the best.

This is a pre-GRPO improvement loop. For each frame the model writes several candidate
actions. The simulator labels score them by distance from the intended cube, the best
candidate moves the arm, and every candidate and reward is written to
`data/improve/groups.jsonl`. The group file is the input GRPO needs: several answers to
one state with relative rewards.

    ./.venv/bin/python tools/improve_primitive.py \
        --task "touch the green cube" --samples 8 --turns 3

The scorer uses simulator state. That is correct for collecting training data; it is not
part of the deployed policy.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from io import BytesIO
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from PIL import Image

from tools.calib_lab import Lab, draw_model_marker
from tools.try_primitive_policy import auto_calibrate
from vla.policy import VlmPolicy
from vla.primitives import messages, parse_primitive

COLOURS = ("red", "green", "blue", "yellow")
OUT = Path(__file__).resolve().parents[1] / "data" / "improve"


def colours_in(text: str) -> list[str]:
    low = text.lower()
    return [colour for _, colour in sorted(
        (low.find(colour), colour) for colour in COLOURS if colour in low)]


def expected_action(task: str) -> str:
    low = task.lower()
    for action in ("pick", "push", "go", "touch"):
        if action in low:
            return action
    return "touch"


def refine(primitive, task: str, lab: Lab, radius: int = 220,
           step: int = 12) -> tuple[object, float, str]:
    """Search pixel offsets around a model candidate using simulator labels.

    This is for data collection only: the deployed policy gets the model's own pixel.
    The coarse grid finds the cube, then a fine grid centres it.
    """
    best, best_reward, best_note = primitive, score(primitive, task, lab)[0], ""
    for size, stride in ((radius, step), (12, 3)):
        centre = best.object
        for du in range(-size, size + 1, stride):
            for dv in range(-size, size + 1, stride):
                candidate = type(primitive)(primitive.action,
                                            (centre[0] + du, centre[1] + dv),
                                            primitive.toward)
                reward, note = score(candidate, task, lab)
                if reward > best_reward:
                    best, best_reward, best_note = candidate, reward, note
        radius, step = 12, 3
    return best, best_reward, best_note or score(best, task, lab)[1]


def score(primitive, task: str, lab: Lab) -> tuple[float, str]:
    """Negative distance from the named cube, with a large wrong-action penalty."""
    wanted = colours_in(task)
    cubes = {name: np.asarray(point, dtype=float)
             for name, point in lab.scene.state().cubes.items()
             if name.endswith("_cube")}
    target_name = f"{wanted[0]}_cube" if wanted and f"{wanted[0]}_cube" in cubes else None
    point = lab.bench_point(*primitive.object)
    if point is None:
        return -10.0, "object pixel misses the bench"
    if target_name is not None:
        distance = float(np.linalg.norm(point - cubes[target_name]))
    else:
        distance = min(float(np.linalg.norm(point - cube)) for cube in cubes.values())
    penalty = 0.0 if primitive.action == expected_action(task) else 1.0
    note = f"{distance * 1000:.0f} mm from {target_name or 'nearest cube'}"
    if primitive.action == "push" and primitive.toward is not None:
        goal = lab.bench_point(*primitive.toward)
        if goal is not None and len(wanted) > 1 and f"{wanted[1]}_cube" in cubes:
            distance += float(np.linalg.norm(goal - cubes[f"{wanted[1]}_cube"]))
            note += f", goal {distance * 1000:.0f} mm total"
    return -(distance + penalty), note


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default="touch the green cube")
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--turns", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=192)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--no-refine", dest="refine", action="store_false",
                        help="execute the best model candidate without pixel refinement")
    parser.add_argument("--model", default="mistralai/Ministral-3-3B-Reasoning-2512")
    args = parser.parse_args()

    lab = Lab(args.seed, persist=True)
    if not lab.load():
        lab.persist = False
        auto_calibrate(lab)
    print(f"lab ready: {lab.message}", flush=True)
    policy = VlmPolicy(args.model, max_new_tokens=args.max_new_tokens, dtype="bfloat16")
    processor = getattr(policy.processor, "image_processor", None)
    if processor is not None and hasattr(processor, "size"):
        processor.size = {"longest_edge": 640}
    OUT.mkdir(parents=True, exist_ok=True)
    previous = None
    for turn in range(1, args.turns + 1):
        lab.render()
        image = Image.open(BytesIO(lab.frame)).convert("RGB")
        if previous is not None:
            draw_model_marker(image, previous.object)
        joints = lab.scene.joints()[:5].astype(np.float64)
        grip = lab.measured_grip()
        roll = float(lab.scene.joints()[4])
        previous_text = (f"Previous answer: {previous.action} at "
                         f"[{previous.object[0]:.0f}, {previous.object[1]:.0f}]."
                         if previous is not None else "")
        conversation = messages(args.task, joints, grip, roll, lab.message,
                                marked=previous is not None, previous=previous_text)
        candidates = []
        for index in range(args.samples):
            answer = policy([image], conversation, do_sample=True,
                            temperature=args.temperature,
                            max_new_tokens=args.max_new_tokens)
            parsed = parse_primitive(answer)
            if not parsed.usable:
                continue
            reward, note = score(parsed.primitive, args.task, lab)
            candidates.append({"answer": answer, "primitive": parsed.primitive.as_object(),
                               "reward": round(float(reward), 4), "note": note})
        if not candidates:
            print(f"turn {turn}: no executable candidate", flush=True)
            continue
        candidates.sort(key=lambda row: row["reward"], reverse=True)
        best = candidates[0]
        primitive = parse_primitive(best["answer"]).primitive
        image_path = OUT / f"turn-{turn:03d}.png"
        image.save(image_path)
        print(f"\nturn {turn}: best {best['primitive']} {best['note']}", flush=True)
        for row in candidates[:4]:
            print(f"  {row['reward']:+.3f}  {row['primitive']}  {row['note']}", flush=True)
        chosen = primitive
        refined = None
        if args.refine:
            chosen, reward, note = refine(primitive, args.task, lab)
            refined = {"primitive": chosen.as_object(), "reward": round(float(reward), 4),
                       "note": note}
            print(f"refined: {chosen.as_object()} {note}", flush=True)
        lab.command(chosen.action, *chosen.object, toward=chosen.toward)
        lab.settle(limit=30)
        print(f"result: {lab.message}", flush=True)
        with (OUT / "groups.jsonl").open("a") as stream:
            stream.write(json.dumps({
                "turn": turn, "task": args.task, "image": str(image_path),
                "previous": previous_text, "candidates": candidates,
                "best": best["primitive"], "refined": refined,
                "result": lab.message,
            }) + "\n")
        previous = chosen
        time.sleep(0.3)


if __name__ == "__main__":
    main()
