"""Score the description adapter on scenes it has never seen, one question at a time.

The training loss cannot answer the question this corpus exists for: most tokens of an
answer are the shared skeleton, so a wrong depth word costs a handful of tokens and barely
moves the loss. This asks each kind of question on its own and counts the answers, with a
confusion matrix for depth — a model that says "at middle distance" to everything is then
visible on the first line instead of hidden in an average.

Held-out scenes are drawn from seeds the build never used (`--seed 5000`), built by the
same code that made the training pictures.

    ./.venv/bin/python tools/score_descriptions.py --path styal/so101-visual-basics-lora \
        --scenes 40 --out data/describe/score.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mj import props
from mj.scene import Scene
from robot.model import arm_state
from tools.make_descriptions import jaws3_of, place, sample_pose
from vla import describe

BANDS = ("close", "middle", "far")
SIDES = ("left", "right", "ahead")


def build_scene(seed: int, arm, size: int):
    """A held-out scene: same builder as the training pictures, seeds never used there."""
    scene = Scene(seed=seed, varied=True)
    scene.reset(seed)
    rng = np.random.default_rng(seed)
    scene.jitter_view(rng)
    props.recolour_arm(scene, rng)
    shown, box = place(scene, rng, 4)
    joints, grip = sample_pose(arm, rng, avoid=[(p["x"], p["y"]) for p in shown])
    scene.set_joints(joints, grip)
    scene.control(0.6)
    jaws = jaws3_of(scene, arm)
    image = Image.fromarray(scene.render(size=640, axes=True)).resize(
        (size, size), Image.LANCZOS)
    return shown, box, jaws, image


def ask(policy, image, question: str) -> str:
    conversation = [{"role": "user", "content": [
        {"type": "image"}, {"type": "text", "text": question}]}]
    return policy([image], conversation).strip()


def parse_side(text: str) -> str | None:
    low = text.lower()
    left, right = low.find("left"), low.find("right")
    if left < 0 and right < 0:
        return "ahead" if ("ahead" in low or "in line" in low or "front" in low) else None
    if left < 0:
        return "right"
    if right < 0:
        return "left"
    return "left" if left < right else "right"


def parse_reference(text: str) -> str | None:
    low = text.lower()
    if "base" in low or "foot" in low:
        return "base"
    if "gripper" in low or "jaw" in low:
        return "gripper"
    return None


def parse_band(text: str, reference: str | None) -> str | None:
    """The band the answer states, matched against the phrases the corpus uses."""
    low = text.lower()
    pools = describe.BASE_BAND if reference == "base" else describe.GRIPPER_BAND
    hits = {band: sum(1 for phrase in phrases if phrase.lower() in low)
            for band, phrases in pools.items()}
    best = max(hits, key=lambda band: hits[band])
    if hits[best]:
        return best
    if "close" in low or "near" in low:
        return "close"
    if "middle" in low or "halfway" in low:
        return "middle"
    if "far" in low or "long way" in low:
        return "far"
    return None


def truth_band(prop: dict, jaws, reference: str) -> str:
    if reference == "base":
        return describe.band(describe.from_base(prop), describe.BASE_CLOSE, describe.BASE_MIDDLE)
    return describe.band(describe.from_gripper(prop, jaws), describe.GRIPPER_CLOSE,
                         describe.GRIPPER_MIDDLE)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", default="styal/so101-visual-basics-lora")
    parser.add_argument("--scenes", type=int, default=40)
    parser.add_argument("--seed", type=int, default=5000, help="held-out scenes start here")
    parser.add_argument("--size", type=int, default=320)
    parser.add_argument("--out", default="data/describe/score.json")
    args = parser.parse_args()

    from vla.policy import VlmPolicy

    print(f"loading {args.path} ...", flush=True)
    policy = VlmPolicy(args.path, max_new_tokens=64)
    arm = arm_state()
    rng = np.random.default_rng(args.seed)

    side_hits = side_total = 0
    depth_hits = depth_total = 0
    confusion = Counter()
    count_hits = count_total = 0
    size_hits = size_total = 0
    compare_hits = compare_total = 0
    diff_hits = diff_total = 0
    same_hits = same_total = 0
    jaw_hits = jaw_total = 0
    jaw_confusion = Counter()
    misses: list[dict] = []

    for index in range(args.scenes):
        seed = args.seed + index
        shown, box, jaws, image = build_scene(seed, arm, args.size)

        for prop in rng.choice(len(shown), size=min(2, len(shown)), replace=False):
            asked = shown[int(prop)]
            answer = ask(policy, image, str(rng.choice(describe.POSITION_Q)).format(
                the=describe.the_thing(asked)))
            truth = describe.side_of(asked, jaws)
            said = parse_side(answer)
            side_total += 1
            if said == truth:
                side_hits += 1
            else:
                misses.append({"kind": "side", "seed": seed, "truth": truth,
                               "said": said, "answer": answer})

            reference = parse_reference(answer) or "base"
            true_band = truth_band(asked, jaws, reference)
            said_band = parse_band(answer, reference)
            depth_total += 1
            if said_band == true_band:
                depth_hits += 1
            confusion[(true_band, said_band or "unparsed")] += 1
            if said_band != true_band:
                misses.append({"kind": "depth", "seed": seed, "reference": reference,
                               "truth": true_band, "said": said_band, "answer": answer})

        first, second = (shown[i] for i in rng.choice(len(shown), size=2, replace=False))
        answer = ask(policy, image, f"Which is nearer the gripper, "
                                    f"{describe.the_thing(first)} or {describe.the_thing(second)}?")
        nearer = first if describe.from_gripper(first, jaws) < describe.from_gripper(second, jaws) else second
        compare_total += 1
        close_band = describe.band(describe.from_gripper(nearer, jaws), describe.GRIPPER_CLOSE,
                                   describe.GRIPPER_MIDDLE)
        far_band = describe.band(describe.from_gripper(
            second if nearer is first else first, jaws), describe.GRIPPER_CLOSE,
            describe.GRIPPER_MIDDLE)
        low = answer.lower()
        named = low.find(describe.the_thing(nearer))
        other = describe.the_thing(second if nearer is first else first)
        wrong = low.find(other)
        hit = named >= 0 and (wrong < 0 or named <= wrong)
        if close_band != far_band:
            diff_total += 1
            diff_hits += hit
        else:
            same_total += 1
            same_hits += hit
        if hit:
            compare_hits += 1
        else:
            misses.append({"kind": "compare", "seed": seed,
                           "truth": describe.the_thing(nearer), "answer": answer})

        answer = ask(policy, image, "How high are the jaws?")
        jaw_total += 1
        true_height = describe.height_band(jaws[2])
        said_height = next((word for word in ("low", "middle", "high") if word in answer.lower()),
                           "unparsed")
        jaw_confusion[(true_height, said_height)] += 1
        if said_height == true_height:
            jaw_hits += 1
        else:
            misses.append({"kind": "jaw", "seed": seed, "truth": true_height,
                           "said": said_height, "answer": answer})

        shape = str(rng.choice(sorted({p["shape"] for p in shown})))
        answer = ask(policy, image, str(rng.choice(describe.COUNT_Q)).format(shape=shape))
        count_total += 1
        if describe.NUMBER[len([p for p in shown if p["shape"] == shape])].lower() in answer.lower():
            count_hits += 1
        else:
            misses.append({"kind": "count", "seed": seed,
                           "truth": describe.NUMBER[len([p for p in shown if p["shape"] == shape])],
                           "answer": answer})

        # Asked, not confirmed: a yes/no probe let the model agree with the question and
        # score 50% while affirming sizes that were not on the table.
        probe = shown[int(rng.integers(len(shown)))]
        answer = ask(policy, image, str(rng.choice(describe.SIZE_Q)).format(
            the=describe.the_thing(probe)))
        size_total += 1
        said_size = next((word for word in ("small", "medium", "large")
                          if word in answer.lower()), None)
        if said_size == probe["size"]:
            size_hits += 1
        else:
            misses.append({"kind": "size", "seed": seed, "truth": probe["size"],
                           "said": said_size, "answer": answer})
        print(f"  scene {seed}: {side_hits}/{side_total} side, {depth_hits}/{depth_total} depth",
              flush=True)

    report = {
        "path": args.path, "scenes": args.scenes, "seed": args.seed,
        "side": {"hit": side_hits, "n": side_total},
        "depth": {"hit": depth_hits, "n": depth_total},
        "count": {"hit": count_hits, "n": count_total},
        "size": {"hit": size_hits, "n": size_total},
        "compare": {"hit": compare_hits, "n": compare_total,
                    "different_band": {"hit": diff_hits, "n": diff_total},
                    "same_band": {"hit": same_hits, "n": same_total}},
        "jaw_height": {"hit": jaw_hits, "n": jaw_total},
        "confusion": [{"truth": t, "said": s, "n": n} for (t, s), n in sorted(confusion.items())],
        "misses": misses[:40],
    }
    target = ROOT / args.out
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=1))

    print(f"\nside      {side_hits}/{side_total}   {100 * side_hits / max(side_total, 1):.0f}%")
    print(f"depth     {depth_hits}/{depth_total}   {100 * depth_hits / max(depth_total, 1):.0f}%")
    print(f"count     {count_hits}/{count_total}")
    print(f"size      {size_hits}/{size_total}")
    print(f"compare   {compare_hits}/{compare_total}  "
          f"(different band {diff_hits}/{diff_total}, same band {same_hits}/{same_total})")
    print(f"jaw hi    {jaw_hits}/{jaw_total}")
    print("\ndepth confusion (rows truth, columns said):")
    said_labels = BANDS + ("unparsed",)
    print(f"{'':10}" + "".join(f"{label:>10}" for label in said_labels))
    for truth in BANDS:
        row = [confusion[(truth, said)] for said in said_labels]
        print(f"{truth:10}" + "".join(f"{value:>10}" for value in row))
    print("\njaw height confusion (rows truth):")
    heights = ("low", "middle", "high")
    print(f"{'':10}" + "".join(f"{label:>10}" for label in heights + ("unparsed",)))
    for truth in heights:
        row = [jaw_confusion[(truth, said)] for said in heights + ("unparsed",)]
        print(f"{truth:10}" + "".join(f"{value:>10}" for value in row))
    print(f"\nwrote {target}")


if __name__ == "__main__":
    main()
