"""Closed loop: can the policy touch the object it is told to touch?

The training loss cannot answer this — the model can write a perfect-looking waypoint and
still miss the object by 4 cm. So this runs the policy for real: one picture and one state
per turn, the waypoint it answers with is executed, and success is measured as the
fingertip's distance to the named object's surface.

    ./.venv/bin/python tools/score_touch.py --path styal/so101-touch-lora --episodes 20
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mj.executor import MujocoArm
from robot.control import Executor
from robot.kinematics import ready_q
from robot.model import arm_state
from tools.record_touch import FAR_SHARE, Recorder, extent_of, gap_of
from vla import touch
from vla.parse import parse_answer

SUCCESS = 0.010          # fingertip within 1 cm of the surface counts as a touch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", default="styal/so101-touch-lora")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=900000, help="held-out scenes start here")
    parser.add_argument("--turns", type=int, default=4)
    parser.add_argument("--out", default="data/touch/score.json")
    args = parser.parse_args()

    from vla.policy import VlmPolicy

    print(f"loading {args.path} ...", flush=True)
    policy = VlmPolicy(args.path, max_new_tokens=120)
    arm = arm_state()
    recorder = Recorder(arm, ROOT / "data/touch", 320, fault_share=0.0)
    scene = recorder.scene
    results, first_turn, parsed_ok, answered = [], [], 0, 0

    for index in range(args.episodes):
        seed = args.seed + index
        rng = np.random.default_rng(seed)
        scene.reset(seed)
        scene.jitter_view(rng)
        import mj.props as props

        props.recolour_arm(scene, rng)
        scene.set_joints(np.clip(ready_q(arm) + rng.uniform(-0.15, 0.15, len(arm.axes)),
                                 arm.limits[:, 0], arm.limits[:, 1]), 0.0)
        scene.control(1.2)
        mujoco.mj_forward(scene.model, scene.data)

        shape = str(rng.choice(props.SHAPES))
        colour = str(rng.choice(list(props.COLOURS)))
        far = bool(rng.random() < FAR_SHARE)
        placed = recorder.place(rng, (shape, colour), far)
        if placed is None:
            continue
        data, scale, size_word = placed
        centre, extent = data["centre"], data["extent"]
        task = touch.instruction(rng, size_word, colour, shape)
        executor = Executor(MujocoArm(scene, arm), arm)

        last = "ok"
        touched_at = None
        gap = gap_of(recorder.tip(), centre, extent)
        for turn in range(args.turns):
            picture = recorder.picture()
            conversation = [{"role": "user", "content": [
                {"type": "image"},
                {"type": "text", "text": f"Task: {task}\n{recorder.state(last)}"}]}]
            answer = policy([picture], conversation)
            answered += 1
            parsed = parse_answer(answer)
            if not parsed.usable:
                last = "the answer had no waypoint in it"
                continue
            parsed_ok += 1
            playback = executor.play(executor.plan(parsed))
            last = playback.last
            gap = gap_of(recorder.tip(), centre, extent)
            if gap <= SUCCESS:
                touched_at = turn + 1
                break

        first_turn.append(gap)
        results.append({"seed": seed, "task": task, "turns": touched_at, "gap": gap,
                        "far": far})
        state = f"touch on turn {touched_at}" if touched_at else f"missed, {1e3 * gap:.0f} mm"
        print(f"  {seed}  {task:<40} {state}", flush=True)

    hits = [r for r in results if r["turns"]]
    target = ROOT / args.out
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps({"path": args.path, "episodes": len(results),
                                  "hit": len(hits), "parsed": parsed_ok,
                                  "answered": answered, "results": results}, indent=1))
    print(f"\ntouched {len(hits)}/{len(results)}  "
          f"({100 * len(hits) / max(len(results), 1):.0f}%)")
    print(f"waypoint in the answer: {parsed_ok}/{answered}")
    if hits:
        print(f"turns used: {[r['turns'] for r in hits]}")
        print(f"median final gap when missed: "
              f"{1e3 * float(np.median([r['gap'] for r in results if not r['turns']])):.0f} mm")
    print(f"wrote {target}")


if __name__ == "__main__":
    main()
