"""Can the model tell that something is in the jaws, from the picture alone?

Two frames, same arm pose, same joints, same grip, identical text. Only the cube moves:
once into the jaws, once off the bench. If the answers do not differ, the model is reading
the state line, not the image.

    python tools/eval_holding.py --model styal/pointing-halo-multiturn-1e-merged \
        --seeds 2,3,4,8 --out /tmp/holding
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from tools.calib_lab import HOVER_Z, Lab
from vla.policy import VlmPolicy
from vla.primitives import messages, parse_primitive

SIZE = 640
# Neutral: it says nothing about whether anything is held, which is the whole point.
LAST = "control: ready"


def holding_frame(lab: Lab, name: str, cube: np.ndarray):
    """The cube in the jaws, and the same arm with the cube taken away."""
    lab.reset_scene()
    lab.set_mode("control")
    lift = np.asarray(cube, dtype=float).copy()
    lift[2] = HOVER_Z
    q, _fraction = lab.solve_fixed(lift, seed=lab.q[:5])
    q = np.asarray(q, dtype=float)
    if float(np.linalg.norm(lab.fixed_tip(q) - lift)) > 0.020:
        return None, None
    lab.q = q.copy()
    lab.target_q = q.copy()
    lab.grip = 1.0
    lab.target_grip = 1.0
    lab.scene.set_joints(lab.q, 1.0)
    lab._follow_held = lambda: None          # keep the pose, move the cube by hand

    # render() hands back a reusable buffer: without a copy both frames are the same array
    lab.scene.set_body_position(name, lab.fixed_tip())
    full = np.asarray(lab.scene.render(camera="front", size=SIZE, axes=True)).copy()
    lab.scene.set_body_position(name, np.array([6.0, 6.0, -6.0]))
    empty = np.asarray(lab.scene.render(camera="front", size=SIZE, axes=True)).copy()
    return full, empty


def ask(policy, image, joints, grip, roll) -> str:
    conversation = messages("continue with the plan", joints, grip, roll, LAST, think=False)
    return policy([image], conversation, max_new_tokens=512)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--seeds", default="2,3,4,8")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    policy = VlmPolicy(args.model, device=args.device, max_new_tokens=512)
    from PIL import Image

    rows = []
    for seed in [int(x) for x in args.seeds.split(",")]:
        lab = Lab(seed, persist=True)   # load() shows the props; persist=False leaves them invisible
        lab.load()
        lab.reset_scene()
        cubes = lab.scene.state().cubes
        for name, cube in cubes.items():
            built = holding_frame(lab, name, cube)
            if built[0] is None:
                continue
            full, empty = built
            joints = np.asarray(lab.q[:5], dtype=float)
            roll = float(lab.q[4])
            for label, picture in (("holding", full), ("empty", empty)):
                answer = ask(policy, Image.fromarray(picture), joints, 1.0, roll)
                parsed = parse_primitive(answer)
                rows.append({"seed": seed, "object": name, "case": label,
                             "answer": parsed.primitive.action if parsed.usable else None,
                             "usable": parsed.usable})
        print(f"seed {seed}: {len(rows)} answers so far", flush=True)

    def share(case: str, action: str) -> float:
        part = [r for r in rows if r["case"] == case]
        return 100.0 * sum(r["answer"] == action for r in part) / max(1, len(part))

    holding = [r for r in rows if r["case"] == "holding"]
    empty = [r for r in rows if r["case"] == "empty"]
    places = share("holding", "place")
    picks = share("empty", "pick")
    same = sum(1 for a, b in zip(holding, empty) if a["answer"] == b["answer"])
    result = {
        "model": args.model,
        "pairs": len(holding),
        "usable_pct": round(100 * statistics.mean([r["usable"] for r in rows]), 1) if rows else None,
        "holding_answered_place_pct": round(places, 1),
        "empty_answered_pick_pct": round(picks, 1),
        "pairs_with_identical_answer": same,
        "identical_pct": round(100 * same / max(1, len(holding)), 1),
        "blind_accuracy_pct": round((places + picks) / 2, 1),
        "answers": rows,
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "answers"}, indent=1), flush=True)


if __name__ == "__main__":
    main()
