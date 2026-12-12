"""Let the model try a pick more than once, from what the last attempt did.

The model answers a pixel, the lab reports how far the jaws ended and whether the cube
rose, and the next turn carries that state and the new frame. Three turns at most, and
the loop stops the moment the cube is held. The per-turn rows say whether the model's
pixel moves toward the cube or repeats itself.

    ./.venv/bin/python tools/multiturn_pick.py --lab http://127.0.0.1:8092
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.agent_lab import LabClient
from tools.test_contract import prepare
from vla.policy import VlmPolicy
from vla.primitives import messages, parse_primitive

COLOURS = ("red", "green", "blue", "yellow")


def ask(policy, frame, task, state, think: bool) -> str:
    conversation = messages(task, np.asarray(state["joints"], dtype=float),
                            float(state.get("grip") or 0.0),
                            float(state.get("roll") or 0.0),
                            str(state.get("message") or ""), think=think)
    return policy([frame], conversation, max_new_tokens=512)


def cube_z(state: dict, name: str) -> float | None:
    point = (state.get("cubes_world") or {}).get(name)
    return None if point is None else 1000.0 * float(point[2])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lab", default="http://127.0.0.1:8092")
    parser.add_argument("--model", default="styal/pointing-halo-multiturn-1e-merged")
    parser.add_argument("--seeds", default="2,3,4,8")
    parser.add_argument("--turns", type=int, default=3)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", default="data/multiturn-pick")
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    lab = LabClient(args.lab)
    policy = VlmPolicy(args.model, device=args.device, max_new_tokens=512)
    rows = []
    for seed in [int(s) for s in args.seeds.split(",") if s.strip()]:
        state, frame = prepare(lab, seed)
        for colour in COLOURS:
            name = f"{colour}_cube"
            start = cube_z(state, name)
            truth = (state.get("cubes") or {}).get(colour)
            turns = []
            for turn in range(1, args.turns + 1):
                answer = ask(policy, frame, f"pick the {colour} cube", state,
                             think=turn == 1)
                parsed = parse_primitive(answer)
                if not (parsed.usable and parsed.primitive.action == "pick"):
                    turns.append({"turn": turn, "usable": False,
                                  "answer": answer.strip()[:160]})
                    break
                pixel = list(parsed.primitive.object)
                result = lab.act("pick", *pixel)
                state = lab.state()
                z = cube_z(state, name)
                rise = None if (z is None or start is None) else round(z - start, 1)
                error = (None if truth is None
                         else round(float(np.linalg.norm(
                             np.array(pixel, dtype=float) - np.array(truth, dtype=float))), 1))
                turns.append({"turn": turn, "pixel": pixel, "error_px": error,
                              "rise_mm": rise, "message": result.get("message")})
                if rise is not None and rise >= 40:
                    break
                if rise is not None and rise < -100:
                    break
                frame = lab.render_frame()
            rows.append({"seed": seed, "colour": colour, "turns": turns})
            print(seed, colour, turns, flush=True)

    (out / "rows.json").write_text(json.dumps({"model": args.model, "rows": rows}, indent=1) + "\n")
    for limit in range(1, args.turns + 1):
        good = sum(1 for row in rows
                   if any((t.get("rise_mm") or 0) >= 40 for t in row["turns"][:limit]))
        print(f"within {limit} turn(s): {good}/{len(rows)}", flush=True)


if __name__ == "__main__":
    main()
