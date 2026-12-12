"""Ask the model to orient the wrist, then pick, and compare it with a flat wrist.

The pick closes on the cube only when the jaw axis is on a face. The model can answer a
`jaw` primitive with an absolute roll, so this asks it to orient, executes that, and
then asks for the pick. Each cube is also picked with the roll at zero, so the two are
measured on the same scene.

    ./.venv/bin/python tools/jaw_pick.py --lab http://127.0.0.1:8092 --seeds 2,3,4,8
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


def ask(policy, frame, task, state) -> str:
    conversation = messages(task, np.asarray(state["joints"], dtype=float),
                            float(state.get("grip") or 0.0),
                            float(state.get("roll") or 0.0),
                            str(state.get("message") or ""), think=False)
    return policy([frame], conversation, max_new_tokens=512)


def rise(lab: LabClient, name: str, before: float) -> float:
    state = lab.state()
    point = (state.get("cubes_world") or {}).get(name)
    return None if point is None else round(1000.0 * (float(point[2]) - before), 1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lab", default="http://127.0.0.1:8092")
    parser.add_argument("--model", default="styal/pointing-halo-multiturn-1e-merged")
    parser.add_argument("--seeds", default="2,3,4,8")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", default="data/jaw-pick")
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
            before = 1000.0 * float((state.get("cubes_world") or {})[name][2])

            # (a) the wrist flat, as the current pick does
            lab._post("/primitive", {"action": "jaw", "closed": False, "rotation": 0.0})
            answer = ask(policy, frame, f"pick the {colour} cube", state)
            parsed = parse_primitive(answer)
            flat = {"usable": parsed.usable, "answer": answer.strip()[:160]}
            if parsed.usable and parsed.primitive.action == "pick":
                result = lab.act("pick", *parsed.primitive.object)
                flat["pixel"] = list(parsed.primitive.object)
                flat["rise_mm"] = rise(lab, name, before)
                flat["message"] = result.get("message")
            rows.append({"seed": seed, "colour": colour, "arm": "flat", **flat})

            # (b) ask the model to orient first, then pick
            state, frame = prepare(lab, seed)
            answer = ask(policy, frame, f"adjust the jaws to grab the {colour} cube", state)
            parsed = parse_primitive(answer)
            jaw = {"usable": parsed.usable, "answer": answer.strip()[:160]}
            if parsed.usable and parsed.primitive.action == "jaw":
                jaw["rotation"] = parsed.primitive.rotation
                lab._post("/primitive", {"action": "jaw", "closed": False,
                                         "rotation": parsed.primitive.rotation})
                answer = ask(policy, frame, f"pick the {colour} cube", state)
                pick = parse_primitive(answer)
                if pick.usable and pick.primitive.action == "pick":
                    result = lab.act("pick", *pick.primitive.object)
                    jaw["pixel"] = list(pick.primitive.object)
                    jaw["rise_mm"] = rise(lab, name, before)
                    jaw["message"] = result.get("message")
            rows.append({"seed": seed, "colour": colour, "arm": "model_jaw", **jaw})
            print(seed, colour, rows[-2].get("rise_mm"), rows[-1].get("rotation"),
                  rows[-1].get("rise_mm"), flush=True)

    (out / "rows.json").write_text(json.dumps({"model": args.model, "rows": rows}, indent=1) + "\n")
    flat = [r for r in rows if r["arm"] == "flat" and (r.get("rise_mm") or 0) >= 40]
    model = [r for r in rows if r["arm"] == "model_jaw" and (r.get("rise_mm") or 0) >= 40]
    print(f"flat {len(flat)}/{len(rows)//2} | model jaw {len(model)}/{len(rows)//2}")


if __name__ == "__main__":
    main()
