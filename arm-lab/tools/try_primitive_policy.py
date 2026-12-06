"""Run a vision-language model against the MuJoCo lab through the primitive contract.

The model gets one picture and the measured arm state, and answers with an action and
pixels. The lab executes that primitive and the loop starts again. This is the headless
counterpart of clicking in `calib_lab.py`.

    ./.venv/bin/python tools/try_primitive_policy.py \
        --model mistralai/Ministral-3-3B-Reasoning-2512 --turns 3

A saved `data/camera.json` is used when it loads. In a fresh simulation-only checkout the
tool calibrates from the simulator's own fingertip positions, prints that it did so, and
does not write the camera back.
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

from tools import calib_lab
from vla.policy import VlmPolicy
from vla.primitives import messages, parse_primitive

TRACE = Path(__file__).resolve().parents[1] / "data" / "primitive-policy.jsonl"


def auto_calibrate(lab: calib_lab.Lab) -> None:
    """Calibrate from simulator truth, for a simulation smoke test only."""
    for _ in range(len(lab.poses)):
        lab.settle()
        actual = lab.scene.joints()[:5].copy()
        grip = lab.measured_grip()
        lab.served = (actual, grip)
        pixel = lab.scene.project(np.array([lab.tip(grip, actual)]),
                                  name="front", size=640)[0]
        lab.click(*pixel)
    lab.settle()
    if lab.mode != "control":
        lab.set_mode("control")
    print(f"simulator calibration: {lab.held_error:.2f} px held-out, "
          f"{lab.centre_error:.1f} mm centre", flush=True)


def make_lab(seed: int, use_saved: bool) -> calib_lab.Lab:
    lab = calib_lab.Lab(seed, persist=use_saved)
    if use_saved and lab.load():
        print(f"using saved camera: {lab.message}", flush=True)
        return lab
    lab.persist = False                 # do not overwrite a real camera with the smoke one
    auto_calibrate(lab)
    return lab


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="mistralai/Ministral-3-3B-Reasoning-2512")
    parser.add_argument("--task", default="touch the red cube")
    parser.add_argument("--turns", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--image-size", type=int, default=640,
                        help="longest image edge; 640 gives about 529 vision tokens")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--no-saved-camera", action="store_true")
    parser.add_argument("--dry-run", action="store_true",
                        help="load the model and make one decision without moving")
    args = parser.parse_args()

    lab = make_lab(args.seed, not args.no_saved_camera)
    print(f"loading {args.model} ...", flush=True)
    started = time.perf_counter()
    policy = VlmPolicy(args.model, max_new_tokens=args.max_new_tokens, dtype=args.dtype)
    image_processor = getattr(policy.processor, "image_processor", None)
    if image_processor is not None and hasattr(image_processor, "size"):
        image_processor.size = {"longest_edge": args.image_size}
    print(f"loaded in {time.perf_counter() - started:.1f} s, "
          f"vision edge {args.image_size}", flush=True)

    TRACE.parent.mkdir(parents=True, exist_ok=True)
    for turn in range(1, args.turns + 1):
        lab.render()
        image = Image.open(BytesIO(lab.frame)).convert("RGB")
        joints = lab.scene.joints()[:5].astype(np.float64)
        grip = lab.measured_grip()
        roll = float(lab.scene.joints()[4])
        conversation = messages(args.task, joints, grip, roll, lab.message)
        started = time.perf_counter()
        answer = policy([image], conversation)
        elapsed = time.perf_counter() - started
        parsed = parse_primitive(answer)
        print(f"\nturn {turn}: {elapsed:.1f} s", flush=True)
        print(answer.strip()[:1200], flush=True)
        record = {"turn": turn, "task": args.task, "answer": answer,
                  "seconds": round(elapsed, 2), "error": parsed.error}
        if not parsed.usable:
            print(f"not executable: {parsed.error}", flush=True)
        else:
            primitive = parsed.primitive
            record["primitive"] = primitive.as_object()
            print(f"execute: {primitive.as_object()}", flush=True)
            if not args.dry_run:
                lab.command(primitive.action, *primitive.object, toward=primitive.toward)
                lab.settle(limit=30)
                record["result"] = lab.message
                print(f"result: {lab.message}", flush=True)
        with TRACE.open("a") as stream:
            stream.write(json.dumps(record) + "\n")
        if args.dry_run:
            break
    print(f"\ntrace: {TRACE}", flush=True)


if __name__ == "__main__":
    main()
