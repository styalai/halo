"""Drive a running `calib_lab` page with a vision-language model.

The lab owns MuJoCo and the browser. This process only reads its latest frame and state,
asks the model for one primitive, and posts the primitive back to `/primitive`. The arm
therefore moves live in the browser while the model thinks in another process.

    ./.venv/bin/python tools/calib_lab.py --port 8092
    ./.venv/bin/python tools/policy_client.py --url http://127.0.0.1:8092 \
        --task "touch the green cube" --turns 3

The first decision gets a short thinking pass; later decisions use the fast budget.
`--fast-only` skips the thinking pass.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from io import BytesIO
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image

from vla.policy import VlmPolicy
from vla.primitives import messages, parse_primitive

TRACE = Path(__file__).resolve().parents[1] / "data" / "primitive-policy-client.jsonl"


def get_json(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=10) as response:
        return json.load(response)


def get_image(url: str) -> Image.Image:
    with urllib.request.urlopen(url, timeout=10) as response:
        return Image.open(BytesIO(response.read())).convert("RGB")


def post_json(url: str, payload: dict) -> dict:
    request = urllib.request.Request(
        url, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


def wait_for_control(url: str, timeout: float = 120.0) -> dict:
    deadline = time.perf_counter() + timeout
    tried_camera = False
    while time.perf_counter() < deadline:
        state = get_json(f"{url}/state")
        if state.get("mode") == "control" and state.get("solved"):
            return state
        if not tried_camera:
            post_json(f"{url}/loadcamera", {})
            tried_camera = True
        time.sleep(0.5)
    raise SystemExit("the lab is not in control mode with a solved camera")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8092")
    parser.add_argument("--model", default="mistralai/Ministral-3-3B-Reasoning-2512")
    parser.add_argument("--task", default="touch the green cube")
    parser.add_argument("--turns", type=int, default=3)
    parser.add_argument("--max-new-tokens", type=int, default=192)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--fast-only", action="store_true",
                        help="skip the thinking pass on the first decision")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    state = wait_for_control(args.url)
    print(f"lab ready: {state.get('message')}", flush=True)
    print(f"loading {args.model} ...", flush=True)
    started = time.perf_counter()
    policy = VlmPolicy(args.model, max_new_tokens=args.max_new_tokens, dtype=args.dtype)
    image_processor = getattr(policy.processor, "image_processor", None)
    if image_processor is not None and hasattr(image_processor, "size"):
        image_processor.size = {"longest_edge": args.image_size}
    print(f"loaded in {time.perf_counter() - started:.1f} s", flush=True)

    TRACE.parent.mkdir(parents=True, exist_ok=True)
    first = not args.fast_only
    for turn in range(1, args.turns + 1):
        state = get_json(f"{args.url}/state")
        image = get_image(f"{args.url}/frame.png")
        last = state.get("message", "")
        if state.get("grasp") and state["grasp"] not in last:
            last += f" | {state['grasp']}"
        previous = ""
        action = state.get("model_action") or {}
        if action.get("object"):
            previous = (f"Previous answer: {action.get('action')} at "
                        f"[{action['object'][0]}, {action['object'][1]}].")
        think = first
        conversation = messages(args.task, state["joints"], state["grip"],
                                state["roll"], last, think=think,
                                previous=previous)
        started = time.perf_counter()
        answer = policy([image], conversation,
                        max_new_tokens=512 if think else args.max_new_tokens)
        elapsed = time.perf_counter() - started
        parsed = parse_primitive(answer)
        if think and not parsed.usable:
            print(f"first thinking answer incomplete: {parsed.error}", flush=True)
            conversation = messages(args.task, state["joints"], state["grip"],
                                    state["roll"], last, think=False,
                                    previous=previous)
            answer = policy([image], conversation,
                            max_new_tokens=args.max_new_tokens)
            parsed = parse_primitive(answer)
            elapsed = time.perf_counter() - started
        first = False
        print(f"\nturn {turn}: {elapsed:.1f} s", flush=True)
        print(answer.strip()[:1000], flush=True)
        record = {"turn": turn, "task": args.task, "answer": answer,
                  "seconds": round(elapsed, 2), "error": parsed.error}
        if not parsed.usable:
            print(f"not executable: {parsed.error}", flush=True)
        else:
            primitive = parsed.primitive
            print(f"execute: {primitive.as_object()}", flush=True)
            record.update({"primitive": primitive.as_object()})
            if not args.dry_run:
                before = state.get("message")
                result = post_json(f"{args.url}/primitive", primitive.as_object())
                time.sleep(0.5)          # the main loop applies the queued command
                deadline = time.perf_counter() + 40.0
                while ((result.get("moving") or result.get("message") == before)
                       and time.perf_counter() < deadline):
                    time.sleep(0.2)
                    result = get_json(f"{args.url}/state")
                record["result"] = result.get("message")
                print(f"result: {result.get('message')}", flush=True)
        with TRACE.open("a") as stream:
            stream.write(json.dumps(record) + "\n")
        if args.dry_run:
            break
    print(f"\ntrace: {TRACE}", flush=True)


if __name__ == "__main__":
    main()
