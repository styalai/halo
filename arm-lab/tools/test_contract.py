# /// script
# dependencies = [
#   "torch",
#   "torchvision",
#   "transformers>=5.0",
#   "peft>=0.15",
#   "accelerate",
#   "pillow",
#   "huggingface_hub",
# ]
# ///
"""Ask the model for the full primitive contract, over many tasks, and count successes.

The contract is the model's own answer: {"action": "pick", "object": [u, v]}. This asks
for it on a fixed batch of tasks, executes what parses, and reports how often the answer
was usable and how often the action then passed its measured test.

    ./.venv/bin/python tools/test_contract.py --trials 12
    open data/contract-test/index.html
"""

from __future__ import annotations

import argparse
import html
import json
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from PIL import Image
from io import BytesIO

from tools.agent_lab import LabClient, act_best, passed
from vla.policy import VlmPolicy
from vla.primitives import messages, parse_primitive

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "contract-test"
SIZE = 640


DIRECTIONS = ("left", "right", "near", "far")


def batch() -> list[dict]:
    """The 12-task default covers every action, including three pushes.

    The old order spent its first twelve trials on touch, pick and go, so a default run
    never exercised push at all. Each of the first three colours contributes one task per
    action and one push direction; the remaining twelve tasks extend the same grid.
    """
    colours = ("red", "green", "blue", "yellow")
    tasks, pushed = [], set()
    for index, colour in enumerate(colours[:3]):
        for action in ("touch", "pick", "go"):
            tasks.append({"task": f"{action} the {colour} cube", "action": action,
                          "colour": colour})
        direction = DIRECTIONS[index]
        tasks.append({"task": f"push the {colour} cube {direction}",
                      "action": "push", "colour": colour, "direction": direction})
        pushed.add((colour, direction))
    for action in ("touch", "pick", "go"):
        tasks.append({"task": f"{action} the yellow cube", "action": action,
                      "colour": "yellow"})
    for colour in colours[:3]:
        for direction in DIRECTIONS:
            if (colour, direction) in pushed:
                continue
            tasks.append({"task": f"push the {colour} cube {direction}",
                          "action": "push", "colour": colour, "direction": direction})
    return tasks


def side_of(object_px, toward) -> str | None:
    """Which way the destination sits from the object, in picture terms."""
    if toward is None:
        return None
    du = float(toward[0]) - float(object_px[0])
    dv = float(toward[1]) - float(object_px[1])
    if max(abs(du), abs(dv)) < 25.0:
        return None
    if abs(du) >= abs(dv):
        return "left" if du < 0 else "right"
    return "near" if dv > 0 else "far"


def ask(policy, image: Image.Image, task: str, state: dict, think: bool = True) -> str:
    conversation = messages(task, np.asarray(state["joints"], dtype=float),
                            float(state.get("grip") or 0.0), float(state.get("roll") or 0.0),
                            str(state.get("message") or ""), think=think)
    return policy([image], conversation, max_new_tokens=512 if think else 96)


def reachable_tasks(lab: LabClient, tasks: list[dict]) -> tuple[list[dict], list[dict]]:
    """Split the tasks into the ones the arm can plan and the ones it cannot.

    Two seed-2 green pushes are refused by the controller even from the true pixels,
    so the old default scored them as model failures. A task the arm cannot plan is
    not the model's. The scene is reset first, because the loop starts every task from
    the reset pose and the plan depends on where the arm stands.
    """
    lab.reset_scene()
    time.sleep(1.0)
    kept, dropped = [], []
    for item in tasks:
        if item["action"] != "push":
            kept.append(item)
            continue
        cubes = lab.state().get("cubes", {})
        if item["colour"] not in cubes:
            dropped.append(item)
            continue
        object_pixel = cubes[item["colour"]]
        toward = lab._post("/toward", {"u": object_pixel[0], "v": object_pixel[1],
                                       "direction": item["direction"]}).get("toward")
        if toward is None:
            dropped.append(item)
            continue
        plan = lab._post("/plan", {"primitive": {"action": "push",
                                                 "object": object_pixel,
                                                 "toward": toward}})
        (kept if plan.get("ok") else dropped).append(item)
    return kept, dropped


UNREACHABLE = "greatest reach on that line is short"


def summarise(rows: list[dict]) -> dict:
    usable = sum(1 for row in rows if row["usable"])
    unreachable = sum(1 for row in rows if row.get("unreachable"))
    scored = [row for row in rows if not row.get("unreachable")]
    good = sum(1 for row in scored if row["success"])
    return {"trials": len(rows), "usable": usable, "unreachable": unreachable,
            "scored": len(scored), "success": good,
            "usable_pct": round(100.0 * usable / len(rows), 1),
            "success_pct": round(100.0 * good / len(scored), 1) if scored else 0.0}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=24,
                        help="Number of tasks; the default runs the full 24-task contract.")
    parser.add_argument("--kind", choices=("all", "push"), default="all",
                        help="all: touch, pick and go; push: the four directions only")
    parser.add_argument("--lab", default="http://127.0.0.1:8092")
    parser.add_argument("--model", default="mistralai/Ministral-3-3B-Reasoning-2512")
    parser.add_argument("--adapter", default="styal/visual-pointing-lora-v3")
    parser.add_argument("--out", default=str(OUT))
    parser.add_argument("--device", default=None)
    parser.add_argument("--no-think", dest="think", action="store_false",
                        help="skip the thinking block the lab asks for on the first decision")
    args = parser.parse_args()
    device = args.device
    if device is None:
        import torch

        device = "cuda" if torch.cuda.is_available() else "mps"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    lab = LabClient(args.lab)
    state = lab.state()
    if not state.get("solved"):
        lab._post("/loadcamera", {})
        state = lab.state()
    if state.get("mode") != "control":
        lab._post("/mode", {"mode": "control"})
        state = lab.state()
    print(f"lab solved {state.get('solved')}, mode {state.get('mode')}", flush=True)

    policy = VlmPolicy(args.adapter, device=device, max_new_tokens=96)
    tasks = batch()
    if args.kind == "push":
        tasks = [item for item in tasks if item["action"] == "push"]
        tasks = reachable_tasks(lab, tasks)
        print(f"{len(tasks)} push tasks are reachable with true pixels", flush=True)
    tasks = tasks[: args.trials]
    rows = []
    for index, item in enumerate(tasks):
        lab.reset_scene()
        time.sleep(1.0)
        state = lab.state()
        image = lab.frame()
        answer = ask(policy, image, item["task"], state, think=args.think)
        parsed = parse_primitive(answer)
        if args.think and not parsed.usable:
            answer += "\n[retry without thinking]\n" + ask(policy, image, item["task"],
                                                          state, think=False)
            parsed = parse_primitive(answer.split("[retry without thinking]")[-1])
        row = {"index": index, **item, "answer": answer.strip()[:200],
               "usable": parsed.usable, "error": parsed.error,
               "truth": state.get("cubes"), "state": state,
               "primitive": None, "result": None, "success": None}
        print(f"\n{index + 1:2d}/{len(tasks)} {item['task']!r}")
        print(f"   answer {answer.strip()[:120]!r}")
        if parsed.usable:
            primitive = parsed.primitive.as_object()
            row["primitive"] = primitive
            if item["action"] == "push":
                row["side"] = side_of(primitive["object"], primitive.get("toward"))
                row["side_ok"] = row["side"] == item.get("direction")
            result = act_best(lab, primitive["action"], primitive["object"][0],
                              primitive["object"][1], primitive.get("toward"))
            row["result"] = result
            row["success"] = passed(result, primitive["action"])
            row["unreachable"] = UNREACHABLE in str(result.get("message") or "")
            if item["action"] == "push":
                row["success"] = bool(row["success"] and row.get("side_ok"))
            print(f"   {primitive} -> {result.get('message')} "
                  f"({'pass' if row['success'] else 'fail'}"
                  f"{', unreachable' if row['unreachable'] else ''})", flush=True)
        else:
            row["success"] = False
            row["unreachable"] = False
            print(f"   not usable: {parsed.error}", flush=True)
        row["image"] = f"trial-{index + 1:02d}.jpg"
        image.save(out / row["image"], quality=90)
        rows.append(row)

    summary = summarise(rows)
    (out / "rows.json").write_text(json.dumps({"adapter": args.adapter, "summary": summary,
                                               "rows": rows}, indent=1) + "\n")
    (out / "index.html").write_text(page(rows, summary, args.adapter))
    print(f"\n{summary}", flush=True)
    print(f"open {out / 'index.html'}", flush=True)


def page(rows: list[dict], summary: dict, adapter: str) -> str:
    cards = []
    for row in rows:
        mark = "ok" if row["success"] else "bad"
        primitive = html.escape(json.dumps(row["primitive"] or row["error"]))
        result = html.escape(str((row["result"] or {}).get("message") or ""))
        cards.append(f"""
<article class="{mark}">
  <img src="{html.escape(row['image'])}" alt="">
  <div class="body">
    <div class="task">{html.escape(row['task'])}</div>
    <code>{primitive}</code>
    <p>{result}</p>
  </div>
</article>""")
    return f"""<!doctype html>
<meta charset="utf-8">
<title>full contract test</title>
<style>
 body {{ margin:0; background:#0d0f14; color:#d8dee9; font:13px/1.5 system-ui,sans-serif; }}
 header {{ padding:20px 24px; border-bottom:1px solid #232838; }}
 h1 {{ margin:0 0 6px; font-size:19px; }}
 header p {{ color:#9aa3b8; margin:3px 0; }}
 main {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(300px,1fr)); gap:16px;
   padding:18px 24px 40px; }}
 article {{ border:1px solid #232a35; border-radius:10px; overflow:hidden; background:#151a22; }}
 article.ok {{ border-color:#2f6f4a; }}
 article.bad {{ border-color:#7a2b3a; }}
 img {{ display:block; width:100%; height:auto; }}
 .body {{ padding:8px 12px 12px; }}
 .task {{ font-weight:600; margin-bottom:6px; }}
 code {{ display:block; color:#ffd400; font-size:11px; word-break:break-all; }}
 p {{ margin:6px 0 0; color:#9aa3b8; font-size:11px; }}
</style>
<header>
  <h1>full contract test</h1>
  <p>{html.escape(adapter)} · {summary['trials']} tasks ·
     usable {summary['usable']} ({summary['usable_pct']}%) ·
     passed {summary['success']} ({summary['success_pct']}%)</p>
</header>
<main>{''.join(cards)}</main>
"""


if __name__ == "__main__":
    main()
