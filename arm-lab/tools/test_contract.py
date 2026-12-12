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
    ./.venv/bin/python tools/test_contract.py --seeds 2,3,4,8 --labs \
        http://127.0.0.1:8092,http://127.0.0.1:8093,http://127.0.0.1:8094,http://127.0.0.1:8095
    open data/contract-test/index.html

With several labs the answers are computed once from the first lab's reset frame, then
the tasks execute in parallel, one lab each. Start each lab with its own lock file:
`ARM_LAB_LOCK=/tmp/arm_lab_<port>.pid python tools/calib_lab.py --port <port>`.
"""

from __future__ import annotations

import argparse
import html
import json
import sys
import threading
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
    return policy([image], conversation, max_new_tokens=512)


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
PROGRESS_LOCK = threading.Lock()
PROGRESS = {"done": 0, "total": 0}


def summarise(rows: list[dict]) -> dict:
    usable = sum(1 for row in rows if row["usable"])
    unreachable = sum(1 for row in rows if row.get("unreachable"))
    scored = [row for row in rows if not row.get("unreachable")]
    good = sum(1 for row in scored if row["success"])
    return {"trials": len(rows), "usable": usable, "unreachable": unreachable,
            "scored": len(scored), "success": good,
            "usable_pct": round(100.0 * usable / len(rows), 1),
            "success_pct": round(100.0 * good / len(scored), 1) if scored else 0.0}


def prepare(lab: LabClient, seed: int | None = None) -> tuple[dict, Image.Image]:
    """Move the lab to `seed`, load the camera, control mode and the reset pose.

    Returns the reset state and the frame from *before* the reset. The caller waits for
    a frame that differs from it: the renderer runs on the lab's own thread, and on a
    software renderer it can take longer than a fixed sleep, so `lab.frame()` right
    after a reset can still show the previous scene. Two seeds then answer the same
    picture, which is a bench bug, not a model result.
    """
    if seed is not None:
        lab._post("/seed", {"seed": int(seed)})
    state = lab.state()
    if not state.get("solved"):
        lab._post("/loadcamera", {})
        state = lab.state()
    if state.get("mode") != "control":
        lab._post("/mode", {"mode": "control"})
        state = lab.state()
    before = lab.frame()
    lab.reset_scene()
    time.sleep(1.0)
    return lab.state(), before


def fresh_frame(lab: LabClient, before: Image.Image, timeout: float = 20.0) -> Image.Image:
    """The reset scene as rendered, not the frame that was on screen before it."""
    deadline = time.time() + timeout
    last = None
    stable = 0
    while time.time() < deadline:
        frame = lab.frame()
        if frame.tobytes() == before.tobytes():
            last, stable = None, 0
            time.sleep(0.1)
            continue
        if last is not None and frame.tobytes() == last.tobytes():
            stable += 1
            if stable >= 2:
                return frame
        else:
            stable = 0
        last = frame
        time.sleep(0.1)
    return last or lab.frame()


def run_task(lab: LabClient, seed: int, index: int, total: int, item: dict,
             answer: str, image: Image.Image, out: Path) -> dict:
    """Execute one answered task on this lab and return its row."""
    lab.reset_scene()
    time.sleep(1.0)
    state = lab.state()
    parsed = parse_primitive(answer)
    row = {"seed": seed, "index": index, **item, "answer": answer.strip()[:200],
           "usable": parsed.usable, "error": parsed.error,
           "truth": state.get("cubes"), "state": state,
           "primitive": None, "result": None, "success": None}
    with PROGRESS_LOCK:
        PROGRESS["done"] += 1
        done = PROGRESS["done"]
    port = lab.base.rsplit(":", 1)[-1]
    print(f"\n{done}/{PROGRESS['total']} · seed {seed} · task {index + 1}/{total} "
          f"· lab {port} · {item['task']!r}", flush=True)
    print(f"   answer {answer.strip()[:120]!r}", flush=True)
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
    row["image"] = f"trial-s{seed}-{index + 1:02d}.jpg"
    image.save(out / row["image"], quality=90)
    return row


def prepare_context(lab: LabClient, seed: int, args) -> tuple[dict, Image.Image, list[dict]]:
    """The reset state, frame and task list for one scene seed, captured before any arm work."""
    state, before = prepare(lab, seed)
    tasks = batch()
    if args.kind == "push":
        tasks = [item for item in tasks if item["action"] == "push"]
        tasks, dropped = reachable_tasks(lab, tasks)
        print(f"seed {seed}: {len(tasks)} push tasks reachable, "
              f"{len(dropped)} dropped", flush=True)
    elif args.kind == "pick":
        tasks = [item for item in tasks if item["action"] == "pick"]
        print(f"seed {seed}: {len(tasks)} pick tasks", flush=True)
    tasks = tasks[: args.trials]
    return state, fresh_frame(lab, before), tasks


def answers_for(context: tuple[dict, Image.Image, list[dict]], policy,
                args) -> list[str]:
    """Answer a seed's tasks, batched many prompts per forward."""
    state, image, tasks = context
    joints = np.asarray(state["joints"], dtype=float)
    grip = float(state.get("grip") or 0.0)
    roll = float(state.get("roll") or 0.0)
    last = str(state.get("message") or "")
    chunk = max(1, int(args.batch))
    answers: list[str] = []
    for start in range(0, len(tasks), chunk):
        part = tasks[start:start + chunk]
        conversations = [messages(item["task"], joints, grip, roll, last,
                                  think=args.think) for item in part]
        answers.extend(policy.batch(
            [([image], conversation) for conversation in conversations],
            # The model writes a think block before the JSON whether or not the prompt
            # asks for one, so 96 tokens cut every answer off inside the JSON. A cap is
            # not a length: generation stops at the end of the answer.
            max_new_tokens=512))
    retry = [index for index, answer in enumerate(answers)
             if args.think and not parse_primitive(answer).usable]
    if retry:
        conversations = [messages(tasks[index]["task"], joints, grip, roll, last,
                                  think=False) for index in retry]
        texts = policy.batch([([image], conversation) for conversation in conversations],
                             max_new_tokens=512)
        for index, text in zip(retry, texts):
            answers[index] = text
    return answers


def execute_seed(seed: int, context: tuple[dict, Image.Image, list[dict]],
                 answers: list[str], labs: list[LabClient], out: Path) -> list[dict]:
    """Run one seed's answered tasks, spread across the labs in parallel."""
    _state, image, tasks = context
    for lab in labs:
        prepare(lab, seed)
    rows: list[dict | None] = [None] * len(tasks)
    assignments: list[list[tuple[int, dict, str]]] = [[] for _ in labs]
    for index, (item, answer) in enumerate(zip(tasks, answers)):
        assignments[index % len(labs)].append((index, item, answer))

    def worker(lab: LabClient, jobs: list[tuple[int, dict, str]]) -> None:
        for index, item, answer in jobs:
            rows[index] = run_task(lab, seed, index, len(tasks), item, answer,
                                   image, out)

    threads = [threading.Thread(target=worker, args=(lab, jobs))
               for lab, jobs in zip(labs, assignments)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return [row for row in rows if row is not None]
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=24,
                        help="Number of tasks per seed; the default runs the full 24-task contract.")
    parser.add_argument("--seeds", default="2,3,4,8",
                        help="comma-separated scene seeds, one full batch each; 3, 4 and 8 "
                             "have every cube within 1 mm of the fixed-tip reach")
    parser.add_argument("--kind", choices=("all", "push", "pick"), default="all",
                        help="all: touch, pick and go; push: the four directions only; "
                             "pick: the pick tasks only")
    parser.add_argument("--lab", default="http://127.0.0.1:8092")
    parser.add_argument("--labs", default="",
                        help="comma-separated lab URLs; tasks run in parallel, one per lab. "
                             "Answers are computed once per seed from the first lab's frame.")
    parser.add_argument("--model", default="mistralai/Ministral-3-3B-Reasoning-2512")
    parser.add_argument("--adapter", default="styal/visual-pointing-lora-v3")
    parser.add_argument("--out", default=str(OUT))
    parser.add_argument("--device", default=None)
    parser.add_argument("--batch", type=int, default=16,
                        help="prompts per model forward; 1 falls back to one at a time")
    parser.add_argument("--no-think", dest="think", action="store_false",
                        help="skip the thinking block the lab asks for on the first decision")
    args = parser.parse_args()
    device = args.device
    if device is None:
        import torch

        device = "cuda" if torch.cuda.is_available() else "mps"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    seeds = [int(seed) for seed in args.seeds.split(",") if seed.strip()]
    urls = [url.strip() for url in (args.labs or args.lab).split(",") if url.strip()]
    labs = [LabClient(url) for url in urls]
    print(f"{len(labs)} lab(s), {len(seeds)} seed(s): " + ", ".join(urls), flush=True)

    policy = VlmPolicy(args.adapter, device=device, max_new_tokens=512)
    contexts = [(seed,) + prepare_context(labs[0], seed, args) for seed in seeds]
    PROGRESS["total"] = sum(len(context[3]) for context in contexts)
    answers = answers_for(contexts[0][1:], policy, args)
    all_rows: list[dict] = []
    per_seed: dict[int, dict] = {}
    # GPU and labs overlap: while one seed's tasks run on the four labs, the next
    # seed's answers are generated in one batched forward.
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=1) as executor:
        for position, (seed, state, image, tasks) in enumerate(contexts):
            future = executor.submit(execute_seed, seed, (state, image, tasks),
                                     answers, labs, out)
            if position + 1 < len(contexts):
                answers = answers_for(contexts[position + 1][1:], policy, args)
            rows = future.result()
            per_seed[seed] = summarise(rows)
            print(f"seed {seed}: {per_seed[seed]}", flush=True)
            all_rows.extend(rows)

    summary = summarise(all_rows)
    (out / "rows.json").write_text(json.dumps(
        {"adapter": args.adapter, "seeds": seeds, "summary": summary,
         "per_seed": {str(seed): value for seed, value in per_seed.items()},
         "rows": all_rows}, indent=1) + "\n")
    (out / "index.html").write_text(page(all_rows, summary, args.adapter))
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
