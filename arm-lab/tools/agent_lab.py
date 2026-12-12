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
"""A reasoning loop with tools: the model looks, acts, reads the numbers, and corrects.

One base model serves both roles, because 17 GB cannot hold two. With the LoRA adapter
on it answers a pixel; with the adapter off it is the reasoning model that chooses the
next tool. Nothing is trained here: the loop is prompt, tools and feedback.

The arm runs in the lab on http://127.0.0.1:8092, which must be in control mode with a
solved camera.

    ./.venv/bin/python tools/agent_lab.py --task "grab the red cube" --turns 10
    open data/agent-log/index.html
"""

from __future__ import annotations

import argparse
import base64
import html
import io
import json
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from PIL import Image, ImageDraw

from tools.answer_formats import format_for, parse, system_prompt
from vla.primitives import intent_of

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "agent-log"
SIZE = 640
POINT_SYSTEM = system_prompt(format_for(5), 0)

SYSTEM = """You drive a SO-101 arm with tools. One fixed camera looks at a bench with cubes
and a box. Every turn you get one picture. The red cross marks your last pixel.

Answer with exactly one JSON object and nothing else:

{{"tool": "point", "task": "red cube"}}
{{"tool": "act", "action": "{action}", "u": 530, "v": 363}}
{{"tool": "nudge", "du": 20, "dv": 8}}
{{"tool": "search"}}
{{"tool": "done", "said": "<one short sentence>"}}

This task needs action "{action}".
- Call point once, then act on the pixel it returned. Never call point twice in a row.
- act tries four nearby offsets itself when the first misses, and reports whether it
  recovered. Read `contact_mm` and the jaws percentage in the result.
- nudge acts at your last pixel plus (du, dv): du positive is right, dv positive is
  down.
- pick worked when the jaws stopped below 90% closed and the tip is within 12 mm of a
  cube. Above 90% or further away means the jaws closed on nothing.
- touch worked at 28 mm or less.
- push needs a destination: {{"tool": "act", "action": "push", "u": 530, "v": 363,
  "toward": [600, 380]}} where toward is beyond the object.
- Do not use action "go" unless the task says hover, and never act twice on the same
  pixel.
- Stop with done when it worked, or after two searches.
"""


# --- the model, with and without the adapter --------------------------------------------

class Dual:
    """One base model, two jobs: pointer with the adapter, reasoner without it."""

    def __init__(self, model: str, adapter: str, device: str) -> None:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.torch = torch
        self.device = device
        self.processor = AutoProcessor.from_pretrained(model, fix_mistral_regex=True)
        self.processor.image_processor.size = {"longest_edge": SIZE}
        self.tokenizer = self.processor.tokenizer
        base = AutoModelForImageTextToText.from_pretrained(
            model, dtype=torch.bfloat16, low_cpu_mem_usage=True).to(device)
        self.model = PeftModel.from_pretrained(base, adapter).eval()

    def generate(self, image: Image.Image, conversation: list[dict],
                 adapter: bool, max_new_tokens: int) -> str:
        text = self.processor.apply_chat_template(
            conversation, add_generation_prompt=True, tokenize=False)
        inputs = self.processor(text=[text], images=[image], return_tensors="pt").to(
            self.device)
        options = dict(max_new_tokens=max_new_tokens, do_sample=False)
        with self.torch.no_grad():
            if adapter:
                output = self.model.generate(**inputs, **options)
            else:
                with self.model.disable_adapter():
                    output = self.model.generate(**inputs, **options)
        return self.tokenizer.decode(output[0, inputs["input_ids"].shape[1]:],
                                     skip_special_tokens=True)


# --- the lab, over HTTP ------------------------------------------------------------------

class LabClient:
    def __init__(self, base: str) -> None:
        self.base = base.rstrip("/")

    def _post(self, path: str, body: dict, timeout: float = 120) -> dict:
        request = urllib.request.Request(
            self.base + path, data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"}, method="POST")
        return json.load(urllib.request.urlopen(request, timeout=timeout))

    def state(self) -> dict:
        return json.load(urllib.request.urlopen(self.base + "/state", timeout=30))

    def frame(self) -> Image.Image:
        raw = urllib.request.urlopen(self.base + "/frame.png", timeout=30).read()
        return Image.open(io.BytesIO(raw)).convert("RGB")

    def render_frame(self) -> Image.Image:
        """Ask the lab to render now and return that frame, not the last one on disk."""
        request = urllib.request.Request(self.base + "/render", data=b"{}", method="POST")
        raw = urllib.request.urlopen(request, timeout=30).read()
        return Image.open(io.BytesIO(raw)).convert("RGB")

    def reset_scene(self) -> None:
        """Restore the fixed-seed bench and ready pose between independent tasks."""
        self._post("/reset_scene", {})

    def act(self, action: str, u: int, v: int, toward=None) -> dict:
        primitive = {"action": action, "object": [int(u), int(v)]}
        if toward is not None:
            primitive["toward"] = [int(toward[0]), int(toward[1])]
        before = self.state().get("message")
        self._post("/primitive", primitive)
        deadline = time.time() + 90
        while time.time() < deadline:
            state = self.state()
            moved = state.get("message") != before
            settled = not state.get("moving")
            measured = (state.get("closed_pct") is not None if action == "pick"
                        else state.get("push_moved_mm") is not None if action == "push"
                        else state.get("contact_mm") is not None)
            message_now = str(state.get("message") or "")
            # A push that never reached the cube reports why, and produces no movement;
            # waiting for a measurement it will never have costs the whole timeout.
            push_failed = (action == "push" and message_now.startswith("push:")
                           and not message_now.startswith("push: moved"))
            if moved and settled and (measured or action == "go" or push_failed):
                if action != "go":
                    time.sleep(0.3)      # let the final message replace the interim one
                    state = self.state()
                # The simulator keeps a previous action's measurements in its state. A
                # message that did not produce one must not inherit it: a failed push
                # would otherwise report the last successful push's distance as a pass.
                message = str(state.get("message") or "")
                closed = state.get("closed_pct")
                contact = state.get("contact_mm")
                push_moved = state.get("push_moved_mm")
                push_off = state.get("push_off_mm")
                held = bool(state.get("held"))
                # A held pick reports "holding the ... cube", not "pick: ...", and the
                # numbers that prove the grasp were being thrown away on that branch:
                # six real grasps in sixteen reached the bench as contact=None.
                if action == "pick" and not (message.startswith("pick:") or held):
                    closed = contact = None
                elif action == "touch" and not message.startswith("touch:"):
                    contact = None
                elif action == "push" and not message.startswith("push: moved"):
                    push_moved = push_off = None
                return {"message": message,
                        "closed_pct": closed,
                        "contact_mm": contact,
                        "push_moved_mm": push_moved,
                        "push_off_mm": push_off,
                        "held": held,
                        "grasp": state.get("grasp")}
            time.sleep(0.4)
        return {"message": self.state().get("message"), "timeout": True}


def passed(result: dict, action: str) -> bool:
    """The same test the loop uses, from measured numbers only."""
    if result.get("error"):
        return False
    if action == "pick":
        # A pick means the jaws took the cube and lifted it. Contact and closure stay in
        # the row for the log, but they cannot decide it: at HOLD_GRIP the jaws reach the
        # same 73% with a 30 mm cube between them as with nothing at all.
        if "held" in result:
            return bool(result["held"])
        return str(result.get("message") or "").startswith("holding the")
    if action == "touch":
        near = result.get("contact_mm")
        return near is not None and near <= 28.0
    if action == "push":
        moved = result.get("push_moved_mm")
        off = result.get("push_off_mm")
        return moved is not None and moved >= 10.0 and (off is None or off <= 10.0)
    return True


SEARCH_OFFSETS = ((18, 0), (-18, 0), (0, 18), (0, -18))


def _miss_penalty(result: dict, action: str) -> tuple[float, ...]:
    """Lower is better: the measured quantity the action's gate reads, never a stale field."""
    if action == "push":
        moved = result.get("push_moved_mm")
        if moved is None:
            return (float("inf"), float("inf"))
        return (float(result.get("push_off_mm") or 1e9), -float(moved))
    near = result.get("contact_mm")
    return (float(near) if near is not None else float("inf"),)


def act_best(lab: LabClient, action: str, u: int, v: int, toward=None) -> dict:
    """Act, and on a measured miss try the four neighbours and keep the best result.

    A 3B reasoner cannot steer pixels from a distance it cannot see changing. The
    geometry can, so the primitive absorbs the local search and reports what it found.

    A pick is measured once, on the model's own pixel. Its gripper closes on the cube
    only within about one pixel and the model misses by a dozen, so a search cannot
    recover it; it only multiplied every row by twenty-five and turned a four-minute
    bench into a half-hour one.
    """
    first = lab.act(action, u, v, toward)
    if first.get("error") or passed(first, action) or action in ("go", "pick"):
        first["tried"] = [(0, 0)]
        return first
    best, best_offset, tried = first, (0, 0), [(0, 0)]
    for du, dv in SEARCH_OFFSETS:
        moved = (int(u + du), int(v + dv))
        if not (0 <= moved[0] < 640 and 0 <= moved[1] < 640):
            continue
        result = lab.act(action, moved[0], moved[1], toward)
        tried.append((du, dv))
        if passed(result, action):
            result["recovered"] = [moved[0], moved[1]]
            result["tried"] = tried
            return result
        if _miss_penalty(result, action) < _miss_penalty(best, action):
            best, best_offset = result, (du, dv)
    best["tried"] = tried
    best["best_offset"] = list(best_offset)
    return best


def marked(image: Image.Image, pixel) -> Image.Image:
    """The frame with the last attempt drawn on it, which is the correction signal."""
    copy = image.copy()
    if pixel is None:
        return copy
    u, v = float(pixel[0]), float(pixel[1])
    draw = ImageDraw.Draw(copy)
    draw.ellipse((u - 12, v - 12, u + 12, v + 12), outline=(255, 45, 85), width=3)
    draw.line((u - 9, v, u + 9, v), fill=(255, 45, 85), width=2)
    draw.line((u, v - 9, u, v + 9), fill=(255, 45, 85), width=2)
    return copy


def tool_call(text: str) -> dict | None:
    """The first JSON object in the answer that names a tool."""
    decoder = json.JSONDecoder()
    for start, char in enumerate(text):
        if char != "{":
            continue
        try:
            data, _ = decoder.raw_decode(text[start:])
        except (ValueError, TypeError, json.JSONDecodeError):
            continue
        if isinstance(data, dict) and "tool" in data:
            return data
    return None


def run_scripted(task: str, turns: int, lab: LabClient, dual: Dual, log: dict) -> None:
    """The same loop with the pointer in the control seat and the numbers deciding.

    The task's verb picks the action, the pointer picks the pixel, the action retries
    nearby offsets, and the measurement decides whether to go again. No language model
    chooses anything, which is the only way it works today: the 3B reasoning base
    copies the example nudge and does not read the distances.
    """
    action = intent_of(task)
    if action == "push":
        print("push needs a destination pixel; run it from the lab page", flush=True)
        log["turns"].append({"turn": 0, "result": "push needs a destination"})
        return
    for attempt in range(turns):
        clean = lab.frame()
        if action == "pick":
            point = ask_point(dual, clean, task)
        else:
            point = ask_point(dual, clean, task)
        entry = {"turn": attempt + 1, "action": action, "point": point}
        print(f"\nturn {attempt + 1}: point {point}", flush=True)
        if point is None:
            entry["result"] = "no pixel"
            log["turns"].append(entry)
            break
        result = act_best(lab, action, point[0], point[1])
        entry["result"] = result
        entry["image"] = save(clean, OUT / f"turn-{attempt + 1:02d}.jpg")
        log["turns"].append(entry)
        print(f"  act {action} {point} -> {result.get('message')}", flush=True)
        if passed(result, action):
            log["done"] = True
            log["result"] = result.get("message")
            print(f"  success by measurement: {result.get('message')}", flush=True)
            break
    log["driver"] = "scripted"


def run(task: str, turns: int, lab: LabClient, dual: Dual, log: dict) -> None:
    wanted_action = intent_of(task)
    system = SYSTEM.format(action=wanted_action)
    transcript = f"Task: {task}"
    last_pixel = None
    pending = None
    for turn in range(turns):
        clean = lab.frame()
        reason_image = marked(clean, last_pixel)
        conversation = [
            {"role": "system", "content": [{"type": "text", "text": system}]},
            {"role": "user", "content": [
                {"type": "image"},
                {"type": "text", "text": f"Turn {turn + 1}.\n{transcript}"},
            ]},
        ]
        answer = dual.generate(reason_image, conversation, adapter=False,
                               max_new_tokens=220)
        call = tool_call(answer)
        entry = {"turn": turn + 1, "answer": answer.strip()[:300], "call": call}
        print(f"\nturn {turn + 1}: {answer.strip()[:200]}", flush=True)
        if call is None:
            entry["result"] = "not a tool call"
            log["turns"].append(entry)
            break
        tool = str(call.get("tool", "")).lower()
        if tool == "done":
            entry["result"] = call.get("said", "done")
            print(f"  done: {entry['result']}", flush=True)
            log["turns"].append(entry)
            log["done"] = True
            break
        if tool == "point":
            if pending is not None:
                entry["result"] = f"already had {pending}, told to act"
                transcript += f"\nYou already have {pending}. Call act now."
                print(f"  repeated point; nudged to act {pending}", flush=True)
                log["turns"].append(entry)
                continue
            wanted = str(call.get("task", task))
            point = ask_point(dual, clean, wanted)
            entry["point"] = point
            print(f"  point({wanted!r}) -> {point}", flush=True)
            pending = point
            transcript += (f"\npoint({wanted!r}) -> {point}\n"
                           f"Use this pixel now: "
                           f'{{"tool": "act", "action": "{wanted_action}", '
                           f'"u": {point[0] if point else 0}, '
                           f'"v": {point[1] if point else 0}}}')
            log["turns"].append(entry)
            continue
        if tool == "search":
            if last_pixel is None:
                entry["result"] = "no pixel to search around"
                transcript += "\nThere is no pixel yet. Call point first."
                log["turns"].append(entry)
                continue
            probes = []
            for du, dv in ((0, 0), (18, 0), (-18, 0), (0, 18), (0, -18)):
                u, v = int(last_pixel[0] + du), int(last_pixel[1] + dv)
                if not (0 <= u < 640 and 0 <= v < 640):
                    continue
                result = lab.act(wanted_action, u, v)
                probes.append({"du": du, "dv": dv, "u": u, "v": v,
                               "contact_mm": result.get("contact_mm"),
                               "closed_pct": result.get("closed_pct")})
            scored = [item for item in probes if item["contact_mm"] is not None]
            entry["probes"] = probes
            if not scored:
                entry["result"] = "no distances"
                transcript += "\nThe search returned no distances."
                log["turns"].append(entry)
                continue
            best = min(scored, key=lambda item: item["contact_mm"])
            entry["best"] = best
            lines = ", ".join(f"({p['du']:+d},{p['dv']:+d}) {p['contact_mm']:.0f} mm"
                              for p in probes)
            transcript += (f"\nsearch around [{last_pixel[0]}, {last_pixel[1]}]: {lines}"
                           f"\nThe best offset is ({best['du']:+d}, {best['dv']:+d}) at "
                           f"{best['contact_mm']:.0f} mm. Act there.")
            print(f"  search: {lines}", flush=True)
            print(f"  best ({best['du']:+d},{best['dv']:+d}) {best['contact_mm']:.0f} mm",
                  flush=True)
            log["turns"].append(entry)
            continue
        if tool in ("act", "nudge"):
            action = str(call.get("action", wanted_action)).lower()
            if action == "go" and wanted_action != "go":
                entry["result"] = f"refused go, the task needs {wanted_action}"
                transcript += f"\ngo only hovers. Call act with action {wanted_action}."
                print("  refused go", flush=True)
                log["turns"].append(entry)
                continue
            if tool == "nudge":
                if last_pixel is None:
                    entry["result"] = "no pixel to nudge from"
                    transcript += "\nThere is no pixel yet. Call point first."
                    log["turns"].append(entry)
                    continue
                u = int(last_pixel[0] + int(call.get("du", 0)))
                v = int(last_pixel[1] + int(call.get("dv", 0)))
            else:
                u, v = int(call.get("u", -1)), int(call.get("v", -1))
            if (u, v) == last_pixel:
                entry["result"] = f"refused a repeat of [{u}, {v}]"
                transcript += (f"\nYou already tried [{u}, {v}]. Call nudge with a "
                               "different du or dv.")
                print("  refused a repeated pixel", flush=True)
                log["turns"].append(entry)
                continue
            toward = call.get("toward")
            last_pixel = (u, v)
            pending = None
            result = act_best(lab, action, u, v, toward)
            entry["action"] = {"action": action, "u": u, "v": v, "toward": toward}
            entry["result"] = result
            print(f"  act {action} [{u}, {v}] -> {result.get('message')}", flush=True)
            transcript += (f"\nact {action} at [{u}, {v}] -> {result.get('message')}"
                           f" (jaws {result.get('closed_pct')}%, "
                           f"{result.get('contact_mm')} mm from the nearest cube)")
            entry["image"] = save(clean, OUT / f"turn-{turn + 1:02d}.jpg")
            log["turns"].append(entry)
            if passed(result, action):
                log["done"] = True
                log["result"] = result.get("message")
                print(f"  success by measurement: {result.get('message')}", flush=True)
                break
            continue
        entry["result"] = f"unknown tool {tool}"
        log["turns"].append(entry)
        break


def ask_point(dual: Dual, image: Image.Image, task: str) -> list | None:
    conversation = [
        {"role": "system", "content": [{"type": "text", "text": POINT_SYSTEM}]},
        {"role": "user", "content": [
            {"type": "image"},
            {"type": "text", "text": "Task: point to " + task},
        ]},
    ]
    answer = dual.generate(image, conversation, adapter=True, max_new_tokens=48)
    point = parse(answer, "col")
    return None if point is None else [int(round(point[0])), int(round(point[1]))]


def save(image: Image.Image, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, quality=90)
    return path.name


def page(log: dict, task: str) -> str:
    rows = []
    for item in log["turns"]:
        call = html.escape(json.dumps(item.get("call") or {}))
        result = html.escape(json.dumps(item.get("result"), default=str))
        picture = (f'<img src="{html.escape(item["image"])}" alt="">'
                   if item.get("image") else "")
        rows.append(f"""
<article>
  <div class="head">turn {item['turn']}</div>
  {picture}
  <code>{call}</code>
  <p>{result}</p>
</article>""")
    return f"""<!doctype html>
<meta charset="utf-8">
<title>agent loop</title>
<style>
 body {{ margin:0; background:#0d0f14; color:#d8dee9; font:13px/1.5 system-ui,sans-serif; }}
 header {{ padding:20px 24px; border-bottom:1px solid #232838; }}
 h1 {{ margin:0 0 4px; font-size:19px; }}
 header p {{ color:#9aa3b8; margin:3px 0; }}
 main {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(300px,1fr)); gap:16px;
   padding:18px 24px 40px; }}
 article {{ background:#151a22; border:1px solid #232a35; border-radius:10px; overflow:hidden; }}
 .head {{ padding:8px 12px; color:#8fd3a7; font:11px ui-monospace,monospace; }}
 img {{ display:block; width:100%; height:auto; }}
 code {{ display:block; padding:8px 12px; color:#ffd400; font-size:11px; word-break:break-all; }}
 p {{ padding:0 12px 10px; margin:0; color:#9aa3b8; font-size:11px; word-break:break-all; }}
</style>
<header>
  <h1>reasoning loop</h1>
  <p>{html.escape(task)} · {len(log['turns'])} turns ·
     {'done: ' + html.escape(str(log.get('result') or 'measured')) if log.get('done')
      else 'stopped'}</p>
</header>
<main>{''.join(rows)}</main>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default="grab the red cube")
    parser.add_argument("--turns", type=int, default=10)
    parser.add_argument("--driver", choices=("scripted", "model"), default="scripted",
                        help="scripted: the pointer and the numbers decide; "
                             "model: the reasoning base chooses each tool")
    parser.add_argument("--lab", default="http://127.0.0.1:8092")
    parser.add_argument("--model", default="mistralai/Ministral-3-3B-Reasoning-2512")
    parser.add_argument("--adapter", default="styal/visual-pointing-lora-v3")
    parser.add_argument("--out", default=str(OUT))
    parser.add_argument("--device", default=None)
    parser.add_argument("--no-home", dest="home", action="store_false",
                        help="leave the arm where it is instead of homing it first")
    args = parser.parse_args()
    device = args.device
    if device is None:
        import torch

        device = "cuda" if torch.cuda.is_available() else "mps"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for stale in out.glob("turn-*.jpg"):
        stale.unlink()
    lab = LabClient(args.lab)
    state = lab.state()
    if state.get("mode") != "control":
        lab._post("/mode", {"mode": "control"})
        state = lab.state()
    if args.home:
        lab._post("/home", {})
        time.sleep(4.0)
        state = lab.state()
        print(f"homed: joints {[round(v, 2) for v in state.get('joints', [])]}", flush=True)
    print(f"lab: mode {state.get('mode')}, solved {state.get('solved')}", flush=True)
    if not state.get("solved"):
        raise SystemExit("the lab has no camera: use the saved camera first")
    print(f"loading {args.model} with {args.adapter} on {device}", flush=True)
    dual = Dual(args.model, args.adapter, device)
    log = {"task": args.task, "turns": [], "done": False}
    try:
        if args.driver == "model":
            run(args.task, args.turns, lab, dual, log)
        else:
            run_scripted(args.task, args.turns, lab, dual, log)
    finally:
        (out / "index.html").write_text(page(log, args.task))
        (out / "turns.json").write_text(json.dumps(log, indent=1, default=str) + "\n")
        print(f"\nwrote {out / 'index.html'}", flush=True)


if __name__ == "__main__":
    main()
