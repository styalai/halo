"""Browse the contract SFT rows: every image, its target pixel, and the two-turn pairs.

Reads the built JSONL, downsizes each frame for the page, draws the pixel the row teaches
(red) and the push destination (green), and writes one page with filters by action.

    ./.venv/bin/python tools/browse_contract_sft.py
    open data/contract-sft/browse.html
"""

from __future__ import annotations

import base64
import html
import io
import json
import re
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1] / "data" / "contract-sft"
THUMB = 320
COLOURS = ("red", "green", "blue", "yellow")


def answer_of(message: dict) -> dict | None:
    for part in message["content"]:
        if part.get("type") == "text":
            try:
                return json.loads(part["text"])
            except json.JSONDecodeError:
                return None
    return None


def thumb(uri: str, target: dict) -> str:
    raw = base64.b64decode(uri.split(",", 1)[1])
    image = Image.open(io.BytesIO(raw)).convert("RGB").resize(
        (THUMB, THUMB), Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(image)
    scale = THUMB / 640.0
    u, v = target["object"]
    if target.get("toward"):
        tu, tv = target["toward"]
        draw.line((u * scale, v * scale, tu * scale, tv * scale),
                  fill=(255, 212, 0), width=2)
        draw.ellipse((tu * scale - 5, tv * scale - 5, tu * scale + 5, tv * scale + 5),
                     outline=(61, 220, 132), width=2)
    draw.ellipse((u * scale - 6, v * scale - 6, u * scale + 6, v * scale + 6),
                 outline=(255, 45, 85), width=3)
    draw.line((u * scale - 4, v * scale, u * scale + 4, v * scale), fill=(255, 45, 85))
    draw.line((u * scale, v * scale - 4, u * scale, v * scale + 4), fill=(255, 45, 85))
    out = io.BytesIO()
    image.save(out, format="JPEG", quality=72)
    return "data:image/jpeg;base64," + base64.b64encode(out.getvalue()).decode()


def cards(rows: list[dict]) -> list[dict]:
    out = []
    for row in rows:
        messages = row["messages"]
        users = [m for m in messages if m["role"] == "user"]
        answers = [answer_of(m) for m in messages if m["role"] == "assistant"]
        if not answers or answers[0] is None:
            continue
        task = next(part["text"] for part in users[0]["content"]
                    if part.get("type") == "text").splitlines()[0]
        task = task.removeprefix("Task: ")
        found = re.search(r"the (\w+) cube", task)
        colour = found.group(1) if found else "?"
        direction = found and re.search(r"cube (left|right|near|far)", task)
        frames = []
        turns = 1 if len(answers) == 1 else 2
        for turn in range(turns):
            image_parts = [part["image"] for part in users[turn]["content"]
                           if part.get("type") == "image"]
            if not image_parts or answers[turn] is None:
                break
            frames.append(thumb(image_parts[0], answers[turn]))
        state = next((part["text"] for part in users[0]["content"]
                      if part.get("type") == "text"), "")
        out.append({"task": task, "colour": colour,
                    "direction": direction.group(1) if direction else "",
                    "action": answers[0]["action"], "turns": turns,
                    "answers": [json.dumps(a, separators=(",", ":")) for a in answers],
                    "state": " · ".join(state.splitlines()[1:2]),
                    "frames": frames})
    return out


def main() -> None:
    rows = []
    for name in ("train", "validation"):
        path = ROOT / f"{name}.jsonl"
        if path.exists():
            rows += [json.loads(line) for line in path.read_text().splitlines()]
    items = cards(rows)
    counts = Counter(item["action"] for item in items)
    body = []
    for item in items:
        frames = "".join(f'<img src="{frame}" alt="">' for frame in item["frames"])
        body.append(f"""
<article data-action="{item['action']}" data-colour="{item['colour']}">
  <div class="frames">{frames}</div>
  <div class="body">
    <h2>{html.escape(item['task'])}</h2>
    <p class="meta">{item['turns']} turn{'s' if item['turns'] > 1 else ''} ·
       {html.escape(item['state'])}</p>
    {''.join(f'<code>{html.escape(a)}</code>' for a in item['answers'])}
  </div>
</article>""")
    buttons = "".join(
        f'<button data-filter="{action}">{action} <b>{count}</b></button>'
        for action, count in [("all", len(items))] + sorted(counts.items()))
    page = f"""<!doctype html>
<meta charset="utf-8">
<title>contract sft</title>
<style>
 body {{ margin:0; background:#0d0f14; color:#d8dee9; font:13px/1.5 system-ui,sans-serif; }}
 header {{ padding:18px 24px; border-bottom:1px solid #232838; position:sticky; top:0;
   background:#0d0f14; z-index:2; }}
 h1 {{ margin:0 0 6px; font-size:19px; }}
 header p {{ color:#9aa3b8; margin:2px 0; font-size:12px; }}
 #filters {{ margin-top:10px; display:flex; gap:6px; flex-wrap:wrap; }}
 button {{ background:#151a22; color:#d8dee9; border:1px solid #232a35; border-radius:6px;
   padding:5px 10px; font:inherit; cursor:pointer; }}
 button.on {{ border-color:#4fd1c5; color:#c9f0d3; }}
 b {{ color:#8fd3a7; }}
 main {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(300px,1fr)); gap:14px;
   padding:16px 24px 40px; }}
 article {{ background:#151a22; border:1px solid #232a35; border-radius:10px; overflow:hidden; }}
 .frames {{ display:flex; }}
 .frames img {{ width:100%; height:auto; display:block; }}
 .body {{ padding:9px 12px 12px; }}
 h2 {{ font-size:13px; margin:0 0 3px; }}
 .meta {{ color:#7d869a; font-size:11px; margin:0 0 6px; }}
 code {{ display:block; color:#ffd400; font-size:11px; word-break:break-all; }}
</style>
<header>
  <h1>contract sft · {len(items)} rows</h1>
  <p>red = the pixel the row teaches · green = push destination · yellow line = the push</p>
  <div id="filters">{buttons}</div>
</header>
<main id="grid">{''.join(body)}</main>
<script>
const grid = document.getElementById('grid');
document.querySelectorAll('#filters button').forEach(button => {{
  button.onclick = () => {{
    document.querySelectorAll('#filters button').forEach(b => b.classList.remove('on'));
    button.classList.add('on');
    const want = button.dataset.filter;
    grid.querySelectorAll('article').forEach(card => {{
      card.style.display = (want === 'all' || card.dataset.action === want) ? '' : 'none';
    }});
  }};
}});
document.querySelector('#filters button').classList.add('on');
</script>
"""
    (ROOT / "browse.html").write_text(page)
    print(f"{len(items)} rows, {sum(counts.values())} answers, "
          f"{dict(counts)}")
    print(f"open {ROOT / 'browse.html'}")


if __name__ == "__main__":
    main()
