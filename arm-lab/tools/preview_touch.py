"""Show recorded touch episodes as a page: the picture, the state, and what is trained.

    ./.venv/bin/python tools/preview_touch.py --rows data/touch/rows.jsonl --limit 8
"""

from __future__ import annotations

import argparse
import base64
import html
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

PAGE = """<!doctype html><meta charset="utf-8"><title>touch episodes</title>
<style>:root{color-scheme:dark}body{margin:0;background:#0f1117;color:#e7e9f0;
font:13px/1.5 ui-monospace,Menlo,monospace}
header{padding:20px 24px;background:#151824;border-bottom:1px solid #232838}
h1{font-size:15px;margin:0 0 8px}p{color:#9aa3b8;margin:4px 0;max-width:960px}
section{padding:22px 24px;border-bottom:1px solid #1d2130}
h2{font-size:12px;letter-spacing:.07em;text-transform:uppercase;color:#9aa3b8;margin:0 0 14px}
.turn{display:flex;gap:12px;margin-bottom:8px;align-items:flex-start}
.who{flex:0 0 64px;color:#5f6879;font-size:11px;text-transform:uppercase;padding-top:10px}
.bubble{background:#1b2130;border:1px solid #262c3d;border-radius:10px;padding:10px 12px;max-width:740px}
.assistant .bubble{background:#16241d;border-color:#1f3a2c;white-space:pre-wrap}
.untrained .bubble{background:#2a1d1d;border-color:#4a2a2a;color:#c9a9a9}
img{display:block;border-radius:6px;width:320px;margin-bottom:8px}
pre{margin:0;white-space:pre-wrap;color:#b9c0cd;font:12px/1.5 ui-monospace}</style>
<header><h1>touch episodes — recorded, with what the model is trained on</h1>
<p>A red turn is the miss: the environment made it, the model never answers it, and its tokens are not in
the loss. Everything else is a correct action with the picture and the measured state in front of it.</p>
</header>"""


def embed(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", default="data/touch/rows.jsonl")
    parser.add_argument("--root", default="data/touch")
    parser.add_argument("--limit", type=int, default=8)
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    root = ROOT / args.root
    rows = [json.loads(line) for line in (ROOT / args.rows).read_text().splitlines() if line]
    body = [PAGE]
    for row in rows[: args.limit]:
        blocks = []
        messages = row["messages"]
        for index, message in enumerate(messages):
            content = message["content"]
            picture = next((part["image"] for part in content if part["type"] == "image"), None)
            text = next((part["text"] for part in content if part["type"] == "text"), "")
            if message["role"] == "user":
                following = messages[index + 1]["role"] if index + 1 < len(messages) else ""
                untrained = following == "user"
                image = (f'<img src="data:image/jpeg;base64,{embed(root / picture)}">'
                         if picture else "")
                blocks.append(f'<div class="turn user"><div class="who">user</div>'
                              f'<div class="bubble{" untrained" if untrained else ""}">{image}'
                              f'<pre>{html.escape(text)}</pre></div></div>')
                if untrained:
                    blocks.append('<div class="turn untrained"><div class="who">model</div>'
                                  '<div class="bubble">(no reply — the scene did this, '
                                  'not a training target)</div></div>')
            else:
                blocks.append(f'<div class="turn assistant"><div class="who">model</div>'
                              f'<div class="bubble">{html.escape(text)}</div></div>')
        body.append(f'<section><h2>{row["task"]} · {row["turns"]} turns · seed '
                    f'{row["episode"]}</h2>{"".join(blocks)}</section>')

    out = Path(args.out) if args.out else root / "preview.html"
    out.write_text("\n".join(body))
    print(f"{min(len(rows), args.limit)} of {len(rows)} episodes -> {out}")


if __name__ == "__main__":
    main()
