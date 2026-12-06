"""Look at the recordings: one turn at a time, the pictures and the words together.

    ./.venv/bin/python tools/browse_dataset.py          # then open http://127.0.0.1:8092

The point is to catch the data, not the model: a frame that shows the wrong scene, a
thought that does not match the image, an action pointing somewhere the arm never went.
Arrow keys walk the turns of an episode; up and down walk the episodes.
"""

from __future__ import annotations

import argparse
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from vla.parse import parse_answer

PAGE = """<!doctype html>
<meta charset="utf-8"><title>recordings</title>
<style>
 :root { color-scheme: dark; }
 body { margin:0; background:#11131a; color:#e7e9f0; font:13px ui-monospace,Menlo,monospace;
        display:grid; grid-template-columns: 1fr 460px; height:100vh; }
 #view { display:grid; grid-template-columns: 1fr 1fr; gap:10px; padding:14px;
         align-content:center; background:#0d0f14; }
 figure { margin:0; display:flex; flex-direction:column; gap:6px; align-items:center; }
 img { max-width:100%; max-height:78vh; border-radius:4px; }
 figcaption { color:#7d869a; font-size:11px; letter-spacing:.05em; text-transform:uppercase; }
 aside { border-left:1px solid #232838; padding:16px; overflow-y:auto; }
 h1 { font-size:11px; color:#9aa3b8; letter-spacing:.06em; text-transform:uppercase; margin:16px 0 6px; }
 h1:first-child { margin-top:0; }
 pre { margin:0; white-space:pre-wrap; word-break:break-word; background:#0e1118;
       border:1px solid #232838; border-radius:6px; padding:8px 10px; line-height:1.5; }
 #thought { color:#8fd3a7; }
 #state { color:#b9c0cd; }
 #action { color:#e0c07a; }
 #nav { display:flex; gap:6px; margin-top:10px; }
 button { background:#1b1f29; color:#c8cedb; border:1px solid #2b3140; border-radius:6px;
          padding:6px 12px; font:inherit; cursor:pointer; }
 button:hover { background:#232936; }
 #where { color:#7d869a; }
</style>
<div id="view">
  <figure><img id="after" alt="after"><figcaption id="captiona">after the move</figcaption></figure>
  <figure><img id="before" alt="before"><figcaption>before the move</figcaption></figure>
</div>
<aside>
  <div id="where">…</div>
  <h1>task</h1><pre id="task"></pre>
  <h1>state the model was given</h1><pre id="state"></pre>
  <h1>what it said</h1><pre id="thought"></pre>
  <h1>what it sent</h1><pre id="action"></pre>
  <div id="nav">
    <button id="prev">← prev turn</button>
    <button id="next">next turn →</button>
    <button id="up">↑ prev episode</button>
    <button id="down">↓ next episode</button>
  </div>
</aside>
<script>
let at = {e: 0, t: 0};

async function load(e, t) {
  const response = await fetch('/sample?e=' + e + '&t=' + t);
  if (!response.ok) return;
  const s = await response.json();
  at = {e: s.episode, t: s.turn};
  document.getElementById('where').textContent =
    'episode ' + s.episode + ' / ' + s.episodes + '   turn ' + (s.turn + 1) + ' / ' + s.turns +
    '   ' + s.words + ' words';
  document.getElementById('task').textContent = s.task;
  document.getElementById('state').textContent = s.state;
  document.getElementById('thought').textContent = s.thought || '(no sentence)';
  document.getElementById('action').textContent = s.action;
  const before = document.getElementById('before');
  before.src = s.before || '';
  before.style.visibility = s.before ? 'visible' : 'hidden';
  document.getElementById('after').src = s.after;
  document.getElementById('captiona').textContent = s.before ? 'after the move' : 'first frame';
}

document.getElementById('next').onclick = () => load(at.e, at.t + 1);
document.getElementById('prev').onclick = () => load(at.e, at.t - 1);
document.getElementById('down').onclick = () => load(at.e + 1, 0);
document.getElementById('up').onclick = () => load(at.e - 1, 0);
addEventListener('keydown', event => {
  if (event.key === 'ArrowRight') load(at.e, at.t + 1);
  if (event.key === 'ArrowLeft') load(at.e, at.t - 1);
  if (event.key === 'ArrowDown') load(at.e + 1, 0);
  if (event.key === 'ArrowUp') load(at.e - 1, 0);
});
load(0, 0);
</script>
"""


class Rows:
    def __init__(self, path: Path) -> None:
        self.rows = [json.loads(line) for line in path.read_text().splitlines() if line]
        self.path = path

    def sample(self, episode: int, turn: int) -> dict | None:
        if not 0 <= episode < len(self.rows):
            return None
        row = self.rows[episode]
        turns = row["turns"]
        turn = max(0, min(turn, turns - 1))
        user = row["messages"][1 + 2 * turn]
        assistant = row["messages"][2 + 2 * turn]
        text = user["content"][-1]["text"]
        state = text.split("\n", 1)[1] if "\n" in text else text
        return {
            "episode": episode,
            "episodes": len(self.rows),
            "turn": turn,
            "turns": turns,
            "task": row["task"],
            "state": state,
            "thought": assistant["content"][0]["text"].split("\n{")[0],
            "action": assistant["content"][0]["text"].split("\n", 1)[-1],
            "after": self._url(row["images"][self._index(row, turn)]),
            "before": (self._url(row["images"][self._index(row, turn) - 1]) if turn else None),
            "words": len(assistant["content"][0]["text"].split()),
        }

    @staticmethod
    def _index(row: dict, turn: int) -> int:
        """Where this turn's after-frame sits in the row's image list."""
        return 2 * turn if turn else 0

    @staticmethod
    def _url(path: str) -> str:
        return "/file/" + str(Path(path).resolve().relative_to(ROOT))


ROWS: Rows


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_args) -> None:
        pass

    def _send(self, body: bytes, kind: str, code: int = 200) -> None:
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        url = urlparse(self.path)
        if url.path == "/":
            self._send(PAGE.encode(), "text/html; charset=utf-8")
            return
        if url.path == "/sample":
            query = parse_qs(url.query)
            sample = ROWS.sample(int(query.get("e", ["0"])[0]), int(query.get("t", ["0"])[0]))
            if sample is None:
                self._send(b"{}", "application/json", 404)
                return
            self._send(json.dumps(sample).encode(), "application/json")
            return
        if url.path.startswith("/file/"):
            target = (ROOT / url.path[len("/file/"):]).resolve()
            if ROOT not in target.parents or not target.exists():
                self._send(b"not found", "text/plain", 404)
                return
            self._send(target.read_bytes(), "image/jpeg")
            return
        self._send(b"not found", "text/plain", 404)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", default="data/sft/rows.jsonl")
    parser.add_argument("--port", type=int, default=8092)
    args = parser.parse_args()

    global ROWS
    ROWS = Rows(ROOT / args.rows)
    print(f"{len(ROWS.rows)} conversations from {args.rows}")
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"browse them on http://127.0.0.1:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()


if __name__ == "__main__":
    main()
