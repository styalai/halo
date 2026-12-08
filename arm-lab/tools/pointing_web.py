"""A local website for the final SO-101 pointing + contract model.

Upload an image, type a request, and the page draws the object pixel from the model's
JSON action on the exact 640 by 640 image it saw. The model is loaded once on MPS.

    ./.venv/bin/python tools/pointing_web.py --port 8093
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from PIL import Image, ImageOps

from vla.policy import VlmPolicy
from vla.primitives import messages, parse_primitive

SIZE = 640


HISTORY: list[dict] = []


def ask(image: Image.Image, task: str):
    # The uploaded-image page has no live arm state; the contract prompt still carries
    # a state line, so pass a neutral one rather than dropping the trained format. The
    # history is what separates the first decision (think block) from later ones
    # (JSON only), exactly as the training rows do.
    base = messages(task, np.zeros(5, dtype=float), 0.0, 0.0,
                    "website: uploaded image", think=False)
    user_text = base[1]["content"][-1]["text"]
    with LOCK:
        answer = POLICY([image], [base[0]] + HISTORY + [base[1]])
        parsed = parse_primitive(answer)
        if not parsed.usable:
            raise ValueError("the model did not return a usable action: "
                             + (parsed.error or answer.strip()[:200]))
        HISTORY.extend([
            {"role": "user", "content": [{"type": "text", "text": user_text}]},
            {"role": "assistant", "content": [{"type": "text", "text": answer}]},
        ])
        del HISTORY[:-6]
    return parsed.primitive, answer


PAGE = """<!doctype html>
<meta charset="utf-8">
<title>visual pointing</title>
<style>
 :root { color-scheme: dark; }
 body { margin:0; background:#0d0f14; color:#d8dee9; font:14px/1.5 system-ui,sans-serif; }
 header { padding:22px 28px; border-bottom:1px solid #232838; }
 h1 { margin:0 0 4px; font-size:20px; }
 p { margin:4px 0; color:#9aa3b8; }
 main { display:grid; grid-template-columns:minmax(320px,640px) 340px; gap:24px;
        padding:22px 28px; align-items:start; }
 #wrap { position:relative; background:#000; border-radius:10px; overflow:hidden;
         border:1px solid #232a35; aspect-ratio:1; }
 #preview { display:block; width:100%; height:100%; object-fit:contain; }
 #dot { position:absolute; width:18px; height:18px; margin:-9px 0 0 -9px;
        border:3px solid #ff2d55; border-radius:50%; box-shadow:0 0 0 2px #0d0f14;
        display:none; pointer-events:none; }
 aside { background:#151a22; border:1px solid #232a35; border-radius:10px; padding:16px; }
 input[type=file], input[type=text] { width:100%; box-sizing:border-box; margin:6px 0 12px;
        padding:8px; background:#0f131a; color:#d8dee9; border:1px solid #2c3444;
        border-radius:6px; font:inherit; }
 button { width:100%; padding:10px; background:#26402f; border:1px solid #3d6b4f;
          color:#c9f0d3; border-radius:8px; font:inherit; cursor:pointer; }
 button:disabled { opacity:.45; cursor:wait; }
 #answer { white-space:pre-wrap; background:#0f131a; border:1px solid #232a35;
           border-radius:8px; padding:9px; min-height:80px; color:#b9c7da;
           font:11px/1.45 ui-monospace,monospace; }
 .row { display:flex; justify-content:space-between; color:#9aa3b8; margin:4px 0; }
 .row b { color:#d8dee9; font-weight:500; }
</style>
<header>
 <h1>SO-101 pointing + contract</h1>
 <p>Upload an image and ask for an action. The red circle is the object pixel from the final model's JSON answer.</p>
</header>
<main>
 <div id="wrap"><img id="preview" alt=""><span id="dot"></span></div>
 <aside>
  <label>image</label>
  <input id="file" type="file" accept="image/*">
  <button id="armframe">use current arm camera</button>
  <label>form</label>
  <select id="form">
    <option value="">choose a training form…</option>
    <option value="pick">pick the …</option>
    <option value="grab">grab the …</option>
    <option value="touch">touch the …</option>
    <option value="go">go the …</option>
    <option value="hover over">hover over the …</option>
    <option value="push left">push the … left</option>
    <option value="push right">push the … right</option>
    <option value="push near">push the … near</option>
    <option value="push far">push the … far</option>
  </select>
  <label>what should the robot do?</label>
  <input id="task" type="text" value="pick the red cube">
  <button id="go">ask</button>
  <button id="continue">continue with the plan</button>
  <button id="newepisode">new episode</button>
  <div id="status" class="row"></div>
  <div id="coords" class="row"></div>
  <div id="answer"></div>
 </aside>
</main>
<script>
const file = document.getElementById('file');
const preview = document.getElementById('preview');
const dot = document.getElementById('dot');
const status = document.getElementById('status');
const coords = document.getElementById('coords');
const answer = document.getElementById('answer');
const button = document.getElementById('go');
let imageData = null;
file.onchange = () => {
  const f = file.files[0];
  if (!f) return;
  const reader = new FileReader();
  reader.onload = () => {
    imageData = reader.result;
    preview.src = imageData;
    dot.style.display = 'none';
    answer.textContent = '';
  };
  reader.readAsDataURL(f);
};
document.getElementById('form').onchange = () => {
  const form = document.getElementById('form').value;
  if (!form) return;
  const task = document.getElementById('task');
  const text = task.value.trim() || 'red cube';
  const match = text.match(/^(pick|grab|touch|go|hover over|push)\\s+(?:the\\s+)?(.*)$/);
  let object = match ? match[2] : text;
  object = object.replace(/\\s+(left|right|near|far)$/, '');
  task.value = form.startsWith('push')
    ? 'push the ' + object + ' ' + form.split(' ')[1]
    : form + ' the ' + object;
};
document.getElementById('continue').onclick = () => {
  document.getElementById('task').value = 'continue with the plan';
};
document.getElementById('newepisode').onclick = async () => {
  await fetch('/new', {method: 'POST', body: '{}'});
  status.textContent = 'new episode: the next ask is a first decision';
};
document.getElementById('armframe').onclick = async () => {
  status.textContent = 'fetching the arm camera ...';
  try {
    const response = await fetch('/frame');
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || 'arm camera unavailable');
    imageData = data.image;
    preview.src = imageData;
    dot.style.display = 'none';
    answer.textContent = '';
    status.textContent = 'arm camera loaded';
  } catch (error) {
    status.textContent = 'arm camera unavailable';
    answer.textContent = error.message;
  }
};
button.onclick = async () => {
  if (!imageData) { status.textContent = 'choose an image first'; return; }
  button.disabled = true;
  status.textContent = 'asking the model ...';
  coords.textContent = '';
  answer.textContent = '';
  try {
    const response = await fetch('/point', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        image: imageData,
        task: document.getElementById('task').value,
      }),
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || 'request failed');
    preview.src = data.image;
    dot.style.left = (100 * data.point[0] / 640) + '%';
    dot.style.top = (100 * data.point[1] / 640) + '%';
    dot.style.display = 'block';
    status.textContent = 'done in ' + data.seconds.toFixed(1) + ' s';
    coords.textContent = data.action + ' [' + data.point[0] + ', ' + data.point[1] + ']'
      + (data.toward ? ' → [' + data.toward[0] + ', ' + data.toward[1] + ']' : '');
    answer.textContent = data.answer;
  } catch (error) {
    status.textContent = 'error';
    answer.textContent = error.message;
  } finally {
    button.disabled = false;
  }
};
</script>
"""

LOCK = threading.Lock()
POLICY = None
LAB_URL = "http://127.0.0.1:8092"


def lab_frame() -> str:
    """The live lab image as a data URL, loading its saved camera when needed."""
    state = json.load(urllib.request.urlopen(LAB_URL + "/state", timeout=5))
    if state.get("mode") != "control" or not state.get("solved"):
        request = urllib.request.Request(LAB_URL + "/loadcamera", data=b"{}",
                                         headers={"Content-Type": "application/json"},
                                         method="POST")
        urllib.request.urlopen(request, timeout=10).read()
        time.sleep(0.5)
    image = urllib.request.urlopen(LAB_URL + "/frame.png", timeout=10).read()
    return "data:image/jpeg;base64," + base64.b64encode(image).decode()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_args):
        pass

    def _send(self, payload: bytes, kind: str = "application/json"):
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):  # noqa: N802
        if self.path.startswith("/frame"):
            try:
                self._send(json.dumps({"image": lab_frame()}).encode())
            except Exception as problem:
                self._send(json.dumps({"error": str(problem)}).encode())
            return
        self._send(PAGE.encode(), "text/html; charset=utf-8")

    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length) or b"{}")
        if self.path.startswith("/new"):
            with LOCK:
                HISTORY.clear()
            self._send(json.dumps({"ok": True}).encode())
            return
        try:
            raw = body["image"].split(",", 1)[1]
            image = Image.open(BytesIO(base64.b64decode(raw))).convert("RGB")
            image = ImageOps.pad(image, (SIZE, SIZE), color=(0, 0, 0))
            task = body.get("task", "point to the object")
            started = time.perf_counter()
            primitive, answer = ask(image, task)
            buffer = BytesIO()
            image.save(buffer, "JPEG", quality=90)
            payload = {
                "point": [int(round(primitive.object[0])), int(round(primitive.object[1]))],
                "action": primitive.action,
                "toward": (None if primitive.toward is None
                           else [int(round(primitive.toward[0])),
                                 int(round(primitive.toward[1]))]),
                "answer": answer.strip(),
                "seconds": time.perf_counter() - started,
                "image": "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode(),
            }
            self._send(json.dumps(payload).encode())
        except Exception as problem:
            self._send(json.dumps({"error": str(problem)}).encode())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8093)
    parser.add_argument("--adapter", default="styal/pointing-halo-contract-merged")
    parser.add_argument("--lab", default="http://127.0.0.1:8092")
    args = parser.parse_args()
    global POLICY, LAB_URL
    LAB_URL = args.lab.rstrip("/")
    print(f"loading {args.adapter} ...", flush=True)
    started = time.perf_counter()
    POLICY = VlmPolicy(args.adapter, max_new_tokens=160, dtype="bfloat16")
    POLICY.processor.image_processor.size = {"longest_edge": SIZE}
    print(f"loaded in {time.perf_counter() - started:.1f} s", flush=True)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"pointing website on http://127.0.0.1:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
