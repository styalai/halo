"""A local website for asking the trained pointing adapter where an object is.

Upload an image, type a request, and the page draws the returned pixel on the exact
640 by 640 image the model saw. The model is loaded once on MPS.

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

from PIL import Image, ImageOps

from tools.answer_formats import format_for, system_prompt
from tools.probe_pointing import parse_point
from vla.policy import VlmPolicy

SIZE = 640
POINT_SYSTEM = system_prompt(format_for(5), 0)


def ask(image: Image.Image, task: str, system: str):
    conversation = [
        {"role": "system", "content": [{"type": "text", "text": system}]},
        {"role": "user", "content": [
            {"type": "image"},
            {"type": "text", "text": "Task: " + task},
        ]},
    ]
    with LOCK:
        answer = POLICY([image], conversation)
    return parse_point(answer), answer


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
 <h1>visual pointing</h1>
 <p>Upload an image and ask for an object. The red circle is the exact pixel returned by the trained adapter.</p>
</header>
<main>
 <div id="wrap"><img id="preview" alt=""><span id="dot"></span></div>
 <aside>
  <label>image</label>
  <input id="file" type="file" accept="image/*">
  <button id="armframe">use current arm camera</button>
  <label>what should the model point to?</label>
  <input id="task" type="text" value="point to the red cube">
  <button id="go">point</button>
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
    coords.textContent = 'pixel [' + data.point[0] + ', ' + data.point[1] + ']';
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
        try:
            raw = body["image"].split(",", 1)[1]
            image = Image.open(BytesIO(base64.b64decode(raw))).convert("RGB")
            image = ImageOps.pad(image, (SIZE, SIZE), color=(0, 0, 0))
            task = body.get("task", "point to the object")
            started = time.perf_counter()
            point, answer = ask(image, task, POINT_SYSTEM)
            if point is None:
                raise ValueError("the model did not return a point: " + answer.strip()[:200])
            buffer = BytesIO()
            image.save(buffer, "JPEG", quality=90)
            payload = {
                "point": [int(round(point[0])), int(round(point[1]))],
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
    parser.add_argument("--adapter", default="styal/visual-pointing-lora-mix")
    parser.add_argument("--lab", default="http://127.0.0.1:8092")
    args = parser.parse_args()
    global POLICY, LAB_URL
    LAB_URL = args.lab.rstrip("/")
    print(f"loading {args.adapter} ...", flush=True)
    started = time.perf_counter()
    POLICY = VlmPolicy(args.adapter, max_new_tokens=64, dtype="bfloat16")
    POLICY.processor.image_processor.size = {"longest_edge": SIZE}
    print(f"loaded in {time.perf_counter() - started:.1f} s", flush=True)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"pointing website on http://127.0.0.1:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
