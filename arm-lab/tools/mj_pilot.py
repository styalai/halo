"""Let the VLM drive the arm: look, answer, move, look again.

    ./.venv/bin/python tools/mj_pilot.py --model /Users/arthur/Documents/code/whitecircle/ministral

Separate from `tools/mj_play.py` on purpose. The two cannot drive the arm at the same
time (they take a lock), and this one owns port 8091 so the manual viewer can stay open
in another tab without either one fighting for the robot.

The page shows what the model is thinking while it thinks it, the waypoints it produced,
and whether those survived validation — because the interesting number at this stage is
how often a 3B model that has never seen a waypoint can produce one at all.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mj.armlock import ArmBusy, claim
from mj.executor import MujocoArm
from mj.scene import CONTROL_UP, Scene
from robot.kinematics import ready_q, tcp_pose
from robot.model import arm_state
from vla.schema import grip_of
from robot.control import Executor
from vla.parse import parse_answer
from vla.prompt import conversation, user_turn
from vla.policy import Ministral, Scripted

PAGE = """<!doctype html>
<meta charset="utf-8"><title>SO-101 · Ministral</title>
<style>
 :root { color-scheme: dark; }
 body { margin:0; background:#11131a; color:#e7e9f0; font:13px ui-monospace,Menlo,monospace;
        display:grid; grid-template-columns: 1fr 420px; height:100vh; }
 #view { display:flex; align-items:center; justify-content:center; background:#0d0f14; overflow:hidden; }
 img { max-width:100%; max-height:100%; }
 aside { border-left:1px solid #232838; padding:16px; overflow-y:auto; }
 h1 { font-size:11px; color:#9aa3b8; letter-spacing:.06em; text-transform:uppercase; margin:16px 0 6px; }
 h1:first-child { margin-top:0; }
 #phase { font-size:15px; color:#8fd3a7; }
 #phase.bad { color:#e0816b; }
 pre { margin:0; white-space:pre-wrap; word-break:break-word; font-size:12px; line-height:1.5;
       background:#0e1118; border:1px solid #232838; border-radius:6px; padding:8px 10px; }
 #thought { color:#c8cedb; min-height:3em; }
 #action { color:#8fd3a7; }
 #status div { display:flex; justify-content:space-between; line-height:1.8; color:#b9c0cd; }
 #status .k { color:#7d869a; }
 input[type=text] { width:100%; background:#0e1118; color:#e7e9f0; border:1px solid #2b3140;
                    border-radius:6px; padding:7px 9px; font:inherit; margin-bottom:6px; }
 button { background:#1b1f29; color:#c8cedb; border:1px solid #2b3140; border-radius:6px;
          padding:6px 12px; font:inherit; cursor:pointer; }
 button:hover { background:#232936; }
</style>
<div id="view"><img id="frame" alt="mujoco"></div>
<aside>
  <div id="phase">starting</div>
  <h1>model</h1>
  <input type="text" id="model" value="">
  <button id="load">load weights</button>
  <div id="modelstate">not loaded</div>
  <h1>task</h1>
  <input type="text" id="task" value="put the red cube in the box">
  <button id="send">send</button>
  <button id="go">start</button>
  <button id="pause">pause</button>
  <button id="reset">new episode</button>
  <h1>it says</h1>
  <pre id="thought"></pre>
  <h1>it sends</h1>
  <pre id="action">[]</pre>
  <h1>state</h1>
  <div id="status"></div>
</aside>
<script>
const frame = document.getElementById('frame');
const phaseBox = document.getElementById('phase');
const thought = document.getElementById('thought');
const actionBox = document.getElementById('action');
const statusBox = document.getElementById('status');
const taskBox = document.getElementById('task');
const modelBox = document.getElementById('model');
const modelState = document.getElementById('modelstate');
let shown = -1, lastPaused = false, lastRunning = false, modelFilled = false;

async function post(path, body) {
  const response = await fetch(path, {method: 'POST', body: JSON.stringify(body || {})});
  paint(await response.json());
}

function lines(rows) {
  return rows.map(row => ' ' + row).join(String.fromCharCode(10));
}

function paint(status) {
  if (status.frame !== shown) {
    shown = status.frame;
    frame.src = '/frame.png?v=' + shown;
  }
  phaseBox.textContent = status.phase;
  phaseBox.className = (status.phase.indexOf('unusable') === 0 || status.phase === 'paused') ? 'bad' : '';
  lastPaused = status.paused;
  lastRunning = status.running;
  document.getElementById('pause').textContent = status.paused ? 'resume' : 'pause';
  document.getElementById('go').textContent = status.running ? 'stop' : 'start';
  modelState.textContent = status.model_state + (status.model_path ? '  ' + status.model_path.split('/').pop() : '');
  if (!modelFilled && status.model_path) { modelBox.value = status.model_path; modelFilled = true; }
  thought.textContent = status.thought || '(nothing yet)';
  actionBox.textContent = status.action || '[]';
  const rows = [
    ['decision', status.decisions],
    ['turns', status.turns],
    ['in box', status.cubes_in_box + ' / 4'],
    ['last', status.last],
    ['parse', status.parse],
    ['seconds', status.took.toFixed(1)],
  ];
  statusBox.replaceChildren(...rows.map(([k, v]) => {
    const row = document.createElement('div');
    const a = document.createElement('span'); a.className = 'k'; a.textContent = k;
    const b = document.createElement('span'); b.textContent = v;
    row.append(a, b);
    return row;
  }));
}

document.getElementById('send').addEventListener('click', () => post('/task', {task: taskBox.value}));
document.getElementById('load').addEventListener('click', () => post('/load', {path: modelBox.value}));
document.getElementById('go').addEventListener('click', () => {
  post(lastRunning ? '/stop' : '/start', {});
});
document.getElementById('pause').addEventListener('click', () => {
  post('/pause', {paused: !lastPaused});
});
document.getElementById('reset').addEventListener('click', () => post('/reset', {}));

setInterval(async () => {
  const response = await fetch('/state');
  paint(await response.json());
}, 120);
</script>
"""


class Engine:
    """The loop: render, ask, validate, execute, repeat."""

    def __init__(self, policy, task: str, size: int = 640, max_decisions: int = 12,
                 image_size: int = 320, keep: int = 3, model_path: str = "") -> None:
        self.size = size
        self.image_size = image_size
        self.keep = keep
        self.policy = policy
        self.model_path = model_path
        self.model_state = "loaded" if policy is not None else "not loaded"
        self.running = False
        self.pending: list[dict] = []
        self.task = task
        self.max_decisions = max_decisions
        self.scene = Scene(seed=0)
        self.arm = arm_state()
        self.executor = Executor(MujocoArm(self.scene, self.arm), self.arm)
        self.lock = threading.Lock()
        self.phase = "idle"
        self.thought = ""
        self.action = "[]"
        self.last = "home"
        self.parse = "-"
        self.turns: list[dict] = []
        self.pending_turn: list[dict] = []
        self.pending_image = None
        self.pending_images: list = []
        self.decisions = 0
        self.took = 0.0
        self.paused = False
        self.worker: threading.Thread | None = None
        self.result: tuple[str, float] | None = None
        self.retry_at = 0.0
        self.last_grip: float | None = None
        self.last_image = None
        self.reset_at = 0.0
        self.frame_id = 0
        self.frame_bytes = b""
        self.frame_at = 0.0
        self.tick = 0
        self.scene.seed = 0
        self.scene.reset(1)
        self.scene.set_joints(ready_q(self.arm), 0.0)
        self.scene.control(0.8)
        self.phase = "ready" if policy is not None else "no model"
        self._publish()

    def post(self, action: dict) -> None:
        """Queue a command from an HTTP thread; the main loop runs it."""
        with self.lock:
            self.pending.append(action)

    def _drain(self) -> None:
        while True:
            with self.lock:
                if not self.pending:
                    return
                action = self.pending.pop(0)
            kind = action.get("kind")
            if kind == "start":
                self.start()
            elif kind == "stop":
                self.stop()
            elif kind == "reset":
                self.reset()
            elif kind == "task":
                self.task = action["task"]
            elif kind == "pause":
                self.paused = bool(action["paused"])
            elif kind == "load":
                self.load(action["path"])

    def load(self, path: str) -> None:
        """Load the weights on the main thread, publishing before and after.

        Deliberately not a worker thread: on this machine a model built off the main
        thread while MuJoCo holds its GL context there takes the process down with no
        traceback. The page keeps answering from the cached status while it loads.
        """
        self.model_state = "loading"
        self.phase = "loading model"
        self._publish()
        try:
            self.policy = Ministral(path)
            self.model_path = path
            self.model_state = "loaded"
            self.phase = "ready"
        except Exception as problem:  # noqa: BLE001 - the page must show it
            self.model_state = f"failed: {problem}"
            self.phase = "no model"
        self._publish()

    def start(self) -> None:
        if self.policy is None:
            return
        self.running = True
        self.paused = False
        self.reset()

    def stop(self) -> None:
        self.running = False
        self.pending: list[dict] = []
        self.paused = False
        self.phase = "ready"

    def reset(self) -> None:
        if self.policy is None:
            return
        self.scene.seed += 1
        self.scene.reset(self.scene.seed)
        self.scene.set_joints(ready_q(self.arm), 0.0)
        self.scene.control(0.8)
        self.decisions = 0
        self.turns = []
        self.last = "home"
        self.thought = ""
        self.action = "[]"
        self.parse = "-"
        self.phase = "thinking"
        self.result = None
        self._begin()

    def _begin(self) -> None:
        """Capture the decision frame and ask, off the main thread."""
        image = Image.fromarray(self.scene.render(size=self.size))
        image = image.resize((self.image_size, self.image_size), Image.LANCZOS)
        previous = self.last_image
        self.last_image = image
        joints = self.scene.joints()[:5]
        grip = grip_of(float(self.scene.joints()[5]))
        self.pending_turn = user_turn(self.task, joints, grip, float(joints[4]), self.last,
                                      self.last_grip, previous=previous is not None)
        self.pending_image = image
        self.pending_images = [previous, image] if previous is not None else [image]
        chat, pictures = conversation(self.task, joints, grip, float(joints[4]), self.last,
                                      self.turns, self.keep, commanded=self.last_grip,
                                      previous_image=previous)
        pictures = pictures + [image]
        with self.lock:
            self.thought = ""      # keep the last verdict visible while it thinks
        self.result = None
        self.worker = threading.Thread(target=self._ask, args=(pictures, chat), daemon=True)
        self.worker.start()

    def _ask(self, pictures, conversation) -> None:
        started = time.perf_counter()
        try:
            text = self.policy(pictures, conversation, on_token=self._token)
        except Exception as problem:  # noqa: BLE001 - the page must show it, not crash the loop
            text = ""
            with self.lock:
                self.parse = f"model error: {problem}"
        self.result = (text, time.perf_counter() - started)

    def _token(self, piece: str) -> None:
        with self.lock:
            self.thought += piece

    def _finish(self) -> None:
        text, seconds = self.result or ("", 0.0)
        self.took = seconds
        answer = parse_answer(text, fallback_roll=float(self.scene.joints()[4]))
        self.action = "\n".join(
            " " + json.dumps(point.as_object()) for point in answer.waypoints) if answer.waypoints else "{}"
        self.parse = "ok" if answer.complete else (
            answer.error or ("; ".join(answer.notes) if answer.notes else
                            ("clamped " + "; ".join(answer.clamped[:2]) if answer.clamped else "ok")))
        if not answer.usable:
            self.phase = "unusable answer"
            self.last = self.parse
            self.retry_at = time.perf_counter() + 1.0
            return
        steps = self.executor.plan(answer)
        self.last_grip = answer.waypoints[0].grip if answer.waypoints else self.last_grip
        self.phase = "moving"
        playback = self.executor.play(steps, on_tick=self._on_tick,
                                      should_stop=lambda: self.paused or not self.running)
        self.last = "paused" if playback.stopped else playback.last
        self._remember(text)
        if playback.stopped:
            self.phase = "paused" if self.paused else "ready"
            return
        self.decisions += 1
        if not self.running:
            self.phase = "ready"
            return
        if self.decisions >= self.max_decisions:
            self.phase = "done"
            self.reset_at = time.perf_counter() + 4.0
            return
        self.phase = "thinking"
        self._begin()

    def _remember(self, text: str) -> None:
        """Keep the turn, so the next decision sees what it did and what came back."""
        self.turns.append({"user": list(self.pending_turn),
                           "images": self.pending_images,
                           "assistant": {"role": "assistant",
                                         "content": [{"type": "text", "text": text}]}})

    def _on_tick(self) -> None:
        self.tick += 1
        if self.tick % 4 == 0:
            self._publish()

    def _publish(self) -> None:
        self.frame_at = time.perf_counter()
        image = Image.fromarray(self.scene.render(size=self.size))
        buffer = BytesIO()
        image.save(buffer, format="JPEG", quality=85)
        self.frame_bytes = buffer.getvalue()
        self.frame_id += 1
        self.status_cache = self._status()

    def _status(self) -> dict:
        joints = self.scene.joints()
        tcp, _ = tcp_pose(self.arm, joints[:5])
        right, forward, _ = self.scene.control_axes()
        with self.lock:
            thought = self.thought
            parsed = self.parse
        return {
            "frame": self.frame_id,
            "phase": self.phase,
            "thought": thought,
            "action": self.action,
            "last": self.last,
            "parse": parsed,
            "decisions": self.decisions,
            "paused": self.paused,
            "turns": len(self.turns),
            "model_state": self.model_state,
            "model_path": self.model_path,
            "running": self.running,
            "took": round(self.took, 1),
            "cubes_in_box": self.scene.cubes_in_box(),
            "tcp": [round(float(tcp @ right), 3), round(float(tcp @ forward), 3), round(float(tcp[2]), 3)],
        }

    def loop(self) -> None:
        last = time.perf_counter()
        while True:
            now = time.perf_counter()
            delta = min(now - last, 0.1)
            last = now
            self._drain()
            if not self.running or self.paused:
                if self.paused and self.running:
                    self.phase = "paused"
                self.scene.control(delta if not self.paused else 0.0)
                self._publish_if_due(now)
                time.sleep(0.03)
                continue
            self.scene.control(delta)
            ready = (self.worker is not None and not self.worker.is_alive()
                     and self.result is not None)
            if ready and self.phase in ("thinking", "paused"):
                self._finish()
                last = time.perf_counter()   # playing already advanced the world
            elif self.phase == "done" and now >= self.reset_at:
                self.reset()
            elif self.phase == "unusable answer" and now >= self.retry_at:
                self.phase = "thinking"
                self._begin()
            self._publish_if_due(now)
            time.sleep(0.004)

    def _publish_if_due(self, now: float) -> None:
        if now - self.frame_at > 1.0 / 15.0:
            self._publish()


ENGINE: Engine


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_args) -> None:
        pass

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def _json(self, payload) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        if self.path.startswith("/state"):
            self._json(ENGINE.status_cache)
            return
        if self.path.startswith("/frame.png"):
            payload = ENGINE.frame_bytes
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        body = PAGE.encode("utf-8") if self.path == "/" else b"not found"
        self.send_response(200 if self.path == "/" else 404)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length) or b"{}")
        if self.path.startswith("/load"):
            ENGINE.post({"kind": "load", "path": str(body.get("path") or ENGINE.model_path)})
        elif self.path.startswith("/start"):
            ENGINE.post({"kind": "start"})
        elif self.path.startswith("/stop"):
            ENGINE.post({"kind": "stop"})
        elif self.path.startswith("/task"):
            ENGINE.post({"kind": "task", "task": body.get("task", ENGINE.task)})
        elif self.path.startswith("/pause"):
            ENGINE.post({"kind": "pause", "paused": bool(body.get("paused"))})
        elif self.path.startswith("/reset"):
            ENGINE.post({"kind": "reset"})
        self._json(ENGINE.status_cache)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="/Users/arthur/Documents/code/whitecircle/ministral",
                        help="local path or Hub id of the VLM")
    parser.add_argument("--scripted", action="store_true", help="fixed answers, no weights")
    parser.add_argument("--load", action="store_true", help="load the weights at startup instead of from the page")
    parser.add_argument("--task", default="put the red cube in the box")
    parser.add_argument("--port", type=int, default=8091)
    parser.add_argument("--size", type=int, default=640, help="the frame on the page")
    parser.add_argument("--image-size", type=int, default=320, help="what the model sees")
    parser.add_argument("--keep", type=int, default=3, help="how many pictures stay in context")
    args = parser.parse_args()

    try:
        claim("mj_pilot")
    except ArmBusy as busy:
        print(busy)
        raise SystemExit(1) from busy

    policy = Scripted() if args.scripted else None
    if policy is not None:
        print("scripted policy: no weights loaded")

    global ENGINE
    ENGINE = Engine(policy, args.task, args.size, image_size=args.image_size,
                    keep=args.keep, model_path=args.model)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    if args.load and policy is None:
        ENGINE.load(args.model)
    print(f"pilot on http://127.0.0.1:{args.port}")
    try:
        ENGINE.loop()
    except KeyboardInterrupt:
        server.shutdown()


if __name__ == "__main__":
    main()
