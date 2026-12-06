"""Drive the MuJoCo SO-101 from the browser.

    ./.venv/bin/python tools/mj_play.py            # then open http://127.0.0.1:8090

Physics and pixels are MuJoCo's; the arm moves through our URDF inverse kinematics,
which speaks radians for the same six actuators.

Control frame: the arm's base is the origin, metres.
    right / left  -> +x / -x      (+x is right in the image)
    up / down     -> +y / -y      (+y is away from the viewer)
    z / a         -> up / down    +z / -z
The gizmo drawn into the frame shows those axes, so the mapping is visible rather
than deduced. Clicking the image moves the tool to that table point.

Camera: drag to orbit, shift-drag or right-drag to pan, wheel to zoom, buttons for
all three. The page polls /state and repaints whenever the server's frame counter
moves, so a camera change shows up without any other input.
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
from robot.control import JOINT_SPEED
from mj.scene import CONTROL_UP, Scene
from robot.kinematics import ready_q, reach, tcp_pose, wrap
from robot.model import arm_state

PAGE = """<!doctype html>
<meta charset="utf-8"><title>SO-101 · MuJoCo</title>
<style>
 :root { color-scheme: dark; }
 body { margin:0; background:#11131a; color:#e7e9f0; font:13px ui-monospace,Menlo,monospace;
        display:grid; grid-template-columns: 1fr 300px; height:100vh; }
 #view { display:grid; grid-template-columns:1fr; gap:6px; padding:6px; align-content:center;
         justify-items:center; background:#0d0f14; overflow:hidden; }
 #view figure { margin:0; display:flex; flex-direction:column; align-items:center; gap:4px; min-width:0; }
 #view figcaption { font-size:11px; color:#7d869a; letter-spacing:.05em; text-transform:uppercase; }
 #view figcaption.model { color:#8fd3a7; }
 img { max-width:100%; max-height:100%; cursor:crosshair; touch-action:none;
       user-select:none; -webkit-user-drag:none; }
 body.full { grid-template-columns: 1fr 0; }
 body.full aside { display:none; }
 body.full #view { grid-column: 1 / -1; }
 aside { border-left:1px solid #232838; padding:16px; overflow-y:auto; }
 h1 { font-size:12px; color:#9aa3b8; letter-spacing:.06em; text-transform:uppercase; margin:0 0 10px; }
 #status div { display:flex; justify-content:space-between; line-height:1.9; color:#b9c0cd; }
 #status .k { color:#7d869a; }
 kbd { background:#22262e; border:1px solid #333a45; border-radius:4px; padding:1px 5px; }
 #keys { margin-top:10px; line-height:2; color:#b9c0cd; }
 #cams { display:grid; grid-template-columns:repeat(4, 1fr); gap:6px; margin-top:8px; }
 #cams button { background:#1b1f29; color:#c8cedb; border:1px solid #2b3140; border-radius:6px;
                padding:7px 0; font:inherit; cursor:pointer; }
 #cams button:hover { background:#232936; }
 label { display:flex; gap:8px; align-items:center; margin-top:12px; color:#b9c0cd; }
 #action { font-size:10.5px; line-height:1.55; color:#8fd3a7; margin:0; overflow-x:auto;
           background:#0e1118; border:1px solid #232838; border-radius:6px; padding:8px 10px; }
 #legend { font-size:10.5px; color:#6b7387; margin-top:6px; letter-spacing:.02em; }
 .axis { color:#8b93a3; }
</style>
<div id="view">
  <figure><img id="frame-front" alt="camera" draggable="false"><figcaption class="model">camera — model input</figcaption></figure>
</div>
<aside>
  <h1>tool</h1>
  <div id="status"></div>
  <h1 style="margin-top:18px">model's action</h1>
  <pre id="action">[]</pre>
  <div id="legend">x y z · grip · seconds · roll (rad)</div>
  <h1 style="margin-top:18px">camera</h1>
  <div id="cams">
    <button data-cam="orbit" data-dx="-30">⟲</button>
    <button data-cam="orbit" data-dx="30">⟳</button>
    <button data-cam="orbit" data-dy="-30">▲</button>
    <button data-cam="orbit" data-dy="30">▼</button>
    <button data-cam="zoom" data-dz="1">+</button>
    <button data-cam="zoom" data-dz="-1">−</button>
    <button data-cam="reset" style="grid-column: span 2">reset view</button>
  </div>
  <div id="driving" style="grid-column: span 2; display:grid; gap:6px; margin-top:8px">
    <button id="mode">control: —</button>
    <div id="say" class="k" style="min-height:2.4em"></div>
  </div>
  <h1 style="margin-top:18px">model</h1>
  <div id="launch" style="display:grid; gap:6px">
    <input id="modelpath" list="modelnames" placeholder="adapter or model">
    <datalist id="modelnames">
      <option value="styal/so101-touch-lora-2ep"></option>
      <option value="styal/so101-touch-lora"></option>
      <option value="styal/so101-visual-basics-lora-2"></option>
    </datalist>
    <button id="loadmodel">load model</button>
    <input id="prompt" placeholder="touch the red cube" value="touch the red cube">
    <button id="startpolicy">start</button>
    <button id="stoppolicy">stop</button>
    <div id="loadstate" class="k" style="min-height:1.4em"></div>
  </div>
  <h1 style="margin-top:18px">arm</h1>
  <div id="framelegend" class="k" style="margin-bottom:6px"></div>
  <div id="keys">
    arrows move in the picture, <kbd>a</kbd><kbd>z</kbd> up and down<br>
    <kbd>space</kbd> grip open / close &nbsp;
    <kbd>r</kbd> new cubes &nbsp; <kbd>p</kbd> hand to the model &nbsp;
    <kbd>f</kbd> full screen &nbsp; click the front pane = go there
  </div>
  <label><input type="checkbox" id="full"> full screen (<kbd>f</kbd>)</label>
</aside>
<script>
const frameFront = document.getElementById('frame-front');

const frame = frameFront;        // pointer and click handlers stay on the front pane
const statusBox = document.getElementById('status');
const keys = new Set();
const fullBox = document.getElementById('full');

let closed = false, busy = false, size = 640, shown = -1;
let ENGINE_MODE = 'manual';

function paint(status) {
  size = status.frame_size;
  ENGINE_MODE = status.mode || 'manual';
  if (status.frame !== shown) {
    shown = status.frame;
    frameFront.src = '/frame.png?cam=front&v=' + shown;
  }
  const rows = [
    ['x', status.tcp[0].toFixed(3) + ' m'],
    ['y', status.tcp[1].toFixed(3) + ' m'],
    ['z', status.tcp[2].toFixed(3) + ' m'],
    ['gripper', status.gripper.toFixed(2) + ' rad'],
    ['roll', status.roll.toFixed(0) + '°'],
    ['in box', status.cubes_in_box + ' / 4'],
    ['yaw', (status.camera.yaw * 57.3).toFixed(0) + '°'],
    ['pitch', (status.camera.pitch * 57.3).toFixed(0) + '°'],
    ['distance', status.camera.distance.toFixed(2) + ' m'],
    ['sim', status.sim_time.toFixed(1) + ' s'],
    ['last', status.last],
    ['confidence', status.confidence === undefined ? '—'
       : Math.round(status.confidence * 100) + '%'],
    ['control', status.mode],
    ['episode', status.episode + ' · ' + (status.result || 'running')],
    ['plan', status.plan || '—'],
    ['turns', status.episode_turns + ' / 20'],
    ['touched', status.successes + ' / ' + status.episode],
    ['closest', status.best_mm === null ? '—' : status.best_mm + ' mm'],
  ];
  const modeButton = document.getElementById('mode');
  if (modeButton) {
    modeButton.textContent = 'control: ' + status.mode + '  (p to switch)';
    modeButton.style.borderColor = status.mode === 'policy' ? '#2f6f4f' : '#3a4152';
  }  const legend = document.getElementById('framelegend');
  if (legend) legend.textContent = 'commands are in the gripper’s frame — forward is where the camera looks';
  const loadstate = document.getElementById('loadstate');
  if (loadstate && status.policy) {
    loadstate.textContent = status.policy.loaded
      ? 'loaded ' + status.policy.path
      : (status.policy.requested ? 'loading ' + status.policy.requested + ' ...' : 'no model');
  }
  const say = document.getElementById('say');
  if (say && status.policy) say.textContent = status.policy.answer || '';
  const cell = (value, digits) => value.toFixed(digits);
  const line = w => '{"x": ' + cell(w[0], 3) + ', "y": ' + cell(w[1], 3) + ', "z": ' + cell(w[2], 3) +
                     ', "grip": ' + cell(w[3], 2) + ', "seconds": ' + cell(w[4], 1) +
                     ', "roll": ' + cell(w[5], 3) + '}';
  const lines = status.waypoints.map(w => ' ' + line(w));
  const newline = String.fromCharCode(10);   // no escapes: Python parses this too
  document.getElementById('action').textContent = lines.length
    ? '[' + newline + lines.join(',' + newline) + newline + ']'
    : '[]';
  try {
    statusBox.replaceChildren(...rows.map(([key, value]) => {
      const row = document.createElement('div');
      const k = document.createElement('span'); k.className = 'k'; k.textContent = key;
      const v = document.createElement('span'); v.textContent = value;
      row.append(k, v);
      return row;
    }));
  } catch (error) {
    statusBox.textContent = 'panel error: ' + error;   // loud, not stale
  }
}

document.getElementById('loadmodel').addEventListener('click', () => {
  const path = document.getElementById('modelpath').value.trim();
  if (!path) return;
  document.getElementById('loadstate').textContent = 'loading ' + path + ' ...';
  post('/load', {path});
});
document.getElementById('startpolicy').addEventListener('click', async () => {
  await post('/task', {task: document.getElementById('prompt').value.trim()});
  await post('/mode', {mode: 'policy'});
});
document.getElementById('stoppolicy').addEventListener('click', () => post('/mode', {mode: 'manual'}));
document.getElementById('mode').addEventListener('click', () => {
  const next = (ENGINE_MODE === 'policy') ? 'manual' : 'policy';
  post('/mode', {mode: next});
});
addEventListener('keydown', e => {
  if (e.key === 'p') { post('/mode', {mode: ENGINE_MODE === 'policy' ? 'manual' : 'policy'}); return; }
  if (['ArrowUp','ArrowDown','ArrowLeft','ArrowRight','Space'].includes(e.code)) e.preventDefault();

  if (e.code === 'Space') { closed = !closed; post('/act', {grip: closed ? 1 : 0}); return; }
  if (e.key === 'r') { fetch('/reset', {method:'POST'}).then(r => r.json()).then(paint); return; }
  if (e.key === 'f') { fullBox.checked = !fullBox.checked; document.body.classList.toggle('full', fullBox.checked); return; }
  keys.add(e.key.toLowerCase());
});
addEventListener('keyup', e => keys.delete(e.key.toLowerCase()));

fullBox.addEventListener('change', e => document.body.classList.toggle('full', e.target.checked));

async function post(url, body) {
  const response = await fetch(url, {method:'POST', body: JSON.stringify(body || {})});
  paint(await response.json());
}

// Pointer events with capture: the move keeps arriving after the cursor leaves the
// image, and the browser never gets the chance to start a native image drag.
let drag = null;
frame.addEventListener('pointerdown', e => {
  try { frame.setPointerCapture(e.pointerId); } catch (error) { /* capture is a nicety */ }
  drag = {x: e.clientX, y: e.clientY, moved: 0, pan: e.button === 2 || e.shiftKey};
  e.preventDefault();
});
frame.addEventListener('pointermove', e => {
  if (!drag) return;
  const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
  drag.x = e.clientX; drag.y = e.clientY;
  drag.moved += Math.abs(dx) + Math.abs(dy);
  post('/camera', {mode: drag.pan ? 'pan' : 'orbit', dx, dy});
});
frame.addEventListener('pointerup', e => {
  if (drag && drag.moved < 5 && e.button === 0) {
    const rect = frame.getBoundingClientRect();
    post('/click', {
      u: (e.clientX - rect.left) / rect.width * size,
      v: (e.clientY - rect.top) / rect.height * size,
    });
  }
  drag = null;
});
frame.addEventListener('pointercancel', () => { drag = null; });
frame.addEventListener('contextmenu', e => e.preventDefault());
frame.addEventListener('wheel', e => {
  e.preventDefault();
  post('/camera', {mode: 'zoom', dz: Math.sign(e.deltaY)});
}, {passive: false});

document.getElementById('cams').addEventListener('click', e => {
  const button = e.target.closest('button');
  if (button) post('/camera', Object.assign({mode: button.dataset.cam}, button.dataset));
});

setInterval(async () => {
  if (busy) return;
  const dx = (keys.has('arrowright') ? 1 : 0) - (keys.has('arrowleft') ? 1 : 0);
  const dy = (keys.has('arrowup') ? 1 : 0) - (keys.has('arrowdown') ? 1 : 0);
  const dz = (keys.has('a') ? 1 : 0) - (keys.has('z') ? 1 : 0);
  if (!dx && !dy && !dz) return;
  busy = true;
  try { await post('/act', {dx, dy, dz}); } finally { busy = false; }
}, 90);

// The page follows the server: every frame the engine renders raises its counter,
// and this is what makes a camera move visible without touching the arm at all.
setInterval(async () => {
  const response = await fetch('/state');
  paint(await response.json());
}, 60);

fetch('/state').then(r => r.json()).then(paint);
</script>
"""

# A step is a fraction of the picture, not a number of metres: 1/12 for a trim,
# 1/6 for a stride, 1/3 for a sweep. On this arm at the ready pose those land
# near 15, 30 and 60 mm, but on another lens they land somewhere else and are
# still the right size *in the picture*, which is what the model sees.
FRACTIONS = {"small": 1 / 12, "medium": 1 / 6, "large": 1 / 3}
STEP = 0.012      # metres per key repeat
REACHED = 0.008   # metres of residual that count as arrived, tilt at its weight


class Engine:
    """Owns the simulator. All MuJoCo and rendering happens on the main thread."""

    def __init__(self, seed: int = 0, size: int = 640, fps: float = 30.0,
                 policy: str | None = None, policy_fps: float = 1.0,
                 task: str = "touch the red cube", autostart: bool = False,
                 system: bool = False, box_under_jaw: bool = False) -> None:
        self.size = size
        self.seed = seed
        self.frame_period = 1.0 / fps
        self.policy_fps = float(policy_fps)
        self.task = task
        self.policy = None
        self.policy_path = ""
        self.policy_request = policy or ""
        self.autostart = autostart
        self.mode = "manual"        # the model is loaded but idle until asked
        self.view = "front"         # which camera the frames come from
        self.last_answer = ""
        self.last_command = ""
        self.last_prompt = ""
        self.hint = False
        self.system = system
        self.target_q: np.ndarray | None = None
        self.target_grip = 0.0
        self.scene = Scene(seed, box_under_jaw=box_under_jaw)
        self.arm = arm_state()
        self.q = ready_q(self.arm)
        self.roll = float(self.q[4])
        self.grip = 0.0
        self.last = "home"
        self.scene.set_joints(self.q, self.grip)
        self.scene.control(1.0)
        self.display = min(size, 520)
        # The model reads the fixed camera in front of the bench: the framing the
        # `visual-basics` dataset and the first closed loop were built on.
        self.model_size = 320
        self.model_image = None
        self.prior_image = None
        self.frames: dict[str, bytes] = {}
        self.seed = seed
        self.episodes = 0
        self.plan = ""
        self.successes = 0
        self.best_mm: float | None = None
        self.turns = 0
        self.result = ""
        self.hardware = MujocoArm(self.scene, self.arm)
        # one GPU at a time: rendering and generation both use it, and on a single Metal
        # device two threads doing so produce an empty answer rather than an error
        self.gpu_lock = threading.Lock()
        self.pending: list[dict] = []
        self.lock = threading.Lock()
        self.waypoints: list[list[float]] = []
        self.frame_id = 0
        self.frame_bytes = b""
        self.frame_at = 0.0
        self.status_cache = self._status()
        self._render()
        threading.Thread(target=self._policy_loop, daemon=True).start()

    JUDGE_MM = 28.0        # fingertip this close to the cube's centre is a touch

    def tool_tip(self) -> np.ndarray:
        """The point between the fingertips: the point the waypoints steer."""
        from robot.model import grasp_offset

        tool, rotation = tcp_pose(self.arm, self.q[:5])
        return tool + rotation @ grasp_offset(float(self.grip))

    def judge_mm(self) -> float | None:
        """Distance from the fingertip to the cube named in the task. The judge, not the
        model: it comes from the simulator and never enters the prompt."""
        colour = self.target_colour()
        if colour is None:
            return None
        cubes = self.scene.state().cubes
        if f"{colour}_cube" not in cubes:
            return None
        cube = np.asarray(cubes[f"{colour}_cube"], dtype=float)
        return 1e3 * float(np.linalg.norm(self.tool_tip() - cube))

    def finish_episode(self, success: bool) -> None:
        self.episodes += 1
        self.successes += int(success)
        distance = self.judge_mm()
        if distance is not None:
            self.best_mm = distance if self.best_mm is None else min(self.best_mm, distance)
        self.result = ("touched" if success else "gave up")
        print(f"episode {self.episodes}: {self.result} after {self.turns} commands, "
              f"{0 if distance is None else round(distance)} mm away", flush=True)
        self.new_episode()

    def new_episode(self) -> None:
        self.plan = ""
        self.seed += 1
        self.scene.reset(self.seed)
        self.q = ready_q(self.arm)
        self.roll = float(self.q[4])
        self.grip = 0.0
        self.scene.set_joints(self.q, self.grip)
        self.scene.control(0.4)
        self.target_q = None
        self.waypoints = []
        self.prior_image = None
        self.turns = 0

    def target_colour(self) -> str | None:
        for colour in ("red", "green", "blue", "yellow"):
            if colour in self.task.lower():
                return colour
        return None

    def target_offset(self):
        """Where the named cube is from the jaws, in the arm's frame, in metres."""
        colour = self.target_colour()
        if colour is None:
            return None
        cubes = self.scene.state().cubes
        if f"{colour}_cube" not in cubes:
            return None
        cube = np.asarray(cubes[f"{colour}_cube"], dtype=float)
        joints = self.scene.joints()
        tool, rotation = tcp_pose(self.arm, joints[:5])
        from robot.model import grasp_offset

        offset = cube - (tool + rotation @ grasp_offset(float(self.grip)))
        return float(offset[0]), float(offset[1]), float(offset[2])

    def _policy_loop(self) -> None:
        """Ask the model at `policy_fps`, and never faster than it can answer.

        The arm keeps moving towards the last waypoint while the next decision is being
        written, which is what a real policy does: the control rate is the model's rate,
        and latency shows up as the arm continuing on its previous intention.
        """
        from vla.parse import parse_answer
        from vla.prompt import state_line

        from vla.policy import VlmPolicy

        while True:
            wanted = self.policy_request
            if wanted and wanted != self.policy_path:
                self.policy_path = ""                      # loading
                try:
                    print(f"loading {wanted} ...", flush=True)
                    with self.gpu_lock:
                        self.policy = VlmPolicy(wanted, max_new_tokens=120)
                    self.policy_path = wanted
                    self.last_answer = f"loaded {wanted}"
                    if self.autostart:
                        self.mode = "policy"
                        self.last = "policy control"
                    print(f"loaded {wanted}", flush=True)
                except Exception as problem:
                    self.policy = None
                    self.last_answer = f"load failed: {problem}"
                    print(self.last_answer, flush=True)
                continue
            started = time.perf_counter()
            if self.mode != "policy" or self.policy is None:
                time.sleep(0.05)
                continue
            try:
                if self.model_image is not None:
                    image = self.model_image
                    joints = np.asarray(self.q, dtype=np.float64)
                    from vla.prompt import state_line

                    # the waypoint contract: the measured state, then a JSON object
                    text = (f"Task: {self.task}\n"
                            + state_line(joints[:5], float(self.grip),
                                         float(self.roll), self.last))
                    self.last_prompt = text
                    conversation = []
                    if self.system:
                        from vla import prompt as prompt_text

                        conversation.append({"role": "system", "content": [
                            {"type": "text", "text": prompt_text.SYSTEM}]})
                    # the contract the waypoint dataset was recorded under: the scene
                    # before the last move, then after it, so the model can see what its
                    # own last command did
                    before = self.prior_image if self.prior_image is not None else image
                    images = [before, image]
                    self.prior_image = image
                    conversation.append({"role": "user", "content": [
                        {"type": "image"}, {"type": "image"},
                        {"type": "text", "text": text}]})
                    with self.gpu_lock:
                        answer = self.policy(images, conversation)
                    self.last_answer = (answer.strip().splitlines()[0][:160]
                                        if answer.strip() else "")
                    parsed = parse_answer(answer)
                    if parsed.usable:
                        self.post({"waypoint": parsed.waypoints[0].as_list()})
                    continue
            except Exception as problem:                     # never kill the viewer
                self.last_answer = f"policy error: {problem}"
            elapsed = time.perf_counter() - started
            time.sleep(max(0.0, 1.0 / self.policy_fps - elapsed))

    def _render(self) -> None:
        """One camera every frame: the page shows it, and it is what the model reads."""
        with self.gpu_lock:
            front = self.scene.render(camera="front", size=self.display)
        buffer = BytesIO()
        Image.fromarray(front).save(buffer, format="JPEG", quality=88)
        self.frames = {"front": buffer.getvalue()}
        self.model_image = Image.fromarray(front).resize(
            (self.model_size, self.model_size), Image.LANCZOS).convert("RGB")
        self.frame_bytes = self.frames["front"]
        self.frame_id += 1
        self.frame_at = time.perf_counter()
        self.status_cache = self._status()

    def _status(self) -> dict:
        state = self.scene.state()
        tcp, _ = tcp_pose(self.arm, self.q)
        right, forward, _ = self.scene.control_axes()
        return {
            "joints": [round(float(value), 3) for value in self.q],
            "gripper": round(float(self.scene.data.ctrl[5]), 3),
            "tcp": [round(float(tcp @ right), 3), round(float(tcp @ forward), 3),
                    round(float(tcp @ CONTROL_UP), 3)],
            "cubes_in_box": self.scene.cubes_in_box(),
            "cubes": {name: [round(float(v), 3) for v in pos] for name, pos in state.cubes.items()},
            "frame_size": self.size,
            "frame": self.frame_id,
            "camera": self.scene.camera_state(),
            "roll": round(float(np.degrees(self.roll)), 1),
            "waypoints": self.waypoints,
            "sim_time": round(float(self.scene.data.time), 2),
            "last": self.last,
            "mode": self.mode,
            "view": self.view,
            "prompt": self.last_prompt,
            "command": self.last_command,
            "episode": self.episodes,
            "plan": self.plan,
            "result": self.result,
            "episode_turns": self.turns,
            "successes": self.successes,
            "best_mm": None if self.best_mm is None else round(self.best_mm),
            "target_mm": None if self.target_offset() is None else round(
                1e3 * float(np.linalg.norm(self.target_offset())), 0),
            "policy": {"fps": self.policy_fps, "task": self.task,
                       "path": self.policy_path, "requested": self.policy_request,
                       "loaded": self.policy is not None,
                       "answer": self.last_answer},
            "target": None if self.target_q is None else [round(float(v), 3) for v in self.target_q],
        }

    def post(self, action: dict) -> None:
        with self.lock:
            self.pending.append(action)

    def take(self) -> dict | None:
        with self.lock:
            return self.pending.pop(0) if self.pending else None

    def _record(self) -> None:
        """Append the pose just reached, in the format the model has to emit.

        The last four are kept, because four waypoints is one chunk: what the
        policy would answer for one look at the scene.
        """
        tcp, _ = tcp_pose(self.arm, self.q)
        right, forward, _ = self.scene.control_axes()
        waypoint = [round(float(tcp @ right), 3), round(float(tcp @ forward), 3),
                    round(float(tcp[2]), 3), round(float(self.grip), 2), 0.4,
                    round(float(self.roll), 2)]
        self.waypoints = (self.waypoints + [waypoint])[-4:]

    def _move_to(self, target: np.ndarray, roll: float | None = None) -> str:
        """IK, with a bisection fallback and the shortfall reported in the panel.

        A target the arm cannot meet becomes the nearest pose it can: going as far
        as possible beats freezing, and the panel says how far short it stopped.
        The commanded roll rides along, so moving does not undo a jaw turn.
        """
        roll = self.roll if roll is None else roll
        solution, fraction = reach(self.arm, self.q, target, roll=roll)
        self.q = solution.q
        if fraction >= 1.0 and solution.cost < REACHED:
            return "ok"
        if fraction > 0.0:
            return f"short ({fraction:.2f})"
        return "%.0f mm, %.0f deg short" % (1e3 * solution.position_error, np.degrees(solution.angle_error))

    def _manual(self, action: dict, key: str) -> bool:
        """True when this is a hand-driven action, which takes control back at once."""
        if key not in action:
            return False
        if action is not None and "mode" not in action:
            if self.mode != "manual":
                self.mode = "manual"
                self.last = "manual control"
        self.target_q = None
        return True

    def _plan_tool(self, target: np.ndarray, roll: float | None = None) -> str:
        """Aim at a tool position and let the tick move the arm there.

        The manual keys used to jump the joints to the IK answer on every repeat, which is
        a 12 mm teleport eleven times a second. A target is the same maths but the arm
        travels at the joint speed it is allowed, so holding a key is a smooth move and a
        single press is one small glide.
        """
        roll = self.roll if roll is None else roll
        solution, fraction = reach(self.arm, self.q, target, roll=roll)
        self.target_q = solution.q
        self.target_grip = self.grip
        self.roll = roll
        if fraction >= 1.0 and solution.cost < REACHED:
            return "ok"
        if fraction > 0.0:
            return f"short ({fraction:.2f})"
        return "%.0f mm, %.0f deg short" % (
            1e3 * solution.position_error, np.degrees(solution.angle_error))

    def _plan_waypoint(self, values) -> None:
        """A model waypoint becomes a joint target the arm moves towards, not a jump."""
        from robot.frame import from_graph
        from robot.model import grasp_offset

        x, y, z, grip, roll = (float(v) for v in values[:5])
        _, rotation = tcp_pose(self.arm, self.q)
        target = from_graph(x, y, z) - rotation @ grasp_offset(grip)
        solution, fraction = reach(self.arm, self.q, target, roll=roll)
        self.target_q = solution.q
        self.target_grip = grip
        self.last = "policy ok" if fraction >= 1.0 else f"policy short ({fraction:.2f})"

    def apply(self, action: dict) -> None:
        if "view" in action:
            self.view = "front"
            self.frame_at = 0.0                       # redraw at once, not on the next tick
            self.last = f"view {self.view}"
            return
        if "mode" in action:
            self.mode = "policy" if action["mode"] == "policy" else "manual"
            if self.mode == "manual":
                self.target_q = None
            self.last = f"{self.mode} control"
            return
        if "load" in action:
            self.policy_request = str(action["load"])
            self.policy = None
            self.policy_path = ""
            self.mode = "manual"
            self.last = f"loading {action['load']}"
            return
        if "task" in action:
            self.task = str(action["task"])
            self.last = f"task: {self.task}"
            return
        if "waypoint" in action:
            self._plan_waypoint(action["waypoint"])
            return
        if action.get("reset"):
            self.seed += 1
            self.scene.reset(self.seed)
            self.q = ready_q(self.arm)
            self.roll = float(self.q[4])
            self.grip = 0.0
            self.last = "home"
            self.waypoints = []
            self.scene.set_joints(self.q, self.grip)
            return
        elif "camera" in action:
            camera = action["camera"]
            mode = camera.get("mode")
            if mode == "orbit":
                self.scene.orbit(float(camera.get("dx", 0)) * 0.01, float(camera.get("dy", 0)) * 0.01)
            elif mode == "pan":
                self.scene.pan(float(camera.get("dx", 0)), float(camera.get("dy", 0)))
            elif mode == "zoom":
                self.scene.zoom(1.10 if float(camera.get("dz", 1)) > 0 else 0.91)
            elif mode == "reset":
                self.scene.reset_view()
            else:
                return
            self.last = f"camera {mode}"
            return   # looking around is not an action; it must not enter the chunk
        elif self._manual(action, "roll"):
            # Turn the jaws in place: the tool stays where it is and only the grab
            # spins, so a cube can be approached broadside or edge-on.
            self.roll = wrap(self.roll + np.radians(float(action["roll"])))
            tcp, _ = tcp_pose(self.arm, self.q)
            self.last = self._plan_tool(tcp)
        elif self._manual(action, "click"):
            u, v = action["click"]
            eye, direction = self.scene.ray(float(u), float(v), size=self.size)
            tcp, _ = tcp_pose(self.arm, self.q)
            # The click names a patch of table, not a point at the tool's height:
            # intersecting at the tool's own z sends the tool past whatever you
            # clicked, which reads as "it ignored me".
            if abs(direction[2]) < 1e-6:
                self.last = "no plane"
                return
            distance = (0.0 - eye[2]) / direction[2]
            if distance <= 0.0:
                self.last = "behind camera"
                return
            target = eye + direction * distance
            target[2] = float(tcp[2])
            self.last = self._plan_tool(target)
        else:
            if self.mode != "manual":
                self.mode = "manual"                 # a key press takes the arm back
                self.last = "manual control"
            self.target_q = None
            self.grip = float(action.get("grip", self.grip))
            dx, dy, dz = (float(action.get("dx", 0.0)), float(action.get("dy", 0.0)),
                          float(action.get("dz", 0.0)))
            # The arrows are in the frame of the picture on the page: one camera, so
            # "left" is left on screen and nothing else has to be reconciled.
            _, rotation, _ = self.scene.camera_frame("front")
            right, up, back = rotation[:, 0], rotation[:, 1], rotation[:, 2]
            delta = (right * dx + up * dy + (-back) * dz) * STEP
            tcp, _ = tcp_pose(self.arm, self.q)
            self.last = self._plan_tool(tcp + delta)
        self.scene.set_joints(self.q, self.grip)
        self._record()

    def tick(self, dt: float) -> None:
        while True:
            action = self.take()
            if action is None:
                break
            try:
                self.apply(action)
            except Exception as problem:      # one bad command must not kill the viewer
                self.last = f"rejected {list(action)}: {problem}"
        # A model target is approached at the joint speed the arm is allowed, so a slow
        # policy produces slow motion rather than teleports: the arm spends the interval
        # between decisions travelling towards what it was last told.
        if self.target_q is not None:
            step = JOINT_SPEED * min(dt, 0.1)
            delta = self.target_q - self.q
            travel = float(np.abs(delta).max())
            if travel <= step:
                self.q = self.target_q.copy()
                self.grip = self.target_grip
                self.target_q = None
            else:
                self.q = self.q + delta * (step / travel)
                self.grip += np.clip(self.target_grip - self.grip, -step, step)
            self.scene.set_joints(self.q, self.grip)
        # The world advances by the wall clock, so the simulation runs in real time
        # whether or not a key is pressed and whatever the render costs.
        self.scene.control(min(dt, 0.1))
        if self.mode == "policy":
            distance = self.judge_mm()
            if distance is not None and distance <= self.JUDGE_MM:
                self.finish_episode(True)
            elif self.turns >= 20:
                self.finish_episode(False)

    def loop(self) -> None:
        last = time.perf_counter()
        while True:
            start = time.perf_counter()
            self.tick(start - last)
            last = start
            if start - self.frame_at >= self.frame_period:
                self._render()
            time.sleep(0.002)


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
            name = "front"
            payload = ENGINE.frames.get(name) or ENGINE.frame_bytes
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
        if self.path.startswith("/camera"):
            ENGINE.post({"camera": body})
        elif self.path.startswith("/click"):
            ENGINE.post({"click": [body.get("u", 0.0), body.get("v", 0.0)]})
        elif self.path.startswith("/view"):
            ENGINE.post({"view": body.get("view", "front")})
        elif self.path.startswith("/load"):
            ENGINE.post({"load": body.get("path", "")})
        elif self.path.startswith("/task"):
            ENGINE.post({"task": body.get("task", "")})
        elif self.path.startswith("/ego"):
            ENGINE.post({"ego": body.get("ego", body)})
        elif self.path.startswith("/mode"):
            ENGINE.post({"mode": body.get("mode", "manual")})
        elif self.path.startswith("/act"):
            ENGINE.post(body)
        elif self.path.startswith("/reset"):
            ENGINE.post({"reset": True})
        self._json(ENGINE.status_cache)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8090)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--size", type=int, default=640)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--policy", default="", help="a model or adapter that drives the arm")
    parser.add_argument("--policy-fps", type=float, default=1.0,
                        help="decisions per second, which is the control rate")
    parser.add_argument("--task", default="touch the red cube")
    parser.add_argument("--system", action="store_true",
                        help="send vla/prompt.py's system message; the adapters were trained "
                             "without one, so it is off by default")
    parser.add_argument("--box-under-jaw", action="store_true",
                        help="start the box directly below the jaws")
    parser.add_argument("--autostart", action="store_true",
                        help="drive as soon as the model is loaded, instead of waiting for p")
    args = parser.parse_args()

    try:
        claim("mj_play")
    except ArmBusy as busy:
        print(busy)
        raise SystemExit(1) from busy

    global ENGINE
    ENGINE = Engine(args.seed, args.size, args.fps, args.policy or None,
                    args.policy_fps, args.task, args.autostart, args.system,
                    args.box_under_jaw)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"mujoco viewer on http://127.0.0.1:{args.port}  (ctrl-c to stop)")
    try:
        ENGINE.loop()
    except KeyboardInterrupt:
        server.shutdown()


if __name__ == "__main__":
    main()
