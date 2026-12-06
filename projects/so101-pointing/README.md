# arm-lab

The SO-101 in MuJoCo: real physics, real renders, and a browser you can drive it from.
This is the Halo Competition entry, track `ft-mistral`: a Ministral 3B adapter that
points at tabletop objects from one camera and answers the arm's primitive contract.

- `tools/`: the dataset builders, the trainers, the lab and the evals
- `vla/`: the contract parser; `robot/`, `mj/`: kinematics and the MuJoCo scene
- `tests/`: the suite, run with `pytest projects/so101-pointing/tests`
- datasets and adapters live on Hugging Face; `data/` is never committed

## What runs

```bash
./.venv/bin/python tools/mj_play.py        # drive it by hand,  http://127.0.0.1:8090
./.venv/bin/python tools/mj_pilot.py --model <path>   # let the VLM drive, :8091, load from the page
./.venv/bin/python -m pytest tests -q      # 80 invariants, a few seconds
```

The two controllers take a lock (`/tmp/arm_lab_control.pid`), so only one drives the arm
at a time; the second refuses to start and names the process that holds it.

The frame is the arm's own, laid out like graph paper: **the base is the origin**,
+x to the right of the arm, +y away across the table, +z up, in metres. A 10 cm grid
is drawn on the table, which is also what the model sees: both scripts render the
same picture.

The camera is in front of and above the arm, looking back at it — a viewpoint, not a
frame. It therefore sees the two horizontal axes mirrored: **+x runs to the left of
the picture and +y comes toward you**. That is the price of a frame that does not
move when the view does; orbit behind with the camera buttons if you want the picture
to agree with the numbers.

`→` is +x, `↑` is +y, `z`/`a` are ±z, `q`/`e` turn the jaws about the tool axis,
space toggles the gripper, `r` re-randomises the cubes. An axis gizmo drawn on the table shows x, y and z in the
image, and clicking anywhere moves the tool to that point of the table at its
current height. A checkbox inverts y if the sign reads backwards.

The coordinates on screen are the same numbers the waypoint actions carry, so what
the keys do, what the model outputs and what the panel reports are one frame.

**The panel prints the answer.** Every move, jaw turn and grip change is appended to
a four-waypoint chunk in the exact format the policy has to emit, so the manual
control doubles as a preview of the training target:

```
[0.070, -0.154, 0.120, 0.00, 0.4, -0.130]     x, y, z (m, arm frame)
[0.082, -0.153, 0.120, 0.00, 0.4, -0.130]     grip 0 open .. 1 shut
[0.082, -0.153, 0.120, 0.00, 0.4,  0.290]     seconds to reach it
[0.082, -0.153, 0.120, 1.00, 0.4,  0.290]     roll (rad)
```

Camera moves are excluded — looking around is not an action — and `r` clears the
chunk.

**Camera.** Drag to orbit, shift-drag or right-drag to pan, wheel to zoom. The keys
keep the frame drawn by the gizmo rather than following the camera: a fixed operator
frame is what makes them repeatable, and orbiting is for looking, not for steering.
Projection, ray casting and the gizmo are all recomputed from the live camera, so a
click lands where you click from any angle.

**The picture follows the server.** The engine raises a frame counter every time it
renders, and the page polls `/state` and reloads the image whenever that counter
moves. Without this, a camera move changed the scene and the page never asked for
the new frame — which looks exactly like a drag that does nothing.

**Size.** 640 px by default, `f` or the checkbox for full screen, and
`tools/mj_play.py --size 800` for a bigger frame — up to the 960-pixel buffer the
model declares. The image element must not be draggable, or the browser starts a
native image drag on mousedown and no mousemove ever reaches the orbit handler.

## Pointing at the fingertip

Before training anything, a person plays the model: click where the fingertips meet, and
a projection matrix falls out of the clicks. Twelve spread poses fit a camera and four
held-out poses check it; the final fit then uses every accepted click. A click on the cube
becomes a ray in the arm's frame, and the ray meets the bench.

```bash
./.venv/bin/python tools/calib_lab.py --port 8092     # http://127.0.0.1:8092
```

Calibration interpolates directly between known joint poses at 4 rad/s, with the jaws
shut. The poses are ordered to reduce travel and keep every fingertip above the bench.
Control moves at 1.7 rad/s and slows to 0.65 rad/s near the bench. A jaw opening waits
until the measured fingertip is 6 cm above the bench; closing still happens at the cube
when a pick needs it. The page pulls frames at about 22 a second without overlapping
frame requests.

The page has two modes. **Calibrate** steps through 16 poses and records your clicks only
after the rendered arm has stopped. The panel shows progress and motion state, and **undo
last click** repeats one pose instead of restarting. Props are invisible, collision-free
and frozen during calibration, then return at exactly their saved poses. The matrix is
written to `data/camera.json`; **use saved camera** restores both the camera and the
visible props. **Control** is where clicks command the arm.

Once the camera exists, a click *is* an argument and the arm executes it — the shape a
policy answers in, with no human in between:

```
{"action": "touch", "object": [508, 396]}
{"action": "go",    "object": [508, 396]}
{"action": "pick",  "object": [508, 396]}
{"action": "push",  "object": [508, 396], "toward": [570, 410]}
```

The model names the intent and points at pixels. It never writes metres, a joint angle or
a trajectory. `push` takes two clicks: the object, then the destination. The controller
derives the point behind the cube from that line, goes around the cube rather than over
it, and reports how far it moved toward the target and how far off line. A line outside
the arm's reach is refused before moving. `place` is not exposed until a pick can lift.

`vla/primitives.py` is the model contract and parser for these four actions. The older
metric waypoint contract in `vla/schema.py` remains for the existing waypoint policy tools.

### Reasoning model in the simulation

The reasoning checkpoint drives the same lab headlessly through the primitive contract:

```bash
./.venv/bin/python tools/try_primitive_policy.py \
  --model mistralai/Ministral-3-3B-Reasoning-2512 \
  --task "push the yellow cube toward the red one" --turns 3
```

The tool uses `data/camera.json` when it loads. Without one it calibrates from the
simulator's own fingertips and says so; that fallback is for simulation only and does not
write the camera back. Each turn sends one 640-pixel frame and the measured arm state,
prints the model's answer, executes the parsed primitive, and appends the decision to
`data/primitive-policy.jsonl`. Use `--dry-run` to inspect the first decision without
moving the arm.

For the live browser view, leave the lab running and drive it from another process:

```bash
./.venv/bin/python tools/calib_lab.py --port 8092
./.venv/bin/python tools/policy_client.py --url http://127.0.0.1:8092 \
  --task "touch the green cube" --turns 2
```

`policy_client.py` loads the saved camera when the lab has not already done so, sends the
current frame to the model, and posts the chosen primitive back. The pixel is the model's
own; there is no colour detector. The first decision gets a short `[THINK]` pass with 512
tokens, and every later decision uses the fast 192-token budget. If the first thinking
answer is incomplete, it retries once in fast mode. `--fast-only` skips thinking.

The lab page also has a **model** panel: a task field, model field, **start model** and
**stop model** buttons, and the streamed answer. Start runs the model in a worker thread,
so the page and arm stay responsive. Stop takes effect after the current decision
finishes. The model loads from the saved camera and waits if the lab is still calibrating.
The model's own pixel is drawn on the frame as a red marker, with its coordinates
written below the status. The same red cross is drawn into the next image the model
receives, and the prompt says it marks the pixel chosen on the previous turn.

### Question-type gallery

One scene showing every planned pointing family, with the source object outlined and the
target marked:

```bash
./.venv/bin/python tools/make_question_viz.py
open data/question-viz/index.html
```

“Closest corner” is defined as closest to the camera eye. Image offsets are pixels;
centimetre offsets are world-bench distances projected into the image. The gallery also
has fixed-jaw, moving-jaw, between-jaws and nearest-jaw-tip questions, labelled from the
simulated gripper geoms.

### Group loop before GRPO

The model's own pixel is still coarse. This loop samples a group of answers for one
frame, scores each against the simulator's cube position, refines the best pixel, executes
it, and writes the whole group with rewards:

```bash
./.venv/bin/python tools/improve_primitive.py \
  --task "touch the green cube" --samples 4 --turns 3
```

`data/improve/groups.jsonl` holds one state per line with all sampled candidates, their
rewards, the refined target and the execution result. The refinement uses simulator
labels and is data collection only; it is not part of the deployed policy. This is the
group format GRPO needs.

The grounding probe compares information conditions on the same frame:

```bash
./.venv/bin/python tools/probe_grounding.py --colors green red
```

For the green cube, plain, state, rulers, grid and a correct-cell hint all stayed between
183 and 254 mm; a previous red cross reached 59 mm. For red, plain already reached 32 mm.
Repeated cross feedback oscillated between two wrong pixels, so it is not a reliable
controller. `data/grounding-probe.json` holds the answers and errors.

### Pointing sample

A small sample of the first pointing dataset, with cubes, slabs, prisms and cylinders:

```bash
./.venv/bin/python tools/make_pointing_dataset.py --scenes 20
open data/pointing-sample/sample.html
```

Each row has one instruction and the exact simulator pixel. The HTML shows the image with
a red dot on the labelled point, plus the integer target and metadata. The sample is
inspection only; it does not run the model.

The full dataset is private at
[huggingface.co/datasets/styal/visual-pointing](https://huggingface.co/datasets/styal/visual-pointing):
300 scenes, 966 rows, split by scene seed into 772 train and 194 validation rows. Build it
with `tools/build_visual_pointing.py`. The v2 and crop datasets and both adapters are
private too; they must be made public for the final submission.

A local pointing website loads the adapter, accepts an uploaded image, and can fetch the
current arm camera from the running lab:

```bash
./.venv/bin/python tools/calib_lab.py --port 8092
./.venv/bin/python tools/pointing_web.py --port 8093
open http://127.0.0.1:8093
```

Press **use current arm camera**, type the request, and press **point**. The page shows
the exact 640 by 640 image the model saw, the returned pixel and the model's JSON. The
site uses the mix adapter and asks for the `col`/`row` pair, the shape that scored best on
full frames; the crop controls are removed.

A LoRA adapter is public at
[huggingface.co/styal/visual-pointing-lora](https://huggingface.co/styal/visual-pointing-lora).
It trains both the Pixtral vision attention and the language layers, keeps the best
checkpoint by held-out pixel distance, and records the baseline and final metrics.
On 24 held-out rows, mean distance fell from 140.9 px to 24.25 px; the median is 22.4 px
and the 90th percentile is 40.7 px.

The crop probe on 16 held-out rows found full-image error at 19.05 px, a 240 px oracle
crop at 30.19 px and a 320 px oracle crop at 40.42 px. Cropping without training on crops
makes the adapter worse, so crop refinement needs its own training data. The private
[visual-pointing-crop](https://huggingface.co/datasets/styal/visual-pointing-crop)
dataset adds a 320 px crop row for every v2 row; build it with
`tools/build_visual_pointing_crop.py`.

A private crop adapter at
[huggingface.co/styal/visual-pointing-lora-crop](https://huggingface.co/styal/visual-pointing-lora-crop)
was trained for one full epoch over 11,106 rows. On 24 held-out rows its global
original-image error is 12.23 px mean, 9.98 px median and 25.94 px p90. Crop-row
errors are mapped back before scoring.

The private
[visual-pointing-mix](https://huggingface.co/datasets/styal/visual-pointing-mix)
adds **5.00%** description rows from `styal/visual-basics`, interleaved through the
pointing rows. Pixel evaluation uses only the point rows.

Point rows also vary the answer shape, so the model cannot tie the pixel to one key name:

```json
{"point": [u, v]}
{"pixel": [u, v]}
{"target": [u, v]}
{"object": [u, v]}
{"u": 431, "v": 319}
{"col": 431, "row": 319}
```

`answer_key` and `answer_style` name the shape, and three system-prompt voices cycle with
it. `tools/answer_formats.py` writes and parses every shape; the trainer reads the shape
the row asked for and falls back to any other shape it finds.

The shape matters at inference. On 24 held-out full frames, asked with one fixed prompt,
the mix adapter scores:

| prompt | mean px | misses |
|---|---|---|
| `col` / voice 0 | 13.79 | 0 |
| `uv` / voice 0 | 13.83 | 0 |
| `pixel` / voice 2 | 15.22 | 0 |
| `point` / voice 0 | 16.19 | 0 |

The crop adapter on the same frames and prompt scores 21.9 px and answers only 2 of 24
`col` requests, so the site uses the mix adapter with `col`. Sweep it again with
`tools/probe_prompts.py`; `tools/probe_adapters.py` splits the error into full and crop
rows.

A v2 experiment with 600 scenes, four prompt variants and feature targets is at
[huggingface.co/styal/visual-pointing-lora-v2](https://huggingface.co/styal/visual-pointing-lora-v2).
It scored 40.33 px on the same 24 rows, so v1 remains the website default. The v2 model
card records the comparison.

`touch` is the one to use for the task: the judge is contact within 28 mm. The lab scores
the rendered fingertip's closest approach to the cube's original position, before a
contact can push the cube away. `pick` closes and reports; it does not lift. In one seed-0
run with 1 px of click noise, green, yellow and red closed 6, 3 and 6 mm from their cube
centres. The cube still does not reliably come up with the jaws.

The pixel becomes a ray, the ray meets the bench at z = 0.015, and the action sets the
height the jaws finish at. The gripper is asymmetric: the point between the pads moves 5 cm
sideways and about 4 cm along the tool as the jaws shut. Touch and travel aim between the
open pads; a grab aims at the 75%-closed grasp point so the pads straddle the cube. A hover
comes down from 7.5 cm where the arm cannot reach that high over a far corner.

`vla/calib.py` holds the DLT (normalised, with RANSAC) and the pixel-to-ray maths; the page
never sees the simulator's camera pose. In the same seed-0 run, held-out reprojection was
0.47 px and camera-centre error was 24.2 mm. The 18-point bench sweep finished with 1–3 mm
aim error and no failures.

## What the model sees and answers

One camera, the fixed view in front of the bench — the framing `styal/visual-basics` shows
and the first closed loop was built on. Each decision is two pictures, the scene before the
last move and after it, and the answer is waypoint JSON from `vla/prompt.py`:

```bash
./.venv/bin/python tools/mj_play.py --port 8090 --system --policy mistralai/Ministral-3-3B-Instruct-2512-BF16
./.venv/bin/python tools/try_act.py --seconds 150      # the same, headless
```

The wrist camera, the command words that went with it, and the Depth Pro depth map are in
`archive/` and in the git history; nothing here uses them.

## The pilot

`tools/mj_pilot.py` closes the loop: render a frame, ask Ministral for four waypoints,
validate them, drive the arm, look again. The page shows the reasoning while it is being
written, the array it produced, and whether that array survived validation — the parse
verdict is the number that matters for a 3B that has never emitted a waypoint.

The pilot starts **without weights** and answers immediately. The page has the model
path, a **load weights** button, and **start / stop / pause / new episode** — nothing
needs a terminal. Loading runs on the main loop, because building the model on a worker
thread while MuJoCo holds its GL context on the main thread killed the process with no
traceback; the page shows `loading model` and keeps answering from its cached state.
`--load` preloads at startup instead, `--scripted` skips the weights entirely.

Every turn carries **two pictures**: the scene before the last move and after it, so the
model can compare what it expected with what happened. Its sentence has to say what
changed, whether the move worked and where the cube is now:

```
I moved the jaws 6 cm down. The jaws are over the red cube.
{"x": 0.14, "y": 0.201, "z": 0.01, "grip": 0.65, "roll": -0.128}
```

The action has no duration: a vision model cannot judge time, and asking it to produced a
20 cm lurch in 0.2 s beside a 2 cm nudge in 0.6 s. The controller moves at 0.8 rad/s,
taking as long as the distance needs.

The contract is **one waypoint per turn**, written as a JSON object:

```
{"x": -0.15, "y": -0.25, "z": 0.065, "grip": 0.0, "seconds": 0.6, "roll": -0.128}
```

Named keys rather than a positional array, measured on the same four turns against the
base model: **4/4 valid instead of 3/4**, 70–77 tokens instead of 52–160, 5–7 s instead
of 4–10. A positional array with two numbers swapped is a valid command that sends the
arm somewhere else; a missing key is caught by name. Arrays are still read, so an old
answer is never thrown away.

The model looks, chooses the next single move, the arm executes it, and the next turn
carries a fresh picture, the measured joints and what the last command did. The episode is one conversation, so the model can see the moves
it already made.

Every turn keeps its words, but only the last few keep their picture (`--keep`, default 3,
`--image-size`, default 320). A 640-pixel frame costs about 450 tokens, and replaying a
dozen of them made the prefill, not the model, the slow part: measured 10 s, then 15, then
33 s per turn as the episode grew. With the window it holds at **6 to 11 s per turn**.

Measured on this machine (M5, 16 GB, bf16 on MPS): **17 tokens/s decode, 2.3 s prefill at
one image**. The arm plays in slow motion here — one move per ten seconds — and is real
time on a GPU.

The workspace is narrower than the arm's 30 cm reach, because the gripper is held straight
down: **x −0.22 to 0.28, y −0.28 to 0.12, z 0.05 to 0.15**, measured by sampling joint
space and keeping the poses within 5 degrees of vertical. Below z = 0.05 the jaws hit the
table, and above 0.145 the wrist is on its stop.

## The IK

The model emits waypoints; this is what turns a waypoint into joint angles. It is a
Levenberg–Marquardt solve on two tasks at once — put the tool on the point, and hold
the gripper's approach axis straight down. Five joints against five constraints.

| Property | How |
|---|---|
| Exact derivative | analytic for the tool's displacement, central differences for the tilt; verified against finite differences to 8e-10 |
| Cannot oscillate | a step is taken only if it lowers the error, else it is halved; 8 halvings then stop |
| Cannot stall at a limit | joints pinned at a limit are dropped from the step and the rest re-solved |
| Keeps its posture | a proximal term charges 5 mm per radian away from the pose the solve started from, so a long sweep does not wind the wrist into its stop and flip the elbow |
| Reports failure | `Solution` carries the position error in metres, the tilt in radians and the roll in radians; the panel prints `35 mm, 2 deg short` rather than freezing |
| Turns the grab | `solve(..., roll=θ)` sets the wrist's own joint, which turns the jaws about the tool axis one for one and leaves the tool pointing where it pointed — 0.1 mm of tool motion for a 70° turn |

Measured on 300 points the arm can reach with the tool down, solved from the home
pose: **300/300 within 1 mm and 1°, median 0.4 mm and 0.04°, 3 ms a call**. From a
seed in the wrong elbow basin it still solves 299/300. The tool descends from z =
0.12 to z = 0.013 on the table in 12 mm steps without reconfiguring.

The frame is fixed rather than derived from the camera. It used to be computed from
whatever the viewer was looking at, which reads beautifully under the hand and is
fatal for a dataset: the same point of the table got a different pair of numbers
every time the view moved, and a policy cannot learn a coordinate system that
changes under it. `control_axes()` now returns the arm's own basis, and the camera
is just a camera.

Two conventions cost an hour each to find, both in `mj/scene.py`: MuJoCo's camera
looks down -z with image y *up*, while pixels index *downward*, so projection and
ray casting each need a sign flip; and a click must intersect the **table** plane,
not the plane at the tool's height, or the tool flies past whatever you clicked.

## Where each piece comes from

| Piece | Source | Why |
|---|---|---|
| Scene, physics, rendering | [`lerobot/so101-tabletop-mujoco`](https://huggingface.co/lerobot/so101-tabletop-mujoco), Apache-2.0 | MuJoCo Menagerie's `robotstudio_so101`, a table, four 3 cm cubes, an open box, three cameras |
| Kinematics, IK | `sim/` — the SO-101 URDF chain | one convention for the whole project: joint angles in radians |
| Control | `tools/mj_play.py` | IK from the URDF drives MuJoCo's six position actuators |

The two halves meet exactly: the URDF and the MJCF describe the same robot, the
actuators take radians in the same order, and `tcp_pose()` returns the point between
the jaws — 48.6 mm back along the URDF tool axis, which is where a grasp happens.

```
robot/                the arm, no simulator: model, kinematics, IK, controller, expert
vla/                  the policy, no simulator: prompt, parse, schema, policy backends
mj/                   MuJoCo: scene, physics, rendering — and an Arm implementation
tools/                the apps: drive it by hand, let the VLM drive, record, build
assets/mj/            the scene XML, the Menagerie robot and its STLs (17 MB)
assets/so101/arm.json the chain, tool frame, limits, gripper and home pose
```

`robot/` and `vla/` never import `mj` or `mujoco` — `tests/test_layers.py` enforces it, and
checks it in a fresh interpreter. The simulator is one implementation of `robot.control.Arm`
(three methods: read the joints, command a pose, let time pass), so the controller that
drives MuJoCo today drives a real SO-101 tomorrow, and the offline eval needs no simulator
at all.

## Recording the demonstrations

```bash
./.venv/bin/python tools/record.py --episodes 40 --out data/raw
./.venv/bin/python tools/build_dataset.py --raw data/raw --out data/sft
./.venv/bin/python tools/browse_dataset.py            # look at them, http://127.0.0.1:8092
```

The browser walks the recordings a turn at a time: the frame before the move beside the
one after it, the state the model was given, the sentence it would have said and the
action it would have taken. Arrow keys move between turns, up and down between episodes.

The primitive state line reports how far the jaws actually closed, with no guess about
what is between them:

```
Jaw closure: 81% closed (0% open, 100% shut)
Last command: pick: jaws 81% closed
```

A blocked jaw can be a cube or the bench. The picture shows which, so the model gets the
percentage and decides whether something is inside.

`robot/expert.py` is the teacher: told where a cube and the box are, it writes the eight
moves a person would — approach, descend, close, lift, carry, lower, release, retreat —
and picks and places **13 of 14** cubes. The recorder plays those moves one at a time and
writes a turn per move: the picture, the measured joints, the move, and what came back.
The builder joins the turns into one conversation per episode.

Three things that had to be measured rather than guessed, and cost the afternoon:

- **The tool centre is not where the jaws grip.** The SO-101's moving jaw swings, so the
  point between the fingers sits 5 cm below the tool centre and moves sideways as the jaws
  open. Aiming the tool centre at a cube put the cube under the fixed finger and the
  fingertips on its top face: nothing could be picked up at all. `vla` waypoints now mean
  *where the jaws grip*, and the controller subtracts the offset for the opening.
- **80% open is too wide.** The jaws reach the table before they straddle a 30 mm cube.
  At 65% open and a grasp point 10 mm above the table, six of six lift.
- **The success check was impossible.** A cube resting in the box sits at z = 19 mm and the
  old test wanted more than 20 mm above the box's origin, so no episode could ever score.

## Three things this replaced, and why

- **Our own physics** (`sim/physics.py`, `step.py`, `collide.py`) — gravity,
  friction and contacts hand-written in numpy. MuJoCo's solver is better in every
  way and the gripper is the real one.
- **Our own renderer** (`sim/render.py`, 13k triangles in Python) — MuJoCo renders
  with lighting, shadows and materials at 440 px in a few milliseconds.
- **The three.js viewer** (`web/`) and the hand-placed finger boxes — the arm is
  now drawn from its own model, so the picture cannot disagree with the physics.

## State

```
MuJoCo 4.1.0 · scene compiles to 14 bodies, 6 actuators, 3 cameras
expert: 13/14 cubes picked and placed · 6 episodes recorded in 2.2 s
frame: base at the origin, +x right, +y away, +z up, 10 cm grid on the table
IK: 300/300 reachable points within 1 mm and 1 deg, 3 ms a solve
arm reaches the table under keyboard control: tool z 0.12 → 0.013
40 tests: manifest, scene, IK, workspace, layers, prompt, parse, executor, dataset
```

## Next

1. A scripted expert in this scene (pick a cube, put it in the box) to generate
   demonstrations.
2. Episodes in LeRobot v2.1: `observation.images.front` + `observation.state` +
   `action`, the format both the training rows and the official visualiser take.
3. SFT on the recorded episodes, then vision DPO on expert-vs-policy action chunks.
4. An offline eval that scores a checkpoint on held-out episodes — no simulator at
   judging time, which is what the Halo image's "installs nothing" rule requires.
