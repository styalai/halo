"""Build description scenes and write the conversations a person would have about them.

One page per scene: the picture, the multi-turn conversation, and the geometry the words
came from — so a sentence that reads wrong can be checked against the numbers that wrote
it. Nothing on the page is hand-written: `vla/describe.py` turns positions into words, and
this script only supplies the positions.

    ./.venv/bin/python tools/make_descriptions.py --scenes 6 --out data/describe
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
from io import BytesIO
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mj import props
from mj.scene import CUBE_AREA, Scene
from robot.frame import from_graph, to_graph
from robot.kinematics import ready_q, tcp_pose
from robot.model import arm_state, grasp_offset
from vla import describe
from vla.schema import grip_of

PAGE_HEAD = """<!doctype html><meta charset="utf-8"><title>description samples</title>
<style>
 :root { color-scheme: dark; }
 * { box-sizing: border-box; }
 body { margin:0; background:#0f1117; color:#e7e9f0;
        font:14px/1.55 ui-monospace, SFMono-Regular, Menlo, monospace; }
 header { padding:22px 26px; background:#151824; border-bottom:1px solid #232838; }
 header h1 { margin:0 0 8px; font-size:15px; font-weight:600; letter-spacing:.01em; }
 header p { margin:4px 0; color:#9aa3b8; font-size:13px; }
 header b { color:#cfd5e2; font-weight:600; }
 section { display:grid; grid-template-columns:600px minmax(0,1fr); gap:26px;
           padding:26px; border-bottom:1px solid #1d2130; align-items:start; }
 .shot { position:sticky; top:26px; }
 .shot img { width:100%; border-radius:8px; display:block; }
 .geo { margin-top:12px; font-size:12px; color:#7d869a; }
 .geo table { border-collapse:collapse; width:100%; }
 .geo td, .geo th { text-align:left; padding:2px 10px 2px 0; font-weight:400; }
 .geo th { color:#5f6879; }
 .chat { display:flex; flex-direction:column; gap:14px; }
 .turn { display:flex; gap:10px; align-items:flex-start; }
 .who { flex:0 0 74px; color:#5f6879; font-size:12px; padding-top:8px; text-transform:uppercase;
        letter-spacing:.08em; }
 .bubble { border-radius:10px; padding:10px 14px; max-width:100%; white-space:pre-wrap; }
 .user .bubble { background:#1b2130; color:#c9d0de; border:1px solid #262c3d; }
 .assistant .bubble { background:#16241d; color:#d7efe0; border:1px solid #1f3a2c; }
 .chip { display:inline-block; margin-left:8px; padding:1px 7px; border-radius:5px;
         background:#232a3b; color:#8b93a7; font-size:11px; vertical-align:1px; }
 .tag { display:inline-block; margin:0 0 2px; padding:1px 7px; border-radius:5px;
        background:#1d2536; color:#7f889c; font-size:11px; }
</style>"""


# How far each joint may wander from the ready pose. Wide enough that the arm can put its
# fingertips on the table and lift them overhead; the wrist roll turns freely.
POSE_SPREAD = (0.70, 0.55, 0.55, 0.50, 1.30)
LOW_Z = (0.012, 0.145)     # fingertips just above the table to the wrist stop
HIGH_Z = (0.15, 0.25)      # the raised sixth, well clear of the table
RAISED = 0.15              # share of scenes drawn from HIGH_Z
LOW_TILT, HIGH_TILT = np.radians(35.0), np.radians(70.0)


def sample_pose(arm, rng, avoid=(), tries: int = 240, clear: float = 0.11,
                spread: float = 1.0):
    """A joint configuration for the arm, so the picture is not the ready pose every time.

    A single arm pose in every frame is the same shortcut as a single arm colour: the
    model can learn where the gripper is from the folder, not from the picture. The pose
    is drawn from a height target — fingertips on the table through to the wrist stop,
    and a sixth of scenes well clear of it — because the grasp is a pose the policy spends
    a whole phase in and the corpus used to stop seven centimetres above it.

    Drawn after the objects are placed, and read back from the measured joints, so a pose
    that sags under contact is still described truthfully.
    """
    base = ready_q(arm)
    keep_clear = [np.asarray(point, dtype=float)[:2] for point in avoid]
    raised = rng.random() < RAISED
    target_z = float(rng.uniform(*(HIGH_Z if raised else LOW_Z)))
    tilt_limit = HIGH_TILT if raised else LOW_TILT
    best = None
    for _ in range(tries):
        joints = (base + np.array(POSE_SPREAD) * spread
                  * rng.uniform(-1.0, 1.0, len(base)))
        grip = float(rng.uniform(0.2, 0.7))
        tool, rotation = tcp_pose(arm, joints)
        pointing = rotation @ np.array([0.0, 0.0, 1.0])     # the direction the jaws face
        tilt = float(np.arccos(np.clip(-pointing[2], -1.0, 1.0)))   # 0 is straight down
        if tilt > tilt_limit:
            continue
        point = to_graph(tool + rotation @ grasp_offset(grip))
        if not (-0.22 <= point[0] <= 0.22 and 0.04 <= point[1] <= 0.33):
            continue
        if any(np.hypot(point[0] - other[0], point[1] - other[1]) < clear
               for other in keep_clear):
            continue
        score = abs(point[2] - target_z)
        if best is None or score < best[0]:
            best = (score, joints, grip)
    if best is None:
        return base, 0.0
    return best[1], best[2]


def place(scene: Scene, rng, count: int, avoid=None,
          spacing: float | None = None) -> tuple[list[dict], dict]:
    """Props on the table, spread over both sides and both ends of the depth range.

    The four corners of the picture are what the questions are about; a draw that puts
    every prop on one side makes half the question kinds answerable with "nothing".

    `spacing` defaults to the bench gap between props; a smaller one lets two props sit
    close together, the way a real bench has them.
    """
    model = scene.model
    right, forward, _ = scene.control_axes()
    box_at = to_graph(scene.data.xpos[scene._body("box")])[:2]
    gap = props.SPACING if spacing is None else float(spacing)
    keep_clear = np.atleast_2d(np.asarray(box_at, dtype=float))
    if avoid is not None:
        keep_clear = np.vstack([keep_clear, np.atleast_2d(np.asarray(avoid, dtype=float))])
    spots = props.scatter(rng, count, CUBE_AREA, avoid=keep_clear, spacing=gap)
    order = sorted(range(len(spots)), key=lambda index: spots[index][1])

    def clear(index: int, candidate) -> bool:
        if any(np.linalg.norm(np.asarray(candidate) - point) < 0.13 for point in keep_clear):
            return False
        return all(np.linalg.norm(np.asarray(candidate) - spots[other]) >= gap
                   for other in range(len(spots)) if other != index)

    for index, low, high in ((order[0], 0.12, 0.15), (order[-1], 0.23, 0.265)):
        for _ in range(40):
            candidate = np.array([spots[index][0], rng.uniform(low, high)])
            if clear(index, candidate):
                spots[index] = candidate
                break
    for positive in (False, True):
        xs = [spot[0] for spot in spots]
        if (max(xs) > 0.02) if positive else (min(xs) < -0.02):
            continue
        index = int(np.argmax(xs)) if positive else int(np.argmin(xs))
        for _ in range(40):
            candidate = np.array([(1 if positive else -1) * rng.uniform(0.06, 0.19),
                                  spots[index][1]])
            if clear(index, candidate):
                spots[index] = candidate
                break

    # The box is named by its colour too, so no prop may share it in the same scene:
    # "the purple box" beside "the purple slab" is a question with two right answers.
    pool = [(shape, colour) for shape in props.SHAPES for colour in props.COLOURS
            if colour != scene.box_colour]
    chosen = rng.choice(len(pool), size=min(count, len(spots)), replace=False)
    shown: list[dict] = []
    for index, (shape, colour) in enumerate(pool):
        if index not in chosen:
            continue
        body = scene._body(props.name_of(shape, colour))
        gx, gy = spots[len(shown)]
        scale, size_word = props.size_of(rng)
        model.geom_size[model.body_geomadr[body]] = props.scaled_extent(shape, scale)
        height = props.EXTENT[shape][2] * scale if shape != "prism" else props.EXTENT[shape][2]
        world = right * gx + forward * gy
        props.show(scene, body, list(props.COLOURS[colour]),
                   [float(world[0]), float(world[1]), float(height)])
        shown.append({"shape": shape, "colour": colour, "size": size_word,
                      "scale": round(float(scale), 2), "x": float(gx), "y": float(gy)})

    box_xyz = to_graph(scene.data.xpos[scene._body("box")])
    box = {"colour": scene.box_colour, "x": float(box_xyz[0]), "y": float(box_xyz[1])}
    return shown, box


def jaws3_of(scene: Scene, arm) -> tuple[float, float, float]:
    joints = scene.joints()
    tool, rotation = tcp_pose(arm, joints[:5])
    point = to_graph(tool + rotation @ grasp_offset(grip_of(float(joints[5]))))
    return float(point[0]), float(point[1]), float(point[2])


def jaws_of(scene: Scene, arm) -> tuple[float, float]:
    x, y, _ = jaws3_of(scene, arm)
    return x, y


def projection_ok(scene: Scene, shown: list[dict], jaws3, size: int = 320,
                  min_prop: float = 30.0, min_arm: float = 25.0) -> bool:
    """No two props hiding each other, and the arm not standing in front of one.

    Every count miss in the scored run was off by one, and the reason is geometric: two
    props on the same camera ray, or a prop behind the gripper, are one object in the
    picture and two in the answer. The check is a projection, which the scene already
    does, so it costs a few array operations per pose.
    """
    if len(shown) < 2:
        return True
    points = []
    for prop in shown:
        body = scene._body(props.name_of(prop["shape"], prop["colour"]))
        points.append(scene.data.mocap_pos[scene.model.body_mocapid[body]].copy())
    points.append(from_graph(*jaws3))
    pixels = scene.project(np.array(points), size=size)
    if np.isnan(pixels).any():
        return False
    last = len(shown)
    for first in range(last):
        if np.linalg.norm(pixels[first] - pixels[last]) < min_arm:
            return False
        for second in range(first + 1, last):
            if np.linalg.norm(pixels[first] - pixels[second]) < min_prop:
                return False
    return True


def truth_row(prop: dict, jaws, box: dict) -> str:
    depth = "close" if describe.from_base(prop) < describe.BASE_CLOSE else (
        "middle" if describe.from_base(prop) < describe.BASE_MIDDLE else "far")
    reach = describe.from_gripper(prop, jaws)
    return (f"<tr><td>{prop['size']} {prop['colour']} {prop['shape']}</td>"
            f"<td>{describe.side_of(prop, jaws)}</td>"
            f"<td>{depth} of base</td><td>{round(100 * reach)}&nbsp;cm</td></tr>")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenes", type=int, default=6)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--objects", type=int, default=4, help="props on the table, at most 4")
    parser.add_argument("--size", type=int, default=640)
    parser.add_argument("--out", default="data/describe")
    args = parser.parse_args()

    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    arm = arm_state()
    body = [PAGE_HEAD, """<header>
<h1>description samples · multi-turn · every reference named</h1>
<p>Depth is always <b>against something</b>: the gripper, or the arm's base. "Near" alone would mean
nothing, so no answer uses it alone.</p>
<p>No numbers anywhere — not metres, not counts. The panel under each picture shows the geometry the
words came from; <b>it is for checking and is never spoken</b>.</p>
<p>The arm is a different tint in every scene, so the picture has to be read rather than recognised.</p>
</header>"""]

    written = []
    for index in range(args.scenes):
        seed = args.seed + index
        rng = np.random.default_rng(seed)
        scene = Scene(seed=seed, varied=True)
        scene.reset(seed)
        scene.jitter_view(rng)
        tint = props.recolour_arm(scene, rng)
        shown, box = place(scene, rng, min(args.objects, 4))
        for _ in range(6):
            joints, grip = sample_pose(arm, rng, avoid=[(p["x"], p["y"]) for p in shown])
            scene.set_joints(joints, grip)
            scene.control(0.5)
            jaws3 = jaws3_of(scene, arm)
            if projection_ok(scene, shown, jaws3, size=args.size):
                break
        jaws = jaws3
        mujoco.mj_forward(scene.model, scene.data)
        scene.control(0.3)

        turns = describe.conversation(shown, box, jaws, rng)

        image = Image.fromarray(scene.render(size=args.size, axes=True))
        buffer = BytesIO()
        image.save(buffer, "JPEG", quality=88)
        encoded = base64.b64encode(buffer.getvalue()).decode()
        image.save(out / f"{seed:04d}.jpg", quality=88)
        (out / f"{seed:04d}.json").write_text(json.dumps(
            {"props": shown, "box": box, "jaws": list(jaws), "turns": turns}, indent=1))

        rows = "".join(truth_row(prop, jaws, box) for prop in shown)
        chat = "".join(
            f"<div class='turn user'><div class='who'>user</div>"
            f"<div class='bubble'>{question}<span class='chip'>picture</span></div></div>"
            f"<div class='turn assistant'><div class='who'>model</div>"
            f"<div class='bubble'>{answer}</div></div>" for question, answer in turns)

        body.append(f"""<section>
  <div class="shot">
    <img src="data:image/jpeg;base64,{encoded}" alt="scene {seed}">
    <div class="geo">
      <table><tr><th>object</th><th>side</th><th>depth</th><th>from gripper</th></tr>{rows}</table>
      <div style="margin-top:6px">box {box['colour']} · arm tint
        rgb({tint[0]:.2f}, {tint[1]:.2f}, {tint[2]:.2f})</div>
    </div>
  </div>
  <div class="chat">{chat}</div>
</section>""")
        written.append(seed)

    page = out / "samples.html"
    page.write_text("\n".join(body))
    print(f"{len(written)} scenes -> {page}")


if __name__ == "__main__":
    main()
