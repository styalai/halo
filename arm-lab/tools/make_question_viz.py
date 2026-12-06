"""Render one image and a gallery of every pointing question family.

Each card shows the source object, the exact target pixel, the offset arrow and the
answer JSON. The example scene is chosen to contain a cube, slab, prism and cylinder.

    ./.venv/bin/python tools/make_question_viz.py
    open data/question-viz/index.html
"""

from __future__ import annotations

import html
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mujoco
import numpy as np
from PIL import Image

from mj import props
from mj.scene import Scene
from robot.model import arm_state
from tools.build_visual_pointing_v2 import features_for
from tools.make_descriptions import jaws3_of, place, projection_ok, sample_pose

SIZE = 640
OUT = Path(__file__).resolve().parents[1] / "data" / "question-viz"


def build(seed: int):
    rng = np.random.default_rng(seed)
    scene = Scene(seed=seed, varied=True)
    scene.reset(seed)
    scene.jitter_view(rng)
    props.recolour_arm(scene, rng)
    shown, _box = place(scene, rng, 4)
    arm = arm_state()
    for _ in range(6):
        joints, grip = sample_pose(
            arm, rng, avoid=[(prop["x"], prop["y"]) for prop in shown])
        scene.set_joints(joints, grip)
        scene.control(0.5)
        if projection_ok(scene, shown, jaws3_of(scene, arm), size=SIZE):
            break
    mujoco.mj_forward(scene.model, scene.data)
    return scene, rng, shown


def body_centre(scene: Scene, prop: dict) -> np.ndarray:
    body = scene._body(props.name_of(prop["shape"], prop["colour"]))
    return scene.data.mocap_pos[scene.model.body_mocapid[body]].copy()


def body_pixels(scene: Scene, prop: dict) -> np.ndarray:
    pos = body_centre(scene, prop)
    shape, scale = prop["shape"], prop["scale"]
    if shape in ("cube", "slab"):
        hx, hy, hz = props.scaled_extent(shape, scale)
        points = np.array([pos + [sx * hx, sy * hy, sz * hz]
                           for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    elif shape == "prism":
        local = np.array([[0, .017, -.008], [-.014722, -.0085, -.008],
                          [.014722, -.0085, -.008], [0, .017, .008],
                          [-.014722, -.0085, .008], [.014722, -.0085, .008]])
        points = pos + scale * local
    else:
        radius = props.EXTENT["cylinder"][0] * scale
        half = props.EXTENT["cylinder"][2] * scale
        angles = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        points = np.array([pos + [radius * np.cos(a), radius * np.sin(a), z]
                           for a in angles for z in (-half, half)])
    return scene.project(points, name="front", size=SIZE)


def project(scene: Scene, point) -> list[int]:
    pixel = scene.project(np.array([point]), name="front", size=SIZE)[0]
    return [int(round(pixel[0])), int(round(pixel[1]))]


def main() -> None:
    chosen = None
    for seed in range(300):
        scene, rng, shown = build(seed)
        if len({prop["shape"] for prop in shown}) == 4:
            chosen = (seed, scene, rng, shown)
            break
    if chosen is None:
        raise SystemExit("no scene with all four shapes found")
    seed, scene, rng, shown = chosen
    image = Image.fromarray(scene.render(size=SIZE, axes=True))
    OUT.mkdir(parents=True, exist_ok=True)
    image_path = OUT / "example.png"
    image.save(image_path)

    by_shape = {prop["shape"]: prop for prop in shown}
    cube = by_shape["cube"]
    slab = by_shape["slab"]
    prism = by_shape["prism"]
    cylinder = by_shape["cylinder"]
    eye, camera_rotation, _ = scene.camera_frame("front")
    camera_right = camera_rotation[:, 0].copy()
    camera_right[2] = 0.0
    camera_right /= np.linalg.norm(camera_right)
    cube_centre = body_centre(scene, cube)
    slab_centre = body_centre(scene, slab)
    cylinder_centre = body_centre(scene, cylinder)
    cube_features = dict(features_for("cube", cube["scale"], cube_centre, scene))
    slab_features = dict(features_for("slab", slab["scale"], slab_centre, scene))
    prism_features = dict(features_for("prism", prism["scale"],
                                       body_centre(scene, prism), scene))
    cylinder_features = dict(features_for("cylinder", cylinder["scale"],
                                           cylinder_centre, scene))

    def geom_point(name: str) -> np.ndarray:
        index = mujoco.mj_name2id(scene.model, mujoco.mjtObj.mjOBJ_GEOM, name)
        return scene.data.geom_xpos[index].copy()

    fixed_tip = geom_point("fixed_jaw_sph_tip1")
    moving_tip = geom_point("moving_jaw_sph_tip1")
    between_tips = (fixed_tip + moving_tip) / 2.0
    fixed_px = project(scene, fixed_tip)
    moving_px = project(scene, moving_tip)
    between_px = project(scene, between_tips)
    cube_px = project(scene, cube_centre)
    cube_pixels = body_pixels(scene, cube)
    cube_width = float(cube_pixels[:, 0].max() - cube_pixels[:, 0].min())
    cylinder_px = project(scene, cylinder_centre)
    cube_is_left = cube_px[0] < cylinder_px[0]

    def card_points(family: str, instruction: str, source: str, source_px,
                    box, target, rule: str, reference: str = ""):
        target = [int(round(target[0])), int(round(target[1]))]
        return {
            "family": family, "instruction": instruction, "rule": rule,
            "reference": reference, "source": source,
            "target": target, "source_px": source_px,
            "box": [float(value) for value in box],
            "answer": json.dumps({"point": target}, separators=(",", ":")),
        }

    def card(family: str, instruction: str, source: dict, target, rule: str,
             reference: str = ""):
        bounds = body_pixels(scene, source)
        left, top = bounds[:, 0].min(), bounds[:, 1].min()
        width, height = bounds[:, 0].max() - left, bounds[:, 1].max() - top
        source_px = project(scene, body_centre(scene, source))
        return card_points(family, instruction,
                           source["colour"] + " " + source["shape"], source_px,
                           [left, top, width, height], target, rule, reference)

    cards = []
    cards.append(card("centre", f"point to the centre of the {cube['size']} "
                     f"{cube['colour']} cube", cube, cube_px,
                     "The target is the object centre."))
    cards.append(card("feature: top tip", "point to the top tip of the "
                     f"{prism['size']} {prism['colour']} prism", prism,
                     project(scene, prism_features["top tip"]),
                     "The target is the highest apex of the prism."))
    cards.append(card("feature: camera-near corner",
                     "point to the front corner nearest the camera of the "
                     f"{cube['size']} {cube['colour']} cube", cube,
                     project(scene, cube_features["closest corner"]),
                     "Closest corner means closest to the camera eye, not to the arm."))
    cards.append(card("feature: camera-near corner",
                     "point to the front corner nearest the camera of the "
                     f"{slab['size']} {slab['colour']} slab", slab,
                     project(scene, slab_features["closest corner"]),
                     "Closest corner means closest to the camera eye."))
    cards.append(card("feature: top centre",
                     "point to the top centre of the "
                     f"{cube['size']} {cube['colour']} cube", cube,
                     project(scene, cube_features["top centre"]),
                     "The target is the centre of the top square face."))
    cards.append(card("feature: top centre",
                     "point to the top centre of the "
                     f"{cylinder['size']} {cylinder['colour']} cylinder", cylinder,
                     project(scene, cylinder_features["top centre"]),
                     "The target is the centre of the top circular face."))
    cards.append(card("feature: rim", "point to the closest point on the top rim of the "
                     f"{cylinder['size']} {cylinder['colour']} cylinder", cylinder,
                     project(scene, cylinder_features["closest rim point"]),
                     "The target is the top-rim point nearest the camera."))
    jaw_box = [min(fixed_px[0], moving_px[0]) - 12,
               min(fixed_px[1], moving_px[1]) - 12,
               abs(fixed_px[0] - moving_px[0]) + 24,
               abs(fixed_px[1] - moving_px[1]) + 24]
    cards.append(card_points("jaw tip", "point to the tip of the fixed jaw",
                             "fixed jaw", between_px, jaw_box, fixed_px,
                             "The target is the fixed-jaw tip geom in the simulator."))
    cards.append(card_points("jaw tip", "point to the tip of the moving jaw",
                             "moving jaw", between_px, jaw_box, moving_px,
                             "The target is the moving-jaw tip geom in the simulator."))
    cards.append(card_points("jaw tip", "point to the point between the two jaw tips",
                             "between jaw tips", between_px, jaw_box, between_px,
                             "The target is halfway between the two tip geoms."))
    near = fixed_px if np.linalg.norm(fixed_tip - cube_centre) < np.linalg.norm(
        moving_tip - cube_centre) else moving_px
    near_name = "fixed" if near is fixed_px else "moving"
    cards.append(card_points("jaw tip", f"point to the jaw tip nearest the "
                             f"{cube['colour']} cube", f"{near_name} jaw", between_px,
                             jaw_box, near, "The target is the nearer of the two tip geoms."))
    for name, delta in (("right", (40, 0)), ("left", (-40, 0)),
                        ("above", (0, -40)), ("below", (0, 40))):
        where = f"to the {name} of" if name in ("right", "left") else name
        cards.append(card("image offset", f"point 40 px {where} the "
                         f"{cube['size']} {cube['colour']} cube", cube,
                         [cube_px[0] + delta[0], cube_px[1] + delta[1]],
                         "Image offset: pixels from the object centre."))
    cards.append(card("object width", "point one cube-width right of the "
                     f"{cube['size']} {cube['colour']} cube", cube,
                     [cube_px[0] + cube_width + 8, cube_px[1]],
                     "One object width plus a small margin, in image pixels."))
    toward_arm = -cube_centre[:2]
    toward_arm /= np.linalg.norm(toward_arm)
    toward_arm = np.array([toward_arm[0], toward_arm[1], 0.0])
    metric_cases = (
        ("to the right of", camera_right * 0.02),
        ("to the left of", camera_right * -0.02),
        ("closer to the arm than", toward_arm * 0.02),
        ("farther from the arm than", toward_arm * -0.02),
    )
    for phrase, vector in metric_cases:
        cards.append(card("metric offset", f"point 2 cm {phrase} the "
                         f"{cube['size']} {cube['colour']} cube", cube,
                         project(scene, cube_centre + vector),
                         "2 cm is a world-bench offset, then projected into the image."))
    relation = "left of" if cube_is_left else "right of"
    reverse = "right of" if cube_is_left else "left of"
    cards.append(card("relational", f"point to the cube {relation} the "
                     f"{cylinder['size']} {cylinder['colour']} cylinder", cube, cube_px,
                     f"The cube is {relation} the cylinder in the image.",
                     reference=f"{cylinder['colour']} cylinder"))
    cards.append(card("relational", f"point to the cylinder {reverse} the "
                     f"{cube['size']} {cube['colour']} cube", cylinder, cylinder_px,
                     f"The cylinder is {reverse} the cube in the image.",
                     reference=f"{cube['colour']} cube"))

    # one SVG per card, with a line from source centre to target
    rendered = []
    for index, item in enumerate(cards):
        sx, sy = item["source_px"]
        tx, ty = item["target"]
        box = item["box"]
        rendered.append(f"""
<article>
  <div class="frame">
    <img src="example.png" alt="">
    <svg viewBox="0 0 640 640">
      <line x1="{sx}" y1="{sy}" x2="{tx}" y2="{ty}" stroke="#ffd400" stroke-width="2"
            stroke-dasharray="6 4"/>
      <rect x="{box[0]:.1f}" y="{box[1]:.1f}" width="{box[2]:.1f}" height="{box[3]:.1f}"
            fill="none" stroke="#4fd1c5" stroke-width="2"/>
      <circle cx="{tx}" cy="{ty}" r="9" fill="none" stroke="#ff2d55" stroke-width="3"/>
      <circle cx="{sx}" cy="{sy}" r="4" fill="#ffd400"/>
    </svg>
  </div>
  <div class="body">
    <div class="family">{html.escape(item['family'])}</div>
    <h2>{html.escape(item['instruction'])}</h2>
    <p>{html.escape(item['rule'])}</p>
    <p class="meta">source: {html.escape(item['source'])}
       {(' · reference: ' + html.escape(item['reference'])) if item['reference'] else ''}
       · target: {item['target']}</p>
    <code>{html.escape(item['answer'])}</code>
  </div>
</article>""")
    page = f"""<!doctype html>
<meta charset="utf-8">
<title>pointing question types</title>
<style>
 body {{ margin:0; background:#0d0f14; color:#d8dee9; font:13px/1.5 system-ui,sans-serif; }}
 header {{ padding:22px 26px; border-bottom:1px solid #232838; }}
 h1 {{ margin:0 0 6px; font-size:20px; }}
 header p {{ color:#9aa3b8; margin:4px 0; }}
 main {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(340px,1fr)); gap:18px;
   padding:20px 26px 40px; }}
 article {{ background:#151a22; border:1px solid #232a35; border-radius:10px; overflow:hidden; }}
 .frame {{ position:relative; background:#000; aspect-ratio:1; }}
 .frame img {{ display:block; width:100%; height:100%; object-fit:contain; }}
 .frame svg {{ position:absolute; inset:0; width:100%; height:100%; }}
 .body {{ padding:11px 13px 13px; }}
 .family {{ color:#8fd3a7; font:10px/1.4 ui-monospace,monospace; text-transform:uppercase;
   letter-spacing:.06em; }}
 h2 {{ font-size:13px; margin:4px 0 6px; }}
 .body p {{ color:#9aa3b8; margin:4px 0; font-size:11px; }}
 .meta {{ color:#7d869a !important; }}
 code {{ display:block; margin-top:8px; color:#ffd400; font-size:11px; }}
</style>
<header>
 <h1>pointing question types</h1>
 <p>One scene, every family. Teal box: source object. Yellow line: source to target.
    Red circle: exact target pixel.</p>
 <p>“Closest corner” means closest to the camera eye, not closest to the arm.</p>
</header>
<main>{''.join(rendered)}</main>
"""
    (OUT / "index.html").write_text(page)
    (OUT / "cards.json").write_text(json.dumps({"seed": seed, "cards": cards}, indent=1) + "\n")
    print(f"seed {seed}: {len(cards)} cards, {image_path}")
    print(f"open {OUT / 'index.html'}")


if __name__ == "__main__":
    main()
