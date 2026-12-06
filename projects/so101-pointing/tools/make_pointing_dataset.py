"""Render a small pointing sample and a browser page to inspect it.

Every row asks for one object and labels its exact screen point from the simulator. The
sample uses the same cube, slab, prism and cylinder pool as the description scenes, with
colours and sizes mixed across scenes.

    ./.venv/bin/python tools/make_pointing_dataset.py --scenes 20
    open data/pointing-sample/sample.html
"""

from __future__ import annotations

import argparse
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
from tools.make_descriptions import jaws3_of, place, projection_ok, sample_pose

SIZE = 640
OUT = Path(__file__).resolve().parents[1] / "data" / "pointing-sample"
POINT_SYSTEM = """You are the pointing module of a 6-DOF SO-101 arm. One fixed camera looks at a
table with small objects. The image is 640 by 640 pixels.

Objects may be a cube, slab, prism or cylinder, in red, green, blue, yellow,
orange or purple, and small, medium or large.

Find the centre of the object named in the task. Answer with exactly one JSON
object on its own line:

{"point": [u, v]}

u and v are integer pixel coordinates:
- u = 0 is the left edge, u = 639 is the right edge.
- v = 0 is the top edge, v = 639 is the bottom edge.
- The answer is the exact integer pixel at the object's centre, not an edge or a corner.
- Use two integers and no decimals.
- Write no other text.

Example of the answer shape:
{"point": [431, 319]}"""


def prompt_for(instruction: str) -> str:
    return POINT_SYSTEM + "\n\n[image 640x640]\nTask: " + instruction


def visible(image: Image.Image, pixel, colour: str) -> bool:
    u, v = int(round(pixel[0])), int(round(pixel[1]))
    if not (8 <= u < SIZE - 8 and 8 <= v < SIZE - 8):
        return False
    actual = np.asarray(image.getpixel((u, v)), dtype=float)
    wanted = np.asarray(props.COLOURS[colour][:3], dtype=float) * 255.0
    return float(np.linalg.norm(actual - wanted)) < 125.0


def instruction(rng, shape: str, colour: str, size: str) -> str:
    forms = (
        f"point to the {size} {colour} {shape}",
        f"where is the {size} {colour} {shape}?",
        f"locate the {colour} {shape}",
        f"put your finger on the {size} {colour} {shape}",
    )
    return forms[int(rng.integers(len(forms)))]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenes", type=int, default=20)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args()
    out = Path(args.out)
    images = out / "images"
    images.mkdir(parents=True, exist_ok=True)
    arm = arm_state()
    rows = []
    for index in range(args.scenes):
        seed = args.start + index
        rng = np.random.default_rng(seed)
        scene = Scene(seed=seed, varied=True)
        scene.reset(seed)
        scene.jitter_view(rng)
        props.recolour_arm(scene, rng)
        shown, _box = place(scene, rng, 4)
        for _ in range(6):
            joints, grip = sample_pose(
                arm, rng, avoid=[(prop["x"], prop["y"]) for prop in shown])
            scene.set_joints(joints, grip)
            scene.control(0.5)
            if projection_ok(scene, shown, jaws3_of(scene, arm), size=SIZE):
                break
        mujoco.mj_forward(scene.model, scene.data)
        image = Image.fromarray(scene.render(size=SIZE, axes=True))
        for prop in shown:
            body = scene._body(props.name_of(prop["shape"], prop["colour"]))
            centre = scene.data.mocap_pos[scene.model.body_mocapid[body]].copy()
            exact = scene.project(np.array([centre]), name="front", size=SIZE)[0]
            if not visible(image, exact, prop["colour"]):
                continue
            point = [int(round(exact[0])), int(round(exact[1]))]
            path = images / f"seed-{seed:04d}-{prop['colour']}-{prop['shape']}.png"
            image.save(path)
            text = instruction(rng, prop["shape"], prop["colour"], prop["size"])
            rows.append({
                "seed": seed,
                "image": str(path.relative_to(out)),
                "instruction": text,
                "prompt": prompt_for(text),
                "shape": prop["shape"],
                "colour": prop["colour"],
                "size": prop["size"],
                "point": point,
                "point_exact": [round(float(exact[0]), 2), round(float(exact[1]), 2)],
                "target": json.dumps({"point": point}, separators=(",", ":")),
            })
        print(f"seed {seed}: {len(rows)} rows", flush=True)

    (out / "rows.jsonl").write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n")
    cards = []
    for row in rows:
        left = 100.0 * row["point"][0] / SIZE
        top = 100.0 * row["point"][1] / SIZE
        cards.append(f"""
<article data-shape="{html.escape(row['shape'])}" data-colour="{html.escape(row['colour'])}">
  <div class="frame">
    <img src="{html.escape(row['image'])}" alt="{html.escape(row['instruction'])}">
    <span class="dot" style="left:{left:.3f}%;top:{top:.3f}%"></span>
  </div>
  <h2>{html.escape(row['instruction'])}</h2>
  <p>{html.escape(row['shape'])} · {html.escape(row['colour'])} · {html.escape(row['size'])}
     <b>pixel [{row['point'][0]}, {row['point'][1]}]</b></p>
  <details open><summary>exact prompt</summary>
    <pre>{html.escape(row['prompt'])}</pre>
  </details>
  <details open><summary>exact answer</summary>
    <pre>{html.escape(row['target'])}</pre>
  </details>
</article>""")
    page = f"""<!doctype html>
<meta charset="utf-8">
<title>pointing sample</title>
<style>
 body {{ margin:0; background:#0d0f14; color:#d8dee9; font:13px/1.5 system-ui,sans-serif; }}
 header {{ padding:22px 26px; border-bottom:1px solid #232838; }}
 h1 {{ margin:0 0 6px; font-size:18px; }}
 p {{ margin:4px 0; color:#9aa3b8; }}
 .filters {{ padding:12px 26px; border-bottom:1px solid #232838; }}
 .filters button {{ margin-right:6px; padding:5px 9px; background:#1b2130; color:#d8dee9;
   border:1px solid #2c3444; border-radius:6px; cursor:pointer; }}
 .filters button.on {{ background:#26402f; border-color:#3d6b4f; }}
 main {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(300px,1fr)); gap:16px;
   padding:20px 26px 40px; }}
 article {{ background:#151a22; border:1px solid #232a35; border-radius:10px; overflow:hidden; }}
 .frame {{ position:relative; background:#000; }}
 img {{ display:block; width:100%; height:auto; }}
 .dot {{ position:absolute; width:14px; height:14px; margin:-7px 0 0 -7px;
   border-radius:50%; border:2px solid #ff2d55; box-shadow:0 0 0 2px #0d0f14; }}
 h2 {{ font-size:13px; margin:10px 12px 4px; }}
 article p {{ font-size:11px; margin:0 12px 6px; }}
 code {{ display:block; margin:0 12px 12px; color:#8fd3a7; font-size:11px; }}
 details {{ margin:0 12px 10px; }}
 summary {{ cursor:pointer; color:#8fa0bb; font-size:11px; }}
 pre {{ margin:6px 0 0; padding:9px; max-height:260px; overflow:auto; white-space:pre-wrap;
   background:#0f131a; border:1px solid #232a35; border-radius:6px; color:#b9c7da;
   font:10.5px/1.45 ui-monospace, monospace; }}
 .hidden {{ display:none; }}
</style>
<header>
 <h1>pointing sample</h1>
 <p>{len(rows)} rows · {args.scenes} scenes · the red dot is the exact simulator point.</p>
 <p>No prediction yet. This is the label and the image the model will train on.</p>
</header>
<div class="filters">
 <button data-filter="all" class="on">all</button>
 <button data-filter="cube">cube</button>
 <button data-filter="slab">slab</button>
 <button data-filter="prism">prism</button>
 <button data-filter="cylinder">cylinder</button>
</div>
<main>{''.join(cards)}</main>
<script>
document.querySelectorAll('[data-filter]').forEach(button => {{
  button.onclick = () => {{
    document.querySelectorAll('[data-filter]').forEach(other =>
      other.classList.toggle('on', other === button));
    const wanted = button.dataset.filter;
    document.querySelectorAll('article').forEach(card =>
      card.classList.toggle('hidden', wanted !== 'all' && card.dataset.shape !== wanted));
  }};
}});
</script>
"""
    (out / "sample.html").write_text(page)
    print(f"wrote {out / 'sample.html'}", flush=True)


if __name__ == "__main__":
    main()
