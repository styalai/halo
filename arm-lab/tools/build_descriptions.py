"""Turn description scenes into the rows Halo trains on. No GPU, no model, no labels.

One scene is one conversation: the picture in every user turn — that is how the action
policy is asked, so stage one is asked the same way — and four to five questions whose
answers are arithmetic on the positions the scene placed.

    ./.venv/bin/python tools/build_descriptions.py --scenes 2000
    ./.venv/bin/python tools/halo_dataset.py --rows data/describe/rows.jsonl \
        --root data/describe --out data/describe/halo

The second command inlines the pictures as data URLs, which is what Halo's VLM path reads.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mj import props
from mj.scene import Scene
from robot.model import arm_state
from tools.make_descriptions import (PAGE_HEAD, jaws3_of, place, projection_ok,
                                     sample_pose, truth_row)
from vla import describe

COUNT = 4          # props per scene: four is what the table and the questions are built for
SOURCE = 640       # render size; the picture stored is this resized to --size


def row_of(seed: int, turns: list[tuple[str, str]], picture: str) -> dict:
    messages = []
    for question, answer in turns:
        messages.append({"role": "user", "content": [
            {"type": "image", "image": picture},
            {"type": "text", "text": question}]})
        messages.append({"role": "assistant", "content": [{"type": "text", "text": answer}]})
    return {"messages": messages, "images": [picture] * len(turns),
            "task": "describe the table", "episode": seed, "turns": len(turns)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenes", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--size", type=int, default=320, help="pixels the stored picture is")
    parser.add_argument("--sample", type=int, default=8, help="scenes shown on the page")
    parser.add_argument("--out", default="data/describe")
    args = parser.parse_args()

    out = ROOT / args.out
    pictures = out / "images"
    pictures.mkdir(parents=True, exist_ok=True)
    arm = arm_state()
    # One compiled scene for every episode: the prop pool is built once and parked, and
    # `reset` re-rolls the box and the pictures. Compiling per scene tripled the run.
    scene = Scene(seed=args.seed, varied=True)
    rows: list[dict] = []
    page = [PAGE_HEAD]
    started = time.time()

    for index in range(args.scenes):
        seed = args.seed + index
        rng = np.random.default_rng(seed)
        scene.reset(seed)
        scene.jitter_view(rng)
        tint = props.recolour_arm(scene, rng)
        shown, box = place(scene, rng, COUNT)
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
        name = f"images/{seed:05d}.jpg"
        image = Image.fromarray(scene.render(size=SOURCE, axes=True)).resize(
            (args.size, args.size), Image.LANCZOS)
        image.save(out / name, quality=88)
        rows.append(row_of(seed, turns, name))

        if index < args.sample:
            import base64
            from io import BytesIO

            buffer = BytesIO()
            image.save(buffer, "JPEG", quality=88)
            encoded = base64.b64encode(buffer.getvalue()).decode()
            chat = "".join(
                f"<div class='turn user'><div class='who'>user</div>"
                f"<div class='bubble'>{question}<span class='chip'>picture</span></div></div>"
                f"<div class='turn assistant'><div class='who'>model</div>"
                f"<div class='bubble'>{answer}</div></div>" for question, answer in turns)
            geometry = "".join(truth_row(prop, jaws, box) for prop in shown)
            page.append(f"""<section>
  <div class="shot"><img src="data:image/jpeg;base64,{encoded}" alt="scene {seed}">
    <div class="geo"><table>
      <tr><th>object</th><th>side</th><th>depth</th><th>from gripper</th></tr>{geometry}</table>
      <div style="margin-top:6px">box {box['colour']} · arm tint
        rgb({tint[0]:.2f}, {tint[1]:.2f}, {tint[2]:.2f})</div></div></div>
  <div class="chat">{chat}</div>
</section>""")

        if (index + 1) % 200 == 0:
            rate = (time.time() - started) / (index + 1)
            print(f"  {index + 1}/{args.scenes} scenes · {rate:.2f} s each · "
                  f"{rate * (args.scenes - index - 1) / 60:.0f} min left", flush=True)

    target = out / "rows.jsonl"
    with target.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    (out / "samples.html").write_text("\n".join(page))

    turns = sum(row["turns"] for row in rows)
    print(f"{len(rows)} conversations, {turns} turns, {len(rows)} pictures -> {target}")
    print(f"  {target.stat().st_size / 1e6:.1f} MB, page: {out / 'samples.html'}")
    print("  next: tools/halo_dataset.py --rows data/describe/rows.jsonl "
          "--root data/describe --out data/describe/halo")


if __name__ == "__main__":
    main()
