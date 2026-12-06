"""What Depth Pro 2 makes of a wrist frame, and how close its metres are.

Renders one frame from the simulator's wrist camera, runs the local Depth Pro 2 (S) on it
with the simulator's own focal length, and compares the depth it reports at the cube with
the depth the simulator knows. The second number is the only one that matters: a depth
model that is sharp but 20% off cannot size a step.

    depthpro2-s/.venv/bin/python tools/depth_probe.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mujoco
import numpy as np

from mj.scene import Scene
from robot.kinematics import ready_q
from robot.model import arm_state

WEIGHTS = ROOT / "depthpro2-s"


def focal_pixels(model, camera: str, height: int) -> float:
    """The simulator's focal length in pixels, for the image height given."""
    index = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera)
    fovy = float(np.radians(model.cam_fovy[index]))
    return (height / 2.0) / np.tan(fovy / 2.0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", default="wrist_cam")
    parser.add_argument("--size", type=int, default=640)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="/tmp/depth_probe.png")
    args = parser.parse_args()

    import torch
    from functools import partial

    from depth_pro_2.model import DepthPro2, to_normalized_tensor

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"loading {WEIGHTS} on {device} ...", flush=True)
    # the weights as downloaded, in this folder: no hub lookup, no preset that would pull
    # the H+ default, and no field-of-view estimator (the simulator's focal length is known)
    model = DepthPro2.from_pretrained(str(WEIGHTS), precision=torch.float32)
    model = model.to(device).eval()
    transform = partial(to_normalized_tensor, device=device)

    scene = Scene(args.seed)
    scene.set_joints(ready_q(arm_state()), 0.0)
    scene.control(0.5)
    mujoco.mj_forward(scene.model, scene.data)
    frame = scene.render(camera=args.camera, size=args.size, axes=False)

    # which body owns each pixel, so a cube is measured where it actually is rather than
    # where its centre projects to (which can be behind the box, or off the edge)
    segmentation = _segmentation(scene, args.camera, args.size)
    f_px = focal_pixels(scene.model, args.camera, args.size)
    print(f"frame {frame.shape}, focal length {f_px:.1f} px")

    started = __import__("time").perf_counter()
    with torch.no_grad():
        depth = model.infer(transform(frame), f_px=f_px)["depth"]
    elapsed = __import__("time").perf_counter() - started
    depth = depth.detach().cpu().numpy()
    print(f"inferred in {elapsed:.2f} s, depth range "
          f"{np.nanmin(depth):.3f} .. {np.nanmax(depth):.3f} m")

    index = mujoco.mj_name2id(scene.model, mujoco.mjtObj.mjOBJ_CAMERA, args.camera)
    eye = scene.data.cam_xpos[index].copy()
    axis = scene.data.cam_xmat[index].reshape(3, 3)[:, 2]
    print(f"  focal check: {_focal_check(scene, args.camera, args.size)}")

    # Each cube: the depth the model reports where the cube's own colour is, against the
    # depth the simulator knows. Reading one pixel at the projected centre picks the
    # background whenever the centre is hidden or at the edge, which is what happened to
    # the first version of this probe.
    cubes = scene.state().cubes
    for name, point in sorted(cubes.items()):
        if not name.endswith("_cube"):
            continue
        truth = float((np.asarray(point) - eye) @ (-axis))
        body = mujoco.mj_name2id(scene.model, mujoco.mjtObj.mjOBJ_BODY, name)
        geoms = [g for g in range(scene.model.ngeom) if scene.model.geom_bodyid[g] == body]
        mask = np.isin(segmentation, geoms) if geoms else np.zeros_like(segmentation, bool)
        if mask.sum() < 30:
            print(f"  {name:12} not visible ({mask.sum()} px)")
            continue
        values = depth[mask]
        print(f"  {name:12} {mask.sum():4d} px: depth says {np.median(values):6.3f} m "
              f"(10–90% {np.percentile(values, 10):.3f}–{np.percentile(values, 90):.3f}), "
              f"simulator {truth:6.3f} m, error {100 * (np.median(values) - truth) / truth:+6.0f}%")

    _save(frame, depth, Path(args.out))


def _segmentation(scene, camera: str, size: int) -> np.ndarray:
    """Geom id per pixel, from MuJoCo's own segmentation render (its first channel)."""
    renderer = mujoco.Renderer(scene.model, height=size, width=size)
    renderer.enable_segmentation_rendering()
    renderer.update_scene(scene.data, camera=camera)
    image = renderer.render()
    renderer.close()
    return np.asarray(image)[..., 0]


def _focal_check(scene, camera: str, size: int) -> str:
    """Two table points 10 cm apart: does the pixel gap match the focal length used?"""
    first = np.array([0.18, -0.05, 0.015])
    second = np.array([0.28, -0.05, 0.015])
    a, b = scene.project(np.array([first, second]), name=camera, size=size)
    index = mujoco.mj_name2id(scene.model, mujoco.mjtObj.mjOBJ_CAMERA, camera)
    eye = scene.data.cam_xpos[index].copy()
    axis = scene.data.cam_xmat[index].reshape(3, 3)[:, 2]
    depth = float((0.5 * (first + second) - eye) @ (-axis))
    f_px = focal_pixels(scene.model, camera, size)
    predicted = f_px * 0.10 / depth
    return f"{np.hypot(*(b - a)):.1f} px measured, {predicted:.1f} px from f={f_px:.1f} at {depth:.3f} m"


def _save(frame: np.ndarray, depth: np.ndarray, path: Path) -> None:
    """Frame beside the coloured depth, near in red and far in blue."""
    from PIL import Image

    near, far = np.nanpercentile(depth, 2), np.nanpercentile(depth, 98)
    span = max(far - near, 1e-6)
    value = np.clip((depth - near) / span, 0.0, 1.0)
    red = np.clip(1.5 - 3.0 * value, 0.0, 1.0)
    blue = np.clip(3.0 * value - 1.5, 0.0, 1.0)
    green = np.clip(1.5 - 3.0 * np.abs(value - 0.5), 0.0, 1.0)
    colour = np.stack([red, green, blue], axis=-1)
    colour = (colour * 255).astype(np.uint8)
    sheet = Image.new("RGB", (frame.shape[1] * 2 + 8, frame.shape[0]), (12, 14, 20))
    sheet.paste(Image.fromarray(frame), (0, 0))
    sheet.paste(Image.fromarray(colour), (frame.shape[1] + 8, 0))
    sheet.save(path)
    print(f"saved {path}  (left: camera, right: depth {near:.2f}–{far:.2f} m)")


if __name__ == "__main__":
    main()
