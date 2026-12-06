"""Can an arm be driven with no calibration, on any mount? Four framings, one answer.

The claim behind the command vocabulary is that a command means something in the picture,
not something in metres. If that holds, an arm can measure its own mount (`robot.discover`)
and then move by pixels — and the same code drives a camera bolted to the side, one on the
axis, one rolled a quarter turn, one pulled back. If it does not hold, this prints where.

Each row measures the mount, then brings a table point to the middle of the frame using
nothing but pixels. The point's projection is the harness's — the moves are the mount's.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mujoco
import numpy as np

from mj.scene import FRAMEBUFFER, Scene, _arm_spec
from robot import pixels
from robot.discover import discover
from robot.kinematics import ready_q, tcp_pose, reach
from robot.model import arm_state

H = np.sqrt(0.5)
FRAMINGS = {
    "side mount (the model's)":  (None, None),
    "axis 5 cm, up away":        ([0.0, 0.0, -0.05], [H, 0.0, 0.0, -H]),
    "axis 5 cm, rolled":         ([0.0, 0.0, -0.05], [1.0, 0.0, 0.0, 0.0]),
    "axis 8 cm, tilted":         ([0.0, 0.0, -0.08], [0.97, 0.0, 0.24, 0.0]),
}
CENTRE = np.array([160.0, 160.0])


def build(pos, quat) -> Scene:
    """A scene, with the wrist camera moved if a framing other than the model's is asked for."""
    scene = Scene(seed=0)
    if pos is None:
        return scene                   # the model's own mount, untouched
    index = mujoco.mj_name2id(scene.model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_cam")
    if index < 0:
        raise SystemExit("the model has no wrist_cam")
    scene.model.cam_pos[index] = list(pos)
    scene.model.cam_quat[index] = list(quat)
    return scene


def probe_threshold() -> float:
    return 3.0


def run(name: str, pos, quat) -> dict:
    arm = arm_state()
    scene = build(pos, quat)
    scene.set_joints(ready_q(arm), 0.0)
    scene.control(0.5)
    mujoco.mj_forward(scene.model, scene.data)

    base_q = np.asarray(scene.joints()[:5]).copy()
    base_pos, base_rot = tcp_pose(arm, base_q)

    def absolute(delta) -> None:
        """Put the tool at base + delta: what a probe needs, so drift cannot accumulate."""
        solution, _ = reach(arm, base_q, base_pos + base_rot @ np.asarray(delta, float))
        scene.set_joints(solution.q, 0.0)
        scene.control(0.2)
        mujoco.mj_forward(scene.model, scene.data)

    def nudge(delta) -> None:
        """Move from where the tool is now: what a servo needs."""
        q = np.asarray(scene.joints()[:5])
        position, rotation = tcp_pose(arm, q)
        solution, _ = reach(arm, q, position + rotation @ np.asarray(delta, float))
        scene.set_joints(solution.q, 0.0)
        scene.control(0.15)
        mujoco.mj_forward(scene.model, scene.data)

    def frame():
        return scene.render(camera="wrist_cam", size=320, axes=False)

    mount = discover(absolute, frame, probe=0.006)
    if mount is None:
        return {"mount": None, "trace": None, "live": 0.0}

    live = live_mask(scene, arm, frame)
    point = pick_point(scene, live)
    if point is None:
        return {"mount": mount, "trace": None, "live": float(live.mean())}

    trace = []
    for _ in range(10):
        now = scene.project(np.array([point]), name="wrist_cam", size=320)[0]
        error = CENTRE - now
        trace.append(float(np.hypot(*error)))
        if trace[-1] < 4.0:
            break
        metres = mount.metres(float(np.hypot(*error)))
        metres = float(np.clip(metres, -0.04, 0.04))
        direction = (mount.right * error[0] + mount.up * -error[1])
        direction /= max(np.linalg.norm(direction), 1e-9)
        before = now
        nudge(direction * metres)
        after = scene.project(np.array([point]), name="wrist_cam", size=320)[0]
        mount.observe(abs(metres), float(np.hypot(*(after - before))))
    return {"mount": mount, "trace": trace, "live": float(live.mean())}


def live_mask(scene: Scene, arm, frame) -> np.ndarray:
    """Which pixels answer a 6 mm nudge — the part of the frame that carries news."""
    base_q = np.asarray(scene.joints()[:5]).copy()
    base_pos, base_rot = tcp_pose(arm, base_q)
    base = frame()
    live = np.zeros(base.shape[:2], dtype=bool)
    for delta in ([0.006, 0, 0], [-0.006, 0, 0], [0, 0.006, 0], [0, 0, 0.006]):
        solution, _ = reach(arm, base_q, base_pos + base_rot @ np.array(delta))
        scene.set_joints(solution.q, 0.0)
        scene.control(0.2)
        mujoco.mj_forward(scene.model, scene.data)
        changed = pixels.stage(base, frame(), threshold=probe_threshold())
        live |= changed
        scene.set_joints(base_q, 0.0)
        scene.control(0.2)
        mujoco.mj_forward(scene.model, scene.data)
    return live


def pick_point(scene: Scene, live: np.ndarray):
    """A table point that projects into the live part of the frame, away from the middle."""
    xs, ys = np.meshgrid(np.linspace(-0.05, 0.32, 19), np.linspace(-0.28, 0.28, 29))
    grid = np.stack([xs.ravel(), ys.ravel(), np.full(xs.size, 0.015)], axis=1)
    seen = scene.project(grid, name="wrist_cam", size=320)
    best, best_distance = None, 0.0
    for point, (px, py) in zip(grid, seen):
        if not np.isfinite(px) or not (5 < px < 315 and 5 < py < 315):
            continue
        if not live[int(py), int(px)]:
            continue
        distance = float(np.hypot(px - CENTRE[0], py - CENTRE[1]))
        if 30.0 < distance < 140.0 and distance > best_distance:
            best, best_distance = point, distance
    return best


def main() -> None:
    print("each row measures its own mount, then brings a table point to the centre\n")
    for name, (pos, quat) in FRAMINGS.items():
        result = run(name, pos, quat)
        if result["mount"] is None:
            print(f"  {name:24} no mount: nothing in the frame answered the nudges")
            continue
        mount, trace = result["mount"], result["trace"]
        tail = "no visible table point" if not trace else \
            f"{trace[0]:5.1f} -> {trace[-1]:5.1f} px in {len(trace) - 1} nudges"
        print(f"  {name:24} gain {mount.px_per_metre * mount.gain:6.0f} px/m  live "
              f"{result['live']:4.0%}  {tail}")
        if mount.note:
            print(f"  {'':24} {mount.note}")


if __name__ == "__main__":
    main()
