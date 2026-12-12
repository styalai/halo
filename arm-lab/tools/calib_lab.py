"""Point at the fingertip, and let the geometry do the rest — with you as the model.

This is the calibration experiment before any training: a person plays the role the VLM
will play, clicking where the fingertip is and where the jaws should go. If the geometry
closes with a human's clicks, it can close with the model's; if it does not, no amount of
fine-tuning will save it.

Two phases:

    calibrate   the arm goes to a spread of 3D poses, jaws shut, and you click the
                fingertip in a 640 px frame. Twelve poses fit a projection matrix and
                four held-out poses check it; the final camera uses every accepted click.
    aim         you click the cube. The matrix turns that pixel into a ray in the arm's
                frame, and the action puts the jaws where the ray meets the bench. A push
                takes the object and a destination, and geometry finds the point behind it.

The page never uses the simulator's camera pose. The truth is drawn only when you press
reveal, and the distance at the end is the harness scoring what the clicks bought.

    ./.venv/bin/python tools/calib_lab.py --port 8092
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from mj.armlock import ArmBusy, claim
from mj.props import park
from mj.scene import GRIPPER_OPEN, GRIPPER_SHUT, Scene
from robot.kinematics import forward, reach, ready_q, solve, tcp_pose
from robot.model import arm_state, fixed_tip_offset, grasp_offset
from tools.answer_formats import format_for, parse, system_prompt
from vla import calib
from vla.primitives import ACTIONS, intent_of, messages, parse_primitive, Primitive

SIZE = 640          # what you click on, and what the model was given in the dataset
Z_FLOOR = 0.006     # the fingertips never go through the bench
TOOL_FLOOR = 0.020  # and neither does the tool the fingers hang from
LINK_FLOOR = 0.040  # nor the wrist and forearm, which fold into the bench near the base
BENCH_Z = 0.015     # where a cube's centre sits: the height a click lands on
HEIGHTS = {"go": 0.075, "touch": 0.015, "pick": 0.015, "place": 0.050}   # action -> where the grasp point goes
PAD_DROP = 0.000        # the table's midpoint is already at the pads' height; lowering
                        # the aim by the pads' 13 mm offset drove the fixed pad into the
                        # bench, which is what "blocking on the table" was
PULL_BACK = True        # retract before a climb when the arm is stretched and cannot lift
PAD_SHIFT = 0.010       # and the table's midpoint sits this much toward the moving side,
                        # so a grab aims this much the other way and the fixed jaw gets
                        # past the cube instead of stopping short of it
MIN_CALIBRATION = 12    # clicks before control: below this the fit has fewer points
                        # than unknowns plus a held-out set, and it lies
SAVED = Path(__file__).resolve().parents[1] / "data" / "camera.json"
TRACE = Path(__file__).resolve().parents[1] / "data" / "lab-trace.jsonl"
CAPTURES = Path(__file__).resolve().parents[1] / "data" / "captures"
TRACE_EVERY = 3         # sample the tip every this many control steps
TRACE_MAX = 400         # and stop after this many samples
JOINT_SPEED = 3.4      # rad/s: the arm glides, it does not jump between poses
APPROACH_SPEED = 1.6   # rad/s near the bench: touch the cube, do not swat it away
CALIB_SPEED = 5.0      # rad/s between calibration poses, so waiting for one is short
GRIP_SPEED = 2.6       # per second, in opening units
CLEARANCE = 0.115      # metres: the height the jaws travel at, above the box and cubes
DIRECT = 0.025         # a move under this, in any axis, needs no lift
PUSH_HEIGHT = 0.020    # the shut fingertip meets a 3 cm cube above its centre
PUSH_BACK = 0.040      # start this far behind the cube, clear of its near face
PUSH_SIDE = 0.070      # go around the cube this far to the side, never over it
PUSH_STAGE_Z = 0.045   # travel around and behind at this height, then descend
PUSH_SPAN = 0.100      # longest push: farther goals are directions, not shoves off the bench
JAW_SAFE_Z = 0.060     # open the jaws only once the fingertip is this far above the bench
HOVER_Z = 0.075        # where a held cube is lifted to: the contract's own "go" height
THINK_TOKENS = 512     # the first decision may reason; later decisions stay short
FAST_TOKENS = 192
HOLD_OUT = 4        # poses never used in the fit
MIN_CLICKS = 10     # the matrix needs more points than unknowns, with room to hold out
MAX_HELD_ERROR = 8.0  # pixels: above this the camera does not predict unseen poses
CONTACT_MM = 28.0     # the competition gate: a touch this close counts
PICK_CONTACT_MM = 20.0  # a 30 mm cube: the tip within 20 mm is on it; empty bench reads 170 mm
HOLD_GRIP = 0.815     # 28 mm gap: a 30 mm cube is pinched 1 mm on each side
HOLD_CLOSURE = 92.0   # a 30 mm cube stops the jaws well before this; above it they shut

# Where the model points for a place, measured on held-out scenes: it aims 8 px above the
# spot on the bench. Fitted on half the validation scenes and scored on the other half, the
# correction moves the place error from 22.5 to 20.4 px (-9.4%); the rest is spread, not
# offset, so this is a calibration and not a fix. It is applied when the action is
# executed, never to the answer the model wrote.
PLACE_PIXEL_OFFSET = (0.0, 8.0)
MAX_TRIES = 6         # a decision, a check, and five corrections
MAX_DECISIONS = 16    # a plan the model cannot finish must not run forever
VARIED_PROPS = 4      # how many drawn props a varied scene puts on the bench


def point_messages(task: str, previous=None) -> list[dict]:
    """The pointing prompt the adapter was trained on: one pixel, no state line.

    `previous` is the answer that failed; the image carries a red cross at that pixel, so
    the note and the mark say the same thing.
    """
    system = system_prompt(format_for(5), 0)
    text = "Task: " + task
    if previous is not None:
        text += (f"\nYour previous answer was [{int(previous[0])}, {int(previous[1])}], "
                 "marked by the red cross, and the jaws closed on nothing there. "
                 "Look again and answer with a pixel on the object.")
    return [
        {"role": "system", "content": [{"type": "text", "text": system}]},
        {"role": "user", "content": [
            {"type": "image"},
            {"type": "text", "text": text},
        ]},
    ]


def draw_model_marker(image: Image.Image, pixel) -> None:
    """A red cross on the image the model receives, at its previous choice."""
    u, v = float(pixel[0]), float(pixel[1])
    draw = ImageDraw.Draw(image)
    draw.ellipse((u - 12, v - 12, u + 12, v + 12), outline=(255, 45, 85), width=3)
    draw.line((u - 9, v, u + 9, v), fill=(255, 45, 85), width=2)
    draw.line((u, v - 9, u, v + 9), fill=(255, 45, 85), width=2)


def spread_poses(arm, count: int = 16, scene=None) -> list[np.ndarray]:
    """Joint poses whose fingertips are spread in 3D *and* across the picture.

    A flat set makes the DLT degenerate, and a set clustered in the middle of the frame
    gives the edges no leverage: the recovered focal length and principal point are then
    guesses. So the candidates walk a wide lattice, and the chosen ones are picked
    greedily by how far their fingertips land from the ones already chosen — in pixels,
    with a 3D spread behind it.
    """
    from robot.model import grasp_offset
    from robot.kinematics import tcp_pose

    home = ready_q(arm)
    candidates: list[tuple[np.ndarray, np.ndarray]] = []
    for x in (0.08, 0.13, 0.18, 0.23, 0.27):
        for y in (-0.17, -0.09, 0.0, 0.09, 0.17):
            for z in (0.015, 0.030, 0.050, 0.070, 0.085):
                point = np.array([x, y, z])
                offset = grasp_offset(1.0)
                # `reach` positions the tool, not the fingertip. Solving for the point
                # directly and adding the offset afterwards put several fingertips 51 mm
                # low: below the bench, where direct joint motion jammed the arm.
                solution, fraction = reach(arm, home, point - offset, roll=0.0)
                if fraction < 0.98:
                    continue
                _, rotation = tcp_pose(arm, np.asarray(solution.q)[:5])
                solution, fraction = reach(arm, solution.q,
                                           point - rotation @ offset, roll=0.0)
                if fraction < 0.98:
                    continue
                tool, rotation = tcp_pose(arm, np.asarray(solution.q)[:5])
                tip = tool + rotation @ offset
                if float(np.linalg.norm(tip - point)) > 0.005:
                    continue
                candidates.append((np.asarray(solution.q, dtype=float), tip))
    if not candidates:
        return []
    if scene is None:
        return [q for q, _ in candidates[:count]]

    seen = np.array([scene.project(np.array([tip]), name="front", size=640)[0]
                     for _, tip in candidates])
    tips = np.array([tip for _, tip in candidates])
    picture = np.linalg.norm(seen[:, None, :] - seen[None, :, :], axis=2)
    space = np.linalg.norm(tips[:, None, :] - tips[None, :, :], axis=2)
    picture /= max(float(picture.max()), 1e-9)
    space /= max(float(space.max()), 1e-9)
    score = picture + space                       # both: a focal length needs both
    chosen: list[int] = [int(np.argmax(seen[:, 1]))]          # start from the topmost
    while len(chosen) < min(count, len(candidates)):
        gaps = np.min(score[:, chosen], axis=1)
        gaps[chosen] = -1.0
        chosen.append(int(np.argmax(gaps)))

    # Spread selects *which* poses condition the camera; it should not dictate long
    # jumps between them. Visit the fitting poses and the held-out poses by nearest
    # neighbour in joint space, keeping the two sets separate so the check stays honest.
    def route(indices: list[int], first: int) -> list[int]:
        remaining = set(indices)
        ordered = [first]
        remaining.remove(first)
        while remaining:
            previous = np.asarray(candidates[ordered[-1]][0])
            following = min(remaining, key=lambda i: float(
                np.abs(np.asarray(candidates[i][0]) - previous).max()))
            ordered.append(following)
            remaining.remove(following)
        return ordered

    cut = max(1, len(chosen) - HOLD_OUT)
    fitting = route(chosen[:cut], chosen[0])
    remaining = chosen[cut:]
    held = (route(remaining, min(remaining, key=lambda i: float(
        np.abs(np.asarray(candidates[i][0]) - np.asarray(candidates[fitting[-1]][0])).max())))
        if remaining else [])
    return [candidates[i][0] for i in fitting + held]


class Lab:
    """One scene, one camera, and the clicks you make on it."""

    def hide_props(self) -> None:
        """Remove the props from the picture *and* from the arm's way.

        Alpha alone left solid, invisible cubes on the bench. The calibration path then
        pushed them around, so the scene the operator calibrated was not the scene they
        were given to control. Park each free body with its collisions off, and restore
        its exact pose and velocity when control starts. Repeating this while already
        bare must not overwrite those saved poses with the parked ones.
        """
        if self.bare:
            return
        self.hidden: list[tuple] = []
        self.hidden_poses: list[tuple] = []
        for name in list(self.scene.cube_bodies) + ["box"]:
            body = self.scene._body(name)
            if body < 0:
                continue
            for geom in range(self.scene.model.ngeom):
                if self.scene.model.geom_bodyid[geom] != body:
                    continue
                self.hidden.append((geom, self.scene.model.geom_rgba[geom].copy(),
                                    int(self.scene.model.geom_contype[geom]),
                                    int(self.scene.model.geom_conaffinity[geom])))
                self.scene.model.geom_rgba[geom][3] = 0.0
                self.scene.model.geom_contype[geom] = 0
                self.scene.model.geom_conaffinity[geom] = 0
            joint = self.scene.model.body_jntadr[body]
            if joint >= 0:
                qadr = self.scene.model.jnt_qposadr[joint]
                dof = self.scene.model.jnt_dofadr[joint]
                self.hidden_poses.append((body, qadr, dof,
                                          self.scene.data.qpos[qadr:qadr + 7].copy(),
                                          self.scene.data.qvel[dof:dof + 6].copy(),
                                          self.scene.data.qfrc_applied[dof:dof + 6].copy()))
                # Parking only changes position and collision masks. Cancel gravity with
                # a generalised force: body_gravcomp has no effect in this MuJoCo build,
                # and a body left falling eventually makes the whole state non-finite.
                self.scene.data.qfrc_applied[dof:dof + 6] = 0.0
                self.scene.data.qfrc_applied[dof + 2] = (
                    float(self.scene.model.body_mass[body])
                    * float(-self.scene.model.opt.gravity[2]))
                park(self.scene, body)
        mujoco.mj_forward(self.scene.model, self.scene.data)
        self.bare = True

    def show_props(self) -> None:
        if not self.bare:
            return
        for body, qadr, dof, qpos, qvel, applied in getattr(self, "hidden_poses", []):
            self.scene.data.qpos[qadr:qadr + 7] = qpos
            self.scene.data.qvel[dof:dof + 6] = qvel
            self.scene.data.qfrc_applied[dof:dof + 6] = applied
        for geom, rgba, contype, conaffinity in getattr(self, "hidden", []):
            self.scene.model.geom_rgba[geom] = rgba
            self.scene.model.geom_contype[geom] = contype
            self.scene.model.geom_conaffinity[geom] = conaffinity
        self.hidden = []
        self.hidden_poses = []
        mujoco.mj_forward(self.scene.model, self.scene.data)
        self.bare = False

    def __init__(self, seed: int = 0, persist: bool = False,
                 varied: bool = False, vivid: bool = False) -> None:
        # `persist` keeps the camera on disk between sessions; tests leave it off so a
        # saved calibration cannot change what a test is measuring. `varied` draws slabs,
        # prisms and cylinders instead of the four cubes, which is what the model trained on.
        self.persist = persist
        self.varied = bool(varied)
        self.arm = arm_state()
        self.scene = Scene(seed, varied=self.varied)
        if vivid:
            # The four cubes carry wood materials, which render dark brown and olive. The
            # training scenes used flat colours, so a demo drawn with the wood look shows
            # a "red" cube that is nearly black. This paints the trained colours instead.
            from mj import props as _props

            model = self.scene.model
            for colour in ("red", "green", "blue", "yellow"):
                body = self.scene._body(f"{colour}_cube")
                if body < 0:
                    continue
                geom = int(model.body_geomadr[body])
                model.geom_matid[geom] = -1
                model.geom_rgba[geom] = _props.COLOURS[colour]
        self.scene.reset(seed)          # place the props before anything is hidden
        self.poses = spread_poses(self.arm, scene=self.scene)
        self.frame = b""
        self.render_event = None      # set by /render once the frame on disk is new
        self.lock = threading.Lock()
        self.pending: list[dict] = []
        self.bare = False
        self.served = (None, None)
        self.q = ready_q(self.arm)
        self.grip = 1.0
        self.target_q = self.q.copy()
        self.target_grip = 1.0
        self.pending_grip: float | None = None     # an opening that waits for height
        self.queue: list[np.ndarray] = []
        self.close_then: list[np.ndarray] = []     # the lift, once the jaws have shut
        self.release = False                        # open the jaws at the place target
        self.pick_pending = False                  # shut when a grab arrives
        self.leg_grips: list[float] = []           # the grip each queued leg travels at
        self.final_joints: np.ndarray | None = None  # where the last command ends up
        self.trace: dict | None = None             # the command being recorded
        self.captured: list = []                    # its frames, for the picture
        self.capture_path = ""
        self.pick_height = 0.0                     # what the pick aimed at, in z
        self.carry: dict | None = None             # the cube under the jaws, to see if it lifts
        # What the model is told after a pick has to look like the frame it was trained
        # on: an arm standing up with the cube in the jaws. `carry` only scores that.
        self.held: dict | None = None              # the cube riding the jaws
        self.place_name: str | None = None         # the cube a place is delivering

        self.close_at: float | None = None         # start shutting when the jaws get this low
        self.carried = False
        self.grasp: str | None = None              # explicit held/empty result for the model
        self.closed_pct: float | None = None       # the measured closure after a pick
        self.clearance = 0.085          # learned once: this arm tops out below the nominal
        self.model_thread: threading.Thread | None = None
        self.model_stop = threading.Event()
        self.model_running = False
        self.model_answer = ""
        self.model_log = ""
        self.model_action: dict | None = None
        self.model_status = "model stopped"
        self.model_task = "grab the red cube"
        self.model_path = "styal/pointing-halo-multiturn-1e-merged"
        self.model_mode = "primitive"  # point: a pixel only; primitive: the full contract
        self.model_intent = "auto"     # auto: the instruction's verb picks the action
        self.reset()

    # --- state ---------------------------------------------------------------------
    def reset(self) -> None:
        self.mode = "calibrate"
        self.index = 0
        self.clicks: list[tuple[int, int]] = []
        self.truth: list[np.ndarray] = []
        self.projection: np.ndarray | None = None
        self.inliers: np.ndarray | None = None
        self.fit_error = 0.0
        self.held_error = 0.0
        self.centre_error = 0.0
        self.revealed = False
        self.lam = 0.0
        self.bracket = (0.15, 1.10)
        self.target: tuple[int, int] | None = None
        self.contact_mm: float | None = None
        self.grip = 1.0            # shut: the two fingertips meet, on the tool axis
        self.roll_target = 0.0     # wrist roll a jaw command set; a pick keeps it
        self.reach_note = ""
        self.aim_mm = 0.0
        self.aim_used = 0.0
        self.pick_height = 0.0
        self.carried = False
        self.grasp = None
        self.closed_pct = None
        self.push_moved = None
        self.push_off = None
        self.push_left = None
        self.queue = []
        self.close_then = []
        self.release = False
        self.close_at = None
        self.pick_pending = False
        self.pending_grip = None
        self.leg_grips = []
        self.final_joints = None
        self.carry = None
        self.held = None
        self.place_name = None
        self.arg: dict | None = None
        self.push_from: tuple[float, float] | None = None
        self.target_world: np.ndarray | None = None
        self.warn = False
        self.message = "calibration: click where the fingertips meet"
        self.hide_props()                   # a bare bench while the camera is measured
        self.place(self.poses[0], 1.0)      # the first frame is the first pose, already still
        self.saved_note = self.describe_saved() if self.persist else ""
        if self.saved_note:
            self.message = "calibration — " + self.saved_note
        else:
            self.message = "calibration: click where the fingertips meet"

    # --- the two modes ---------------------------------------------------------------
    def set_mode(self, mode: str) -> None:
        """Calibrate, or control. Control needs a camera, so it solves one if it can."""
        if mode == "control":
            if self.projection is None:
                if len(self.clicks) < MIN_CALIBRATION:
                    self.warn = True
                    self.message = (f"control needs {MIN_CALIBRATION} clicks, you have "
                                    f"{len(self.clicks)}: click the fingertips first")
                    return
                self.solve()
            if self.held_error > MAX_HELD_ERROR:
                self.warn = True
                self.message = (f"that camera misses unseen poses by {self.held_error:.0f} "
                                f"px, so control is not offered: press start again and "
                                f"click each fingertip after the arm has stopped")
                return
            self.mode = "control"
            self.show_props()
            self.warn = False
            self.message = ("control: pick an action, then click anywhere in the picture")
            return
        self.mode = "calibrate"
        self.hide_props()
        self.warn = False
        self.message = "calibration: click where the fingertips meet (the bench is bare)"

    def save(self) -> None:
        if self.projection is None or not self.persist:
            return
        if self.held_error > MAX_HELD_ERROR:
            # a camera that cannot predict the poses it never saw will aim the arm
            # somewhere else; better to have none and say so than to keep it
            SAVED.unlink(missing_ok=True)
            return
        SAVED.parent.mkdir(parents=True, exist_ok=True)
        SAVED.write_text(json.dumps({
            "projection": np.asarray(self.projection, dtype=float).tolist(),
            "clicks": len(self.clicks),
            "fit_error": round(self.fit_error, 3),
            "held_error": round(self.held_error, 3),
            "centre_error": round(self.centre_error, 2),
            "saved": time.strftime("%Y-%m-%d %H:%M:%S"),
        }, indent=1))

    def describe_saved(self) -> str:
        """A camera from an earlier session is offered, not adopted behind your back."""
        if not self.persist or not SAVED.exists():
            return ""
        try:
            saved = json.loads(SAVED.read_text())
        except (OSError, ValueError):
            return ""
        held = float(saved.get("held_error", 0.0))
        if held > MAX_HELD_ERROR:
            return f"a saved camera exists but misses by {held:.0f} px: ignoring it"
        return (f"saved camera from {saved.get('saved', 'earlier')} "
                f"({held:.1f} px) — press use saved camera, or calibrate again")

    def load(self) -> bool:
        """Start in control mode with the camera the last session measured."""
        if not self.persist:
            return False
        try:
            saved = json.loads(SAVED.read_text())
            self.projection = np.asarray(saved["projection"], dtype=float)
        except (OSError, ValueError, KeyError):
            return False
        held = float(saved.get("held_error", 0.0))
        if held > MAX_HELD_ERROR:
            self.projection = None
            self.warn = True
            self.message = (f"the saved camera misses unseen poses by {held:.0f} px, so it "
                            f"is not used: calibrate again")
            return False
        self.mode = "control"
        self.show_props()
        self.held_error = held
        self.warn = False
        self.message = (f"control: camera from {saved.get('saved', 'an earlier run')}, "
                        f"held-out {held:.1f} px — click anywhere")
        return True

    def go(self, index: int) -> None:
        """Move between the known calibration configurations, with the jaws shut.

        These poses are already joint solutions safely above a bare bench. Re-solving a
        Cartesian path through IK took 25 seconds of planning and swung the joints 2.4
        times as far as the move required. Direct interpolation is shorter and leaves
        the requested configuration intact for the click.
        """
        self.index = int(index) % len(self.poses)
        self.pose_to(np.asarray(self.poses[self.index], dtype=float), 1.0)

    def pose_to(self, joints, grip: float | None = None) -> None:
        """Ask for a pose; `step` walks the joints there at a speed you can watch."""
        self.queue.clear()
        self.leg_grips.clear()
        self.pending_grip = None
        self.target_q = np.asarray(joints, dtype=float).copy()
        if grip is not None:
            self.target_grip = float(grip)

    def solve_tip(self, point: np.ndarray, aim: float = 1.0, seed=None):
        """Joint pose that puts the grasp point on `point`, or None if it cannot.

        The wrist keeps the roll a jaw command set, so asking for an orientation before
        a pick is not undone by the pick's own solve.
        """
        offset = grasp_offset(float(aim))
        seed = self.q[:5] if seed is None else seed
        solution, fraction = reach(self.arm, seed, np.asarray(point, dtype=float) - offset,
                                   roll=self.roll_target)
        # one correction for how the offset rotates with the pose; three was 40 ms of
        # inverse kinematics per point for a millimetre of improvement
        _, rotation = tcp_pose(self.arm, solution.q[:5])
        solution, fraction = reach(self.arm, solution.q,
                                   np.asarray(point, dtype=float) - rotation @ offset,
                                   roll=self.roll_target)
        return solution.q, fraction

    def solve_fixed(self, point: np.ndarray, seed=None):
        """Joint pose that puts the non-moving jaw tip on `point`."""
        offset = fixed_tip_offset()
        seed = self.q[:5] if seed is None else seed
        solution, fraction = reach(self.arm, seed, np.asarray(point, dtype=float) - offset,
                                   roll=0.0)
        _, rotation = tcp_pose(self.arm, solution.q[:5])
        solution, fraction = reach(self.arm, solution.q,
                                   np.asarray(point, dtype=float) - rotation @ offset,
                                   roll=0.0)
        return solution.q, fraction

    def fixed_tip(self, joints=None) -> np.ndarray:
        """World position of the non-moving jaw tip."""
        q = self.q if joints is None else np.asarray(joints, dtype=float)
        tool, rotation = tcp_pose(self.arm, q[:5])
        return tool + rotation @ fixed_tip_offset()

    def box_region(self):
        """(centre, half-size, rim height) of the container on the bench, or None."""
        body = self.scene._body("box")
        if body < 0:
            return None
        floor = [g for g in range(self.scene.model.ngeom)
                 if self.scene.model.geom_bodyid[g] == body
                 and float(self.scene.model.geom_size[g][2]) < 0.005]
        if not floor:
            return None
        size = self.scene.model.geom_size[floor[0]]
        return (np.asarray(self.scene.data.xpos[body][:2], dtype=float),
                np.array([float(size[0]), float(size[1])]), 0.036)

    def in_box(self, point, margin: float = 0.008) -> bool:
        region = self.box_region()
        if region is None:
            return False
        centre, half, _ = region
        offset = np.abs(np.asarray(point, dtype=float)[:2] - centre)
        return bool(offset[0] < half[0] + margin and offset[1] < half[1] + margin)

    def stuck(self) -> bool:
        """The jaws are inside the container's footprint and below its rim."""
        region = self.box_region()
        if region is None:
            return False
        return bool(self.in_box(self.tip(0.0), margin=0.0)
                    and float(self.tip(0.0)[2]) < region[2])

    def retract(self) -> None:
        """Get the jaws out: straight up, and back toward the base if they are boxed in."""
        here = self.tip(0.0)
        x = float(here[0])
        legs = []
        if self.in_box(here, margin=0.0):
            x -= 0.09                      # clear of the wall before climbing
            back, _ = self.solve_tip([x, here[1], max(here[2], 0.055)], aim=0.0)
            legs.append(back)
        up, _ = self.solve_tip([x, here[1], self.clearance], aim=0.0,
                               seed=legs[-1] if legs else self.q[:5])
        legs.append(up)
        self.queue = [np.asarray(leg, dtype=float) for leg in legs[1:]]
        self.target_q = np.asarray(legs[0], dtype=float)
        self.target_grip = 0.0
        self.close_at = None
        self.close_then = []
        self.message = "lifting out"

    def home(self) -> None:
        self.pose_to(ready_q(self.arm), 0.0)
        self.close_at = None
        self.close_then = []
        self.message = "back to the ready pose"

    def set_scene_seed(self, seed: int) -> None:
        """Move the props to a new fixed seed and return the arm to the ready pose."""
        self.scene.reset(int(seed))
        self.reset_scene()
        self.message = f"scene seed {int(seed)}"

    def reset_scene(self) -> None:
        """The fixed-seed scene and the ready pose, so consecutive tasks measure the same bench."""
        self.scene.reset(self.scene.seed)
        if self.varied:
            from tools.make_descriptions import place
            place(self.scene, np.random.default_rng(self.scene.seed), VARIED_PROPS)
        self.queue.clear()
        self.leg_grips.clear()
        self.close_then = []
        self.close_at = None
        self.pick_pending = False
        self.held = None
        self.pick_start = None
        self.jaw_last = None
        self.jaw_still = 0
        self.place_name = None
        self.pending_grip = None
        self.carry = None
        self.carried = False
        self.grasp = None
        self.contact_mm = None
        self.closed_pct = None
        self.push_moved = None
        self.push_off = None
        self.push_left = None
        self.target = None
        self.final_joints = None
        self._stall_actual = None
        self._stall_since = None
        self.place(ready_q(self.arm), 0.0)
        self.message = "scene reset"

    def can_reach(self, point: np.ndarray, aim: float = 1.0) -> bool:
        """Whether the grasp point can actually be put on this point.

        The probe must use the same two-step, offset-rotating solve the motion uses.
        A single low-level solve from the current joints reported the arm's own current
        fingertip as unreachable, which collapsed every climb to the 3 cm floor.
        """
        point = np.asarray(point, dtype=float)
        solution = self.best_tip(point, aim, [self.q[:5], ready_q(self.arm)])
        return float(np.linalg.norm(self.tip(aim, solution) - point)) <= 0.010

    def highest_tip(self, x: float, y: float, aim: float = 0.0,
                    low: float = 0.030, high: float = 0.260) -> float:
        # `low` is a floor: a point already above it must not be called a ceiling of 3 cm
        """The highest the grasp point can be above (x, y): found by bisection, not assumed.

        A fixed clearance is wrong in both directions — too high and the arm refuses the
        lift, too low and the jaws drag across the bench. This asks the arm.
        """
        if not self.can_reach([x, y, low], aim):
            return low
        if self.can_reach([x, y, high], aim):
            return high
        for _ in range(6):
            middle = 0.5 * (low + high)
            if self.can_reach([x, y, middle], aim):
                low = middle
            else:
                high = middle
        return low

    def _line(self, start: np.ndarray, end: np.ndarray, step: float, aim: float,
              seed) -> list[np.ndarray]:
        """Joint poses that walk the tip along a straight line, `step` metres apart.

        One joint target per corner is not a straight line: joints interpolate, so the
        tip bows away from the line and can arrive a centimetre or two off in x and y —
        which is exactly how a touch missed a cube and how a descent started before the
        arm had finished crossing. Small Cartesian steps, each solved with the previous
        pose as the seed, keep the tip on the line.
        """
        span = np.asarray(end, dtype=float) - np.asarray(start, dtype=float)
        # near the bench the joints interpolate along a curve that can dip below both
        # ends: half-centimetre steps there, centimetre steps higher up
        near = min(float(np.asarray(start, dtype=float)[2]), float(np.asarray(end, dtype=float)[2]))
        if near < 0.045:
            step = min(step, 0.005)
        count = max(1, int(np.ceil(float(np.linalg.norm(span)) / step)))
        legs: list[np.ndarray] = []
        q = seed
        for index in range(1, count + 1):
            point = np.asarray(start, dtype=float) + span * (index / count)
            solution, _ = self.solve_tip(point, aim, seed=q)
            q = solution
            legs.append(np.asarray(solution, dtype=float))
        return legs

    def clear_of_bench(self, legs: list[np.ndarray]) -> list[np.ndarray]:
        """Lift any leg whose tool ends up in the table.

        The pinch point sits 5 cm below the tool, and near the bench the solver will
        happily put the tool *through* it to reach a target: that is the arm pressing on
        the table instead of moving.
        """
        out = []
        for leg in legs:
            joints = np.asarray(leg, dtype=float)
            tool, _ = tcp_pose(self.arm, joints[:5])
            tip = self.tip(0.0, joints)
            # the wrist and the forearm are what actually lean on the bench when the arm
            # folds up close to its base; the tool and the fingers can be clear while
            # the link behind them is not
            origins, _ = forward(self.arm, joints[:5])
            lowest_link = float(np.min(origins[-3:, 2])) if len(origins) >= 3 else 1.0
            raise_by = max(TOOL_FLOOR - float(tool[2]), Z_FLOOR - float(tip[2]),
                           LINK_FLOOR - lowest_link, 0.0)
            if raise_by > 0.0:
                # both ends matter: the tool must clear the bench and so must the fingers
                point = tip + np.array([0.0, 0.0, raise_by])
                joints = self.best_tip(point, 0.0, [joints, self.q[:5]])
            out.append(joints)
        return out

    def best_tip(self, point: np.ndarray, aim: float, seeds: list) -> np.ndarray:
        """The pose that puts the grasp point closest to `point`, over a few seeds.

        Near the edge of the workspace the answer depends on where the solve starts: the
        same target can be met from one seed and missed by 34 mm from another, and the
        seed that matters is the pose the arm will actually be in.
        """
        best: tuple[float, np.ndarray] | None = None
        for seed in seeds:
            solution, _ = self.solve_tip(point, aim, seed=seed)
            residual = float(np.linalg.norm(self.tip(aim, solution) - point))
            if best is None or residual < best[0]:
                best = (residual, np.asarray(solution, dtype=float))
        return best[1]

    def ask_grip(self, grip: float) -> None:
        """Open now only if the measured fingertip is high; otherwise remember it.

        The planned leg can be at 6 cm while the arm is still climbing through 2 cm.
        The grip command therefore waits on `tip()`, which follows the commanded joints
        and is never ahead of the motion.
        """
        if grip < self.grip - 1e-6 and float(self.tip()[2]) < JAW_SAFE_Z:
            self.pending_grip = float(grip)
            return
        self.pending_grip = None
        self.target_grip = float(grip)

    def travel_grips(self, legs: list[np.ndarray], travel_grip: float,
                     final_grip: float) -> list[float]:
        """The grip for each leg, delaying any opening until the arm is high.

        Opening at a low pose swings the pads sideways into the bench or a cube. The arm
        therefore keeps its current grip through the climb and opens on the first leg
        that begins above `JAW_SAFE_Z`. Closing is still allowed at the target, where a
        pick needs it.
        """
        safe = float(self.tip(0.0)[2]) >= JAW_SAFE_Z
        out: list[float] = []
        for index, leg in enumerate(legs):
            wanted = float(final_grip if index == len(legs) - 1 else travel_grip)
            opening = wanted < self.grip - 1e-6
            out.append(float(self.grip) if opening and not safe else wanted)
            if float(self.tip(0.0, leg)[2]) >= JAW_SAFE_Z:
                safe = True
        return out

    def travel_to(self, point: np.ndarray, grip: float | None = None,
                  aim: float = 1.0, travel_grip: float = 0.0,
                  direct: bool = False, from_grip: float | None = None) -> bool:
        """Every move is up, across, then down — and the jaws are open on the way.

        Each leg is a straight line in the picture's terms (a Cartesian line for the
        fingertips), not a single joint target: a joint target is a curve, and a curve
        is how a descent starts before the crossing has finished. `from_grip` is the
        opening the current fingertip is at when the jaws do not travel open.
        """
        grip = self.grip if grip is None else grip
        self.pending_grip = None
        point = np.asarray(point, dtype=float).copy()
        point[2] = max(point[2], Z_FLOOR)
        self._trace_plan()
        plan_grip = float(travel_grip if from_grip is None else from_grip)
        here = self.tip(plan_grip)
        self.queue.clear()
        legs: list[np.ndarray] = []
        note = ""
        if not direct and float(np.abs(point - here).max()) > DIRECT:
            # at full stretch the arm cannot lift at all: pull back toward the base
            # first, then climb from a place where a climb is possible
            if (PULL_BACK
                    and self.highest_tip(float(here[0]), float(here[1]), plan_grip)
                    < float(here[2]) + 0.02):
                # retract *and* climb: pulling straight back at 8 mm above the bench
                # drags the jaws across it, and the climb that follows starts a long way
                # from the target
                back = np.array([max(0.06, float(here[0]) - 0.09), float(here[1]),
                                 max(float(here[2]), 0.055)])
                legs += self._line(here, back, 0.015, plan_grip, self.q[:5])
                here = back
            over_here = self.highest_tip(float(here[0]), float(here[1]), plan_grip)
            over_there = self.highest_tip(float(point[0]), float(point[1]), plan_grip)
            # Cross high between the endpoints, but do not require the destination's
            # x/y at that height: a far target is only reachable low, and solving it high
            # returns a low pose that makes the path jump. The final staging point above
            # the destination is the highest height that destination actually reaches.
            cross_at = max(over_here, over_there)
            target_at = over_there
            # never plan a climb to a height the arm is already above
            over_here = max(over_here, float(here[2]))
            up_top = np.array([here[0], here[1], over_here])
            across_top = np.array([point[0], point[1], target_at])
            legs += self._line(here, up_top, 0.015, plan_grip, self.q[:5])
            # cross along the skyline: at each step as high as the arm can hold there,
            # so the drop onto the target is short and vertical instead of a long
            # diagonal from wherever the high point happened to be
            span = across_top[:2] - up_top[:2]
            steps = max(1, int(np.ceil(float(np.linalg.norm(span)) / 0.05)))
            for index in range(1, steps + 1):
                xy = up_top[:2] + span * (index / steps)
                if index == steps:
                    height = target_at
                else:
                    height = max(cross_at, 0.95 * self.highest_tip(float(xy[0]),
                                                                  float(xy[1]), plan_grip))
                along, _ = self.solve_tip([xy[0], xy[1], height], plan_grip,
                                          seed=legs[-1])
                legs.append(np.asarray(along, dtype=float))
            legs += self._line(across_top, point, 0.010, aim, legs[-1])
            if cross_at < CLEARANCE - 1e-6:
                note = f"travelling at {cross_at:.3f} m "
        else:
            legs = self._line(here, point, 0.010, aim, self.q[:5])
        ok = True
        # Do not rewrite this path leg by leg: clear_of_bench lifted individual descent
        # legs back to 0.117 m, so the arm visibly bounced up and down on the way in.
        # travel_to already climbs before crossing; the final descent is meant to reach
        # the bench target.
        self.target_q = np.asarray(legs[0], dtype=float)
        self.final_joints = np.asarray(legs[-1], dtype=float)
        self.queue = [np.asarray(leg, dtype=float) for leg in legs[1:]]
        self.leg_grips = self.travel_grips(legs, float(travel_grip), float(grip))
        self.ask_grip(self.leg_grips.pop(0))
        self.reach_note = note
        self.aim_mm = 1e3 * float(np.linalg.norm(self.tip(aim, legs[-1]) - point))
        self._trace_plan()
        return ok

    def place(self, joints, grip: float, seconds: float = 0.0) -> None:
        """Jump (used by `settle` and the first frame); `pose_to` is the smooth one."""
        self.q = np.asarray(joints, dtype=float).copy()
        self.grip = float(grip)
        self.roll_target = float(self.q[4])   # the reset wrist is the roll a pick keeps
        self.pending_grip = None
        self.target_q = self.q.copy()
        self.target_grip = self.grip
        self.scene.set_joints(self.q, self.grip)
        # This method is the reset/jump path. Writing only actuator controls left the
        # rendered arm at its previous pose while `settled` already reported success.
        self.scene.data.qpos[self.scene.joint_address[:5]] = self.q
        self.scene.data.qpos[self.scene.joint_address[5]] = (
            GRIPPER_OPEN + (GRIPPER_SHUT - GRIPPER_OPEN) * self.grip)
        self.scene.data.qvel[:] = 0.0
        if seconds:
            self.scene.control(seconds)
        mujoco.mj_forward(self.scene.model, self.scene.data)

    def pick_rise_mm(self) -> float | None:
        """How far the last pick's cube has risen since the jaws started closing."""
        if not getattr(self, "pick_start", None):
            return None
        point = self.scene.state().cubes.get(self.pick_start["name"])
        if point is None:
            return None
        return round(1000.0 * (float(point[2]) - self.pick_start["z"]), 1)

    def measured_grip(self) -> float:
        """The jaw opening in the rendered physics, in the same 0..1 units as `grip`."""
        angle = float(self.scene.joints()[5])
        return float(np.clip((angle - GRIPPER_OPEN) / (GRIPPER_SHUT - GRIPPER_OPEN), 0.0, 1.0))

    def settled(self, tolerance: float = 0.004, measured: bool = False) -> bool:
        """Whether the command is done; optionally require the rendered arm to catch up.

        Calibration needs the measured check so a click labels the fingertip in the
        picture. A deliberate touch instead presses against the bench, so its actuator
        target can remain a little ahead of the links after contact has been made.
        """
        touch_pending = (self.carry is not None
                         and self.carry.get("kind") == "touch"
                         and self.carry.get("samples", 0) == 0)
        grasp_done = (self.carry is None or self.carry.get("judged", True))
        # The measured jaw, not just the commanded one: `grip` reaches its target the
        # instant the command is issued, while the physical fingers are still closing.
        # Waiting on the command alone told the model "jaws 0% closed" right after a good
        # grasp, so it concluded its jaws were empty and picked again.
        jaw_closed = (abs(self.grip - self.target_grip) < 0.05
                      and (abs(self.measured_grip() - self.target_grip) < 0.08
                           or getattr(self, "jaw_still", 0) >= 10))
        # A pick is not finished when the arm arrives: it is finished when the jaws have
        # closed and the grasp has been judged. Without this the wait ended first, and the
        # caller read "jaws 0% closed" before the close had even started.
        command_done = (not self.queue and not self.close_then and self.close_at is None
                        and not self.pick_pending
                        and grasp_done
                        and jaw_closed
                        and not touch_pending
                        and (self.target_q is None
                             or float(np.abs(self.target_q - self.q).max()) < tolerance))
        if not command_done:
            return False
        if not measured:
            # Control still has to wait for the arm, not only its target: a low crossing
            # could report done with the measured joints 0.3 rad behind, stopped on the
            # bench. A pressed touch may not close the last few hundredths, so a measured
            # stall also ends the command: score where the arm actually stopped.
            actual = self.scene.joints()
            if (float(np.abs(actual[:5] - self.q).max()) < 0.18
                    and abs(self.measured_grip() - self.grip) < 0.20):
                self._stall_since = None
                return True
            now = time.perf_counter()
            last = getattr(self, "_stall_actual", None)
            if last is None or float(np.abs(actual[:5] - last).max()) > 0.005:
                self._stall_actual = actual[:5].copy()
                self._stall_since = now
                return False
            # A command that just reported settled clears `_stall_since`; the next poll
            # can still land here before the arm has moved, so start the stall clock
            # instead of subtracting from None.
            if self._stall_since is None:
                self._stall_since = now
                return False
            return now - self._stall_since > 3.0
        actual = self.scene.joints()
        return (float(np.abs(actual[:5] - self.q).max()) < 0.025
                and abs(self.measured_grip() - self.grip) < 0.08)

    def settle(self, limit: float = 6.0) -> None:
        """Run the motion to completion, without drawing — what the tests need."""
        started = time.perf_counter()
        while (not self.settled(measured=self.mode == "calibrate")
               and time.perf_counter() - started < limit):
            self.step(0.02)

    def step(self, dt: float) -> None:
        """One control step: move towards the target at the arm's speed, then simulate.

        The pick is a small state machine on top: descend with the jaws open, shut on
        the cube when the arm has arrived, and never depend on a caller's locals, because
        this runs from the render loop.
        """
        speed = CALIB_SPEED if self.mode == "calibrate" else JOINT_SPEED
        if self.mode == "control" and float(self.tip()[2]) < 0.045:
            speed = APPROACH_SPEED
        dt = float(min(max(dt, 0.0), 0.1))
        # The jaw is done when it stops moving, not when it reaches its target: a close
        # that presses on a cube stops short of the target and used to count as "not
        # settled" forever, so the grasp was never judged and the arm never lifted.
        measured_now = self.measured_grip()
        previous = getattr(self, "jaw_last", None)
        if previous is not None and abs(measured_now - previous) < 0.002:
            self.jaw_still = getattr(self, "jaw_still", 0) + 1
        else:
            self.jaw_still = 0
        self.jaw_last = measured_now
        moved = False
        jaws_ready = abs(self.grip - self.target_grip) < 0.05
        # on the last leg the jaws are set to their working opening: let them get there
        # before the approach starts, or the fingers are still travelling when they land
        waiting_for_jaws = not self.queue and not jaws_ready
        if self.target_q is not None and not waiting_for_jaws:
            delta = self.target_q - self.q
            travel = float(np.abs(delta).max())
            budget = speed * dt
            if travel > 1e-9:
                self.q = (self.target_q if travel <= budget
                          else self.q + delta * (budget / travel))
                moved = True
        if (self.pending_grip is not None
                and float(self.tip()[2]) >= JAW_SAFE_Z):
            self.target_grip = self.pending_grip
            self.pending_grip = None
        jaw_delta = self.target_grip - self.grip
        if abs(jaw_delta) > 1e-9:
            budget = GRIP_SPEED * dt
            self.grip = (self.target_grip if abs(jaw_delta) <= budget
                         else self.grip + np.sign(jaw_delta) * budget)
            moved = True
        if moved:
            self.scene.set_joints(self.q, self.grip)

        at_target = (self.target_q is not None
                     and float(np.abs(self.target_q - self.q).max()) < 0.01)
        jaws_done = abs(self.grip - self.target_grip) < 0.05

        # 1. the pick: shut once the arm has arrived, or say how far short it stopped
        # Pressing on a cube means the links never reach the commanded pose, so waiting
        # for "at_target" left the jaws open for the whole command. After a short wait a
        # pick that has stopped moving counts as arrived; the height gate below still
        # decides whether closing would grasp anything.
        if self.pick_pending and not self.queue and not at_target:
            self.pick_wait = getattr(self, "pick_wait", 0) + 1
        else:
            self.pick_wait = 0
        arrived = at_target or getattr(self, "pick_wait", 0) >= 40
        if self.pick_pending and arrived and not self.queue:
            self.pick_pending = False
            self.pick_wait = 0
            low = float(self.tip(HOLD_GRIP)[2])
            short = low - float(self.pick_height)
            if short > 0.015:
                self.close_then = []
                self.carry = None
                self.warn = True
                self.message = (f"pick: the arm stops {1000 * short:.0f} mm above that "
                                f"spot — the jaws would shut in the air")
            else:
                # Driving the jaws fully shut squeezes a 30 mm cube out: measured after
                # the jaw has finished, closure reads 96-100% and the cube is gone. Stop
                # where a cube actually stops the pads, with a millimetre of squeeze.
                self.target_grip = HOLD_GRIP
                self._score_close()

        # 1b. judge the grasp once the measured jaw has stopped: pressing on a cube means
        # the links never reach the target, so "settled" alone would wait forever
        # `is False` and not `not ...`: the provisional carry written by `command` has
        # no judged key at all, and must not be judged before the jaws have closed.
        jaw_settled = (abs(self.measured_grip() - self.target_grip) < 0.06
                       or getattr(self, "jaw_still", 0) >= 10)
        if (self.carry is not None and self.carry.get("kind") == "pick"
                and self.carry.get("judged") is False and jaws_done and jaw_settled
                and not self.queue and self.carry.get("settle_steps", 0) == 0):
            self.carry["judged"] = True
            # Record both numbers here, where the jaw has stopped: a held pick used to
            # report contact=None and closed=None, and a real grasp was scored a failure.
            self.contact_mm = float(self.carry.get("contact_mm") or self.contact_mm or 0.0)
            self.closed_pct = 100.0 * self.measured_grip()
            self._decide_grasp(self.carry["name"], self.carry["point"])
            near = ("" if self.contact_mm is None
                    else f", {self.contact_mm:.0f} mm from the nearest cube")
            if self.held is not None:
                colour = self.held["name"].replace("_cube", "").replace("_", " ")
                self.message = f"holding the {colour} cube above the bench, jaws closed"
            else:
                self.message = f"pick: jaws {self.closed_pct:.0f}% closed{near}"

        # 2. the lift, once the jaws have shut. A close that presses on a cube never
        # reaches its commanded pose, so waiting for `at_target` left the arm down for
        # every pick that touched something: the jaws shut on the cube and never rose.
        if self.close_then and not self.queue:
            self.close_wait = getattr(self, "close_wait", 0) + 1
        else:
            self.close_wait = 0
        if (self.close_then and jaws_done and not self.queue
                and (at_target or self.close_wait >= 40)):
            self.queue = list(self.close_then)
            self.close_then = []
            self.target_q = self.queue.pop(0)
            if self.carry is not None:
                self.carry["ready"] = True

        # 2b. the place has arrived: open the jaws there, low pose or not
        if (self.release and not self.queue and at_target and jaws_done):
            self.target_grip = 0.0
            self.release = False
        if (self.held is not None and self.place_name is not None
                and self.target_grip <= 0.0 and abs(self.grip) < 0.05):
            # Released: say what the training conversations said, not a lab phrase.
            colour = self.held["name"].replace("_cube", "").replace("_", " ")
            self.held = None
            self.place_name = None
            self.message = f"the {colour} cube is on the bench, jaws open"

        # 3. a queued leg is done: take the next, with the opening that leg travels at
        if self.queue and jaws_done and at_target:
            self.target_q = self.queue.pop(0)
            if self.leg_grips:
                self.ask_grip(self.leg_grips.pop(0))
        if (self.pending_grip is not None and not self.queue and at_target
                and float(self.tip()[2]) < JAW_SAFE_Z):
            # The whole command stayed low, so the opening it asked for is dropped
            # rather than firing later over a different command.
            self.pending_grip = None

        # 4. score what the cube did
        # score after the arm has been still for a few steps, not on the first step that
        # happens to look settled: a command that scores early reports the tip from
        # halfway through its own approach
        if (self.carry is not None and self.carry.get("kind") == "pick"
                and self.carry.get("settle_steps", 0) > 0):
            self.carry["settle_steps"] -= 1
        # A pick waits for the rendered arm, not only its target: the cube rises with the
        # physics, and scoring when the command arrives read it still on the bench, so a
        # real hold was never claimed. A touch presses, so it keeps the command check.
        if (self.carry is not None and self.carry.get("ready")
                and self.carry.get("samples", 1) > 0
                and self.carry.get("settle_steps", 0) == 0
                and not self.queue
                and self.settled(0.02,
                                 measured=(self.carry.get("kind") == "pick"))):
            self._score_carry()

        self.scene.control(dt)
        self._follow_held()
        mujoco.mj_forward(self.scene.model, self.scene.data)
        if self.carry is not None and self.carry.get("kind") == "touch":
            # Contact happened if the rendered fingertip reached the cube's original
            # position. Measuring only after the command scores a cube the arm already
            # pushed away, not the touch itself.
            where = self.fixed_tip(joints=self.scene.joints()[:5])
            distance = float(np.linalg.norm(where - self.carry["point"]))
            self.carry["closest"] = min(float(self.carry["closest"]), distance)
            self.carry["samples"] = int(self.carry.get("samples", 0)) + 1

    # --- the trace: what was asked for, what was planned, where the tip went ---------
    def _trace_start(self, action: str, u: float, v: float) -> None:
        self.trace = {
            "action": action,
            "pixel": [int(round(u)), int(round(v))],
            "planned": [],
            "path": [],
            "grips": [],
            "frames": [],
            "ticks": 0,
        }

    def _trace_plan(self) -> None:
        if self.trace is None:
            return
        joints = ([self.target_q] if self.target_q is not None else []) + list(self.queue)
        self.trace["planned"] = [[round(float(x), 4) for x in self.fixed_tip(j)]
                                 for j in joints]

    def _trace_sample(self, frame=None) -> None:
        if self.trace is None:
            return
        self.trace["ticks"] += 1
        if self.trace["ticks"] % TRACE_EVERY:
            return
        if len(self.trace["path"]) >= TRACE_MAX:
            return
        self.trace["path"].append([round(float(x), 4) for x in self.fixed_tip()])
        self.trace["grips"].append(round(float(self.grip), 2))
        if frame is not None and self.trace["ticks"] % 15 == 0:
            if len(self.trace["frames"]) < 40:      # keep a spread across the command
                self.trace["frames"].append(frame.copy())

    def _trace_end(self) -> None:
        if self.trace is None:
            return
        record = {
            "action": self.trace["action"],
            "pixel": self.trace["pixel"],
            "planned": self.trace["planned"],
            "path": self.trace["path"],
            "grips": self.trace["grips"],
            "aim_mm": round(float(self.aim_mm), 2),
            "contact_mm": (None if self.contact_mm is None
                           else round(float(self.contact_mm), 1)),
            "target_world": (None if self.target_world is None
                             else [round(float(x), 4) for x in self.target_world]),
            "message": self.message,
            "at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        self.captured = self.trace["frames"]
        self.trace = None
        if not self.persist:          # tests do not write files
            return
        try:
            TRACE.parent.mkdir(parents=True, exist_ok=True)
            with TRACE.open("a") as handle:
                handle.write(json.dumps(record) + "\n")
        except OSError as problem:
            self.message += f" (trace not saved: {problem})"

    def capture(self) -> str:
        """Write the last command's frames as one picture, and say where it went."""
        from PIL import ImageDraw

        kept = self.captured or []
        if not kept:
            return "nothing to capture yet: run a command first"
        # six frames spread over the whole command, not the first six renders
        count = min(6, len(kept))
        picks = [kept[int(round(i * (len(kept) - 1) / max(1, count - 1)))]
                 for i in range(count)]
        frames = picks
        width = sum(frame.width for frame in frames)
        strip = Image.new("RGB", (width, frames[0].height + 26), (12, 14, 20))
        draw = ImageDraw.Draw(strip)
        left = 0
        for index, frame in enumerate(frames):
            strip.paste(frame, (left, 26))
            draw.text((left + 4, 6), f"{index + 1}", fill=(255, 212, 0))
            left += frame.width
        draw.text((6, 6 + frames[0].height + 5), self.message[:110], fill=(200, 210, 225))
        CAPTURES.mkdir(parents=True, exist_ok=True)
        path = CAPTURES / time.strftime("capture-%Y%m%d-%H%M%S.png")
        strip.save(path)
        self.capture_path = str(path)
        return f"saved {path}"

    def _decide_grasp(self, name: str, cube: np.ndarray) -> None:
        """Close, then always lift: the rise is what tells whether the jaws took it.

        The lift used to be skipped unless the close looked good, which meant a pick that
        touched the cube did nothing visible and a pick that missed did nothing at all.
        The arm now rises every time, and `pick_rise_mm` reports what the cube did.
        """
        self._attach(name, cube)

    def _attach(self, name: str, cube: np.ndarray) -> None:
        """Rise after a close, from where the arm is, and claim nothing physics has not done.

        The lift is a pull back and a climb. Solving the lift straight up from a far
        corner of the bench put the target outside the arm's reach: the solve came back
        52 mm short and the arm stayed on the bench, so a pick near the green cube never
        rose. The distance to pull back is not fixed: the red cube lifts where it stands,
        while the far corner needs 90 mm, so each distance is tried and the first that
        solves both the pull and the climb is used.

        Measured on this model: the pads close 133 mm apart at grip 0 and 4 mm at grip 1,
        so HOLD_GRIP's 0.815 leaves a 28 mm gap and pinches a 30 mm cube one millimetre on
        each side. With the closing midpoint aimed at the cube, the physics lifts it; with
        the old fixed-tip aim the pads shut beside it and the cube only rose 6 mm before
        settling back. The old code pinned the cube to the fingertips either way, which
        made every miss render as a grasp and put a pick that never happened into the bench
        and into the clips. So the arm still lifts, and the hold is not claimed.
        """
        self.held = None
        self.place_name = None
        here = np.asarray(self.fixed_tip(), dtype=float)
        x, y, z = float(here[0]), float(here[1]), float(here[2])
        for pull in (0.0, 0.03, 0.06, 0.09, 0.12):
            back = np.array([max(0.05, x - pull), y, max(z + 0.03, 0.05)])
            q_back, _fraction = self.solve_fixed(back, seed=self.q[:5])
            q_back = np.asarray(q_back, dtype=float)
            error_back = float(np.linalg.norm(self.fixed_tip(joints=q_back) - back))
            lift = np.array([back[0], back[1], HOVER_Z])
            q_lift, _fraction = self.solve_fixed(lift, seed=q_back)
            q_lift = np.asarray(q_lift, dtype=float)
            error_lift = float(np.linalg.norm(self.fixed_tip(joints=q_lift) - lift))
            if error_back <= 0.015 and error_lift <= 0.015:
                self.close_then = [q_back, q_lift]
                return
        # Last resort: climb as far as the arm will go, so a pick always rises. The
        # reported tip says how far it got.
        best = None
        for height in (HOVER_Z, 0.055, 0.045, 0.035):
            target = np.array([x, y, height])
            q, _fraction = self.solve_fixed(target, seed=self.q[:5])
            error = float(np.linalg.norm(self.fixed_tip(joints=q) - target))
            if best is None or error < best[1]:
                best = (np.asarray(q, dtype=float), error)
        if best is not None:
            self.close_then = [best[0]]

    def _follow_held(self) -> None:
        """Carry a cube the jaws are holding — and only one the physics already lifted.

        This used to pin the cube to the jaws as soon as the close looked close, so a
        miss rendered exactly like a grasp: the cube rode the fingertips up while the pads
        had never touched it. Measured on this model, a pick that aims the fixed jaw tip
        instead of the closing midpoint closes beside the cube and the cube stays down. A
        cube that has not risen by itself is still on the bench, and is left there.
        """
        if self.held is None:
            return
        try:
            now = float(np.asarray(self.scene.state().cubes[self.held["name"]], float)[2])
        except (KeyError, ValueError, AttributeError, IndexError):
            self.held = None                       # never keep a phantom grasp
            return
        if not self.held.get("verified"):
            # Ten millimetres, not three: closing the pads on the cube's top edge nudges
            # it up by about two, and a three-millimetre bar let that nudge pass for a
            # lift, after which the pin carried the cube and the miss rendered as a grasp.
            if now < float(self.held.get("z0", now)) + 0.010:
                return                             # still on the bench: nothing to carry
            self.held["verified"] = True
            # the offset is measured where the jaws took it, not where they aimed
            self.held["offset"] = (np.asarray(self.scene.state().cubes[self.held["name"]],
                                              dtype=float) - self.fixed_tip())
        try:
            where = self.fixed_tip() + self.held["offset"]
            self.scene.set_body_position(self.held["name"], where)
        except (KeyError, ValueError, AttributeError, IndexError):
            self.held = None                       # never keep a phantom grasp

    def _score_close(self) -> None:
        cubes = {name: np.asarray(point, dtype=float)
                 for name, point in self.scene.state().cubes.items()
                 if name.endswith("_cube")}
        if not cubes:
            return
        # Measure from the closing midpoint, which is where the pick was aimed. The
        # fixed tip is about 15 mm away, so measuring there scored a centred pick as a
        # 15 mm miss.
        here = self.tip(HOLD_GRIP)
        name = min(cubes, key=lambda key: np.linalg.norm(here - cubes[key]))
        self.contact_mm = 1e3 * float(np.linalg.norm(here - cubes[name]))
        self.pick_start = {"name": name, "z": float(cubes[name][2])}
        self.carry = {"name": name, "z": float(cubes[name][2]), "kind": "pick",
                      "contact_mm": self.contact_mm,
                      "point": np.asarray(cubes[name], dtype=float).copy(),
                      "settle_steps": 8, "ready": True, "judged": False}
        # The jaws have only just been told to shut, and the measured jaw lags the
        # command, so where they stop is known a few steps later.

    def _score_carry(self) -> None:
        now = self.scene.state().cubes.get(self.carry["name"])
        if now is not None and self.carry.get("kind") == "push":
            now = np.asarray(now, dtype=float)
            moved = now[:2] - self.carry["start"][:2]
            along = float(moved @ self.carry["unit"])
            off = float(np.linalg.norm(moved - along * self.carry["unit"]))
            left = float(np.linalg.norm(self.carry["goal"][:2] - now[:2]))
            self.carried = along > 0.010
            self.warn = along < -0.005
            self.push_moved = 1000.0 * along
            self.push_off = 1000.0 * off
            self.push_left = 1000.0 * left
            self.message = (f"push: moved {1000 * along:.0f} mm toward the target, "
                            f"{1000 * off:.0f} mm off line, {1000 * left:.0f} mm left")
            self.carry = None
            self._trace_end()
            return
        if now is not None:
            now = np.asarray(now, dtype=float)
            if self.contact_mm is None:
                self.contact_mm = 1e3 * float(np.linalg.norm(self.fixed_tip() - now))
            # score at the point that was aimed: for a grab that is the opening the pads
            # straddled the cube with, not the shut point, which the gripper's geometry
            # moves two centimetres to the side as the jaws close
            if self.carry.get("kind") == "pick":
                meant = HOLD_GRIP
            else:
                meant = float(self.aim_used)
            # score where the command was aimed, not where the joints happen to be when
            # the score runs: the tip is still converging, and after a pick the final
            # joints are the lift, fifty millimetres above the cube
            where = (np.asarray(self.target_world, dtype=float)
                     if self.target_world is not None
                     else self.fixed_tip(joints=self.final_joints))
            closest = float(self.carry.get("closest", float("inf")))
            if self.carry.get("kind") == "touch" and not np.isfinite(closest):
                closest = float(np.linalg.norm(where - self.carry["point"]))
            if self.carry.get("kind") == "pick" and self.carry.get("contact_mm") is not None:
                # the lift moves the cube and squeezes the jaws; the grasp is judged at
                # the close, not after the carry
                self.contact_mm = float(self.carry["contact_mm"])
                if self.carry.get("closed_pct") is not None:
                    self.closed_pct = float(self.carry["closed_pct"])
            else:
                self.contact_mm = (1e3 * closest
                                   if self.carry.get("kind") == "touch"
                                   else 1e3 * float(np.linalg.norm(where - now)))
            if self.carry.get("kind") == "pick":
                self.carried = False
                # A cube that rose with the arm is held, and the rise is the measurement
                # that says so. Without this nothing ever claims the hold, so `place`
                # refuses after a pick that visibly worked. Forty millimetres, not ten:
                # closing the pads on the cube's edge nudges it about nine.
                rise = self.pick_rise_mm()
                if (self.held is None and rise is not None and rise >= 40.0
                        and self.pick_start is not None):
                    self.held = {"name": self.pick_start["name"],
                                 "z0": float(self.pick_start["z"]),
                                 "verified": True,
                                 "contact_mm": self.contact_mm,
                                 "closed_pct": 100.0 * self.measured_grip()}
                    self.held["offset"] = (np.asarray(now, dtype=float)
                                           - self.fixed_tip())
                # measured now, after the jaw has settled: at command time it still reads
                # open, which made every grasp look like nothing was between the pads
                if self.held is not None and not self.held.get("verified"):
                    # the jaws closed, but the cube never left the bench: say so
                    self.held = None
                if self.held is not None:
                    # A held pick used to reach the client with contact and closure unset,
                    # so a real grasp was scored a failure. The numbers live on the hold.
                    self.contact_mm = float(self.held.get("contact_mm", self.contact_mm or 0.0))
                    self.closed_pct = float(self.held.get("closed_pct", 100.0 * self.measured_grip()))
                    # The wording the training conversations used after a success.
                    colour = self.held["name"].replace("_cube", "").replace("_", " ")
                    self.grasp = "jaws closed on the cube"
                    self.message = (f"holding the {colour} cube above the bench, "
                                    f"jaws closed")
                else:
                    self.closed_pct = 100.0 * self.measured_grip()
                    self.grasp = f"jaws {self.closed_pct:.0f}% closed"
                    near = ("" if self.contact_mm is None
                            else f", {self.contact_mm:.0f} mm from the nearest cube")
                    self.message = f"pick: {self.grasp}{near}"
            else:
                self.message = f"touch: {self.contact_mm:.0f} mm from the centre"
        self.carry = None
        self._trace_end()

    def tip(self, grip: float | None = None, joints=None) -> np.ndarray:
        q = self.q if joints is None else np.asarray(joints, dtype=float)
        tool, rotation = tcp_pose(self.arm, q[:5])
        return tool + rotation @ grasp_offset(float(self.grip if grip is None else grip))

    def move_tip(self, target: np.ndarray, grip: float | None = None,
                 aim: float = 1.0) -> bool:
        """Put the *grasp point* on `target`, then open or shut the jaws there.

        The gripper is asymmetric: the point between the pads moves 5 cm sideways and
        4 cm along the tool as the jaws close. So the point worth aiming is where the
        pads meet when shut (`aim=1.0`), whatever the jaws are doing on the way in —
        aim at the open pinch point and the act of closing carries the fingertips 6 cm
        away from the thing they were meant to hold.
        """
        return self.travel_to(target, grip, aim)

    # --- the two phases --------------------------------------------------------------
    def undo(self) -> None:
        """Repeat the last clicked pose, even if the arm is already leaving it."""
        if not self.clicks:
            self.warn = True
            self.message = "there is no calibration click to undo"
            return
        if self.mode != "calibrate":
            self.set_mode("calibrate")
        self.clicks.pop()
        self.truth.pop()
        self.projection = None
        self.inliers = None
        self.fit_error = self.held_error = self.centre_error = 0.0
        self.warn = False
        self.go(len(self.clicks))
        self.message = (f"click {len(self.clicks) + 1} again: the previous click was removed")

    def click(self, u: float, v: float, action: str = "go") -> None:
        # A click while the arm is travelling is refused, not accepted and not frozen.
        # Accepting it records a fingertip the user never saw; freezing the arm recorded
        # the *previous* pose every time, so a fast clicker produced sixteen points
        # millimetres apart and a camera that predicted nothing. The panel says which.
        if self.mode == "calibrate" and not self.settled(measured=True):
            self.warn = True
            self.message = (f"the arm is moving ({len(self.clicks)}/{len(self.poses)} in) — "
                            f"click when it stops")
            return
        if self.mode == "calibrate":
            self.clicks.append((int(round(u)), int(round(v))))
            # the pose in the picture that was on screen when the click arrived: taking
            # the *current* pose after freezing the arm records a point the user never
            # saw, and 16 of those leave a camera that misses by a hundred pixels
            shown_q, shown_grip = getattr(self, "served", (None, None))
            if shown_q is not None:
                self.truth.append(self.tip(shown_grip, np.asarray(shown_q, dtype=float)))
            else:
                self.truth.append(self.tip().copy())
            if len(self.clicks) >= len(self.poses):
                self.solve()
                self.warn = False
                if self.held_error <= MAX_HELD_ERROR:
                    self.set_mode("control")   # restores the bench and says so
                    self.message = (f"camera solved, held-out {self.held_error:.1f} px — "
                                    f"the bench is back; click anywhere to command")
                else:
                    self.message = (f"camera solved but it misses unseen poses by "
                                    f"{self.held_error:.0f} px: press start again")
            else:
                self.go(self.index + 1)
                self.message = (f"{len(self.clicks)}/{len(self.poses)}: click where the "
                                f"fingertips meet")
            return

        if self.projection is None:
            self.warn = True
            self.message = (f"no camera yet: press control after {MIN_CALIBRATION} "
                            f"clicks")
            return
        if action == "push":
            # A push is the only primitive with two places in it. The first click names
            # the object, the second the destination, and neither click moves the arm.
            if self.push_from is None:
                self.push_from = (float(u), float(v))
                self.warn = False
                self.arg = {"action": "push",
                            "object": [int(round(u)), int(round(v))],
                            "toward": None}
                self.message = "push: now click where it should go"
                return
            origin, self.push_from = self.push_from, None
            self.command("push", *origin, toward=(u, v))
            return
        self.push_from = None
        self.command(action, u, v)

    def bench_point(self, u: float, v: float, z: float | None = None) -> np.ndarray | None:
        """Where a pixel meets a plane at height `z`, the bench by default.

        A pixel on a cube is a ray through the cube; meeting the bench plane puts the
        point a few centimetres behind it, which is most of a cube. A push asks for the
        plane at the object's own height instead.
        """
        height = BENCH_Z if z is None else float(z)
        origin, direction = calib.ray(self.projection, u, v)
        if abs(float(direction[2])) < 1e-6:
            self.warn = True
            self.message = "that pixel looks along the bench, not at it"
            return None
        reach_along = float((height - origin[2]) / direction[2])
        if reach_along <= 0:
            self.warn = True
            self.message = "that pixel is above the horizon: it never meets the bench"
            return None
        return origin + reach_along * direction

    def _line_target(self, point_xy: np.ndarray, unit: np.ndarray, offset: float,
                     z: float, sign: float):
        """A reachable point on the push line, sliding it back before refusing.

        The push direction is the line, not the offset: a point a little nearer the cube
        still pushes the same way, so an unreachable start shortens instead of refusing.
        """
        for shrink in (1.0, 0.8, 0.6, 0.45, 0.3, 0.2):
            xy = np.asarray(point_xy, dtype=float) + sign * unit * offset * shrink
            target = np.array([xy[0], xy[1], z])
            solution, _ = self.solve_tip(target, aim=1.0)
            if solution is None:
                continue
            if float(np.linalg.norm(self.tip(1.0, solution) - target)) <= 0.012:
                return target, solution
        return None, None

    def push(self, point: np.ndarray, goal: np.ndarray, u: float, v: float,
             toward: tuple[float, float], dry_run: bool = False) -> bool:
        """Go behind the object along the object-to-destination line, then shove it.

        The model chooses the object and the destination, not the side to approach. The
        approach point is derived on the bench, so it does not depend on where the camera
        is or on a word like "behind".
        """
        span = np.asarray(goal[:2], dtype=float) - np.asarray(point[:2], dtype=float)
        distance = float(np.linalg.norm(span))
        if distance < 0.030:
            self.warn = True
            self.message = ("push: the destination is less than 3 cm from the object; "
                            "click farther along the direction you want")
            return
        unit = span / distance
        behind, _ = self._line_target(point[:2], unit, PUSH_BACK, PUSH_HEIGHT, -1.0)
        ahead, _ = self._line_target(point[:2], unit, min(distance, PUSH_SPAN),
                                     PUSH_HEIGHT, +1.0)
        if behind is None or ahead is None:
            self.warn = True
            self.message = (f"push: the greatest reach on that line is short of the "
                            f"cube near {np.round(point[:2], 3)}")
            return
        # Going straight to `behind` crosses the cube, and near the far edge the arm can
        # only cross at 3 cm, which is the cube's top. Approach around one side instead.
        perpendicular = np.array([-unit[1], unit[0]])
        current = self.tip(1.0)[:2]
        side = 1.0 if float((current - point[:2]) @ perpendicular) >= 0 else -1.0
        staging = None
        for shrink in (1.0, 0.8, 0.6, 0.45, 0.3):
            xy = np.asarray(point[:2], dtype=float) + perpendicular * side * PUSH_SIDE * shrink
            candidate = np.array([xy[0], xy[1], PUSH_STAGE_Z])
            solution, _ = self.solve_tip(candidate, aim=1.0)
            if solution is not None and float(np.linalg.norm(
                    self.tip(1.0, solution) - candidate)) <= 0.012:
                target = candidate
                break
        else:
            self.warn = True
            self.message = "push: no room beside the object for the jaws"
            return
        staging = target
        behind_high = np.array([behind[0], behind[1], PUSH_STAGE_Z])
        approach = np.array([behind[0], behind[1], PUSH_HEIGHT])
        end = np.array([ahead[0], ahead[1], PUSH_HEIGHT])

        if dry_run:
            self.warn = False
            self.message = "push: reachable"
            return True
        self.warn = False
        self.arg = {"action": "push",
                    "object": [int(round(u)), int(round(v))],
                    "toward": [int(round(toward[0])), int(round(toward[1]))]}
        self.target = (int(round(u)), int(round(v)))
        self.target_world = np.asarray(point, dtype=float).copy()
        self.push_moved = self.push_off = self.push_left = None   # a poll must wait for these
        self._trace_start("push", u, v)
        if not self.travel_to(staging, grip=1.0, aim=1.0, travel_grip=1.0,
                              from_grip=1.0):
            self.warn = True
            self.message = "push: no path beside the object"
            return
        extra: list[np.ndarray] = []
        seed = self.final_joints
        for start, finish, step in ((self.tip(1.0, seed), behind_high, 0.008),
                                    (behind_high, approach, 0.004),
                                    (approach, end, 0.005)):
            extra.extend(self._line(start, finish, step, 1.0, seed))
            seed = extra[-1]
        extra = self.clear_of_bench(extra)
        self.queue.extend(extra)
        self.leg_grips.extend([1.0] * len(extra))
        self.final_joints = np.asarray(extra[-1], dtype=float)
        self.aim_mm = 1e3 * float(np.linalg.norm(
            self.tip(1.0, self.final_joints) - end))
        self._trace_plan()

        cubes = {name: np.asarray(place, dtype=float)
                 for name, place in self.scene.state().cubes.items()
                 if name.endswith("_cube")}
        if cubes:
            name = min(cubes, key=lambda key: np.linalg.norm(point - cubes[key]))
            if float(np.linalg.norm(point - cubes[name])) < 0.040:
                self.carry = {"name": name, "kind": "push", "start": cubes[name].copy(),
                              "unit": unit.copy(), "goal": np.asarray(goal, dtype=float),
                              "ready": True}
        self.message = (f"push: behind the object at {np.round(point[:2], 3)} m, "
                        f"toward {np.round(goal[:2], 3)} m")

    def command_jaw(self, closed: bool, rotation: float) -> bool:
        """Set the jaw opening and absolute wrist roll, without a pixel target."""
        target = self.q[:5].copy()
        target[4] = float(np.deg2rad(rotation))
        self.roll_target = float(np.deg2rad(rotation))   # the pick's solve keeps it
        self.queue.clear()
        self.leg_grips.clear()
        self.target_q = np.asarray(target, dtype=float)
        self.final_joints = self.target_q.copy()
        self.target_grip = 1.0 if closed else 0.0
        self.pending_grip = None
        self.close_at = None
        self.close_then = []
        self.pick_pending = False
        self.warn = False
        self.arg = {"action": "jaw", "closed": bool(closed),
                    "rotation": float(rotation)}
        self.message = (f"jaw: {'closed' if closed else 'open'} at "
                        f"{rotation:+.0f} degrees")
        self._trace_start("jaw", 0, 0)
        self._trace_plan()
        return True

    def command(self, action: str, u: float, v: float,
                toward: tuple[float, float] | None = None,
                dry_run: bool = False) -> bool:
        """One click, one argument, one motion — the shape the model would answer in.

            {"action": "pick",  "object": [u, v]}
            {"action": "push",  "object": [u, v], "toward": [u, v]}

        Pixels become rays through the calibrated camera and meet the bench. The action
        says what to do there. Nothing here reads the simulator's camera or the cube's
        true place: the argument is a pixel and a word, which is what a policy can answer.
        """
        action = action if action in HEIGHTS or action == "push" else "go"
        if action == "place":
            u = float(np.clip(u + PLACE_PIXEL_OFFSET[0], 0, SIZE - 1))
            v = float(np.clip(v + PLACE_PIXEL_OFFSET[1], 0, SIZE - 1))
        self.grasp = None
        # A push aims at the object's own height, not the bench: the ray through a cube
        # meets the table a few centimetres behind it, which is most of a cube.
        point = self.bench_point(u, v, PUSH_HEIGHT if action == "push" else None)
        if point is None:
            return
        if action == "push":
            if toward is None:
                self.warn = True
                self.message = "push: choose the object first, then its destination"
                return
            goal = self.bench_point(*toward, z=PUSH_HEIGHT)
            if goal is None:
                return
            if self.in_box(point) or self.in_box(goal):
                self.warn = True
                self.message = ("push: the object or the destination is inside the box; "
                                "the jaws would jam on its wall")
                return
            return self.push(point, goal, u, v, toward, dry_run=dry_run)
        if action != "place" and self.in_box(point):
            # the container is 3.6 cm of wall, not a surface: descending at bench height
            # drives the jaws into it and they jam
            self.warn = True
            self.message = ("that is the box, not the bench — the jaws would go in and "
                            "jam. Click beside it.")
            return
        target = point.copy()
        target[2] = HEIGHTS[action]
        self.warn = False
        self.arg = {"action": action, "pixel": [int(round(u)), int(round(v))]}
        self.target = (int(round(u)), int(round(v)))
        # a fixed hover is not reachable everywhere: this arm cannot be 7.5 cm above a
        # far corner of the bench, so the height comes down until it can be met, and the
        # panel says what it settled for
        # pick the height by *solving* for it, not by asking a cheaper question that
        # answers about a slightly different pose: can_reach said yes at a height the
        # final solve then missed by 34 mm
        heights = (HEIGHTS[action], 0.055, 0.032, BENCH_Z + 0.004)
        if action in ("touch", "pick", "go"):
            # A pick aims the point between the pads *at the grip where they close*, not
            # the fixed jaw tip. The closing midpoint sits about 15 mm from the fixed tip,
            # so aiming the fixed tip at the cube put the pads beside it: they shut on air
            # (96% closed) and the cube was only nudged. Touch and go keep the fixed tip,
            # which is the point their contact is judged on.
            aim = HOLD_GRIP if action == "pick" else None

            def solve_at(probe: np.ndarray):
                """The pose that meets `probe` and how far short of it the pose lands."""
                if aim is None:
                    solution, _ = self.solve_fixed(probe, seed=self.q[:5])
                    residual = float(np.linalg.norm(self.fixed_tip(solution) - probe))
                else:
                    # Solve from the ready pose, not from wherever the arm happens to be:
                    # two seeds give two IK branches, and the grasp is sensitive to the
                    # branch. The same aim gives the same approach every time.
                    solution = self.best_tip(probe, aim, [ready_q(self.arm)])
                    residual = float(np.linalg.norm(self.tip(aim, solution) - probe))
                return np.asarray(solution, dtype=float), residual

            def solve_column(dx: float, dy: float):
                best = (float("inf"), None, None)
                for height in heights:
                    probe = np.array([target[0] + dx, target[1] + dy, height])
                    solution, residual = solve_at(probe)
                    if residual < best[0]:
                        best = (residual, solution, probe)
                    if residual < 0.005:
                        break
                return best

            # The pixel's own point first. At a cube's exact centre the closing midpoint
            # can come back nine millimetres short, past the gripper's tolerance, while a
            # point one pixel away meets it to three; so a pick searches two millimetres
            # around the point. Only when the aim is short: taking any tiny improvement
            # moved a good aim two millimetres off and lost the grasp.
            best_res, final_q, best_target = solve_column(0.0, 0.0)
            if aim is not None and best_res > 0.008:
                offsets = ((-0.002, 0.0), (0.002, 0.0), (0.0, -0.002), (0.0, 0.002),
                           (-0.002, -0.002), (-0.002, 0.002), (0.002, -0.002),
                           (0.002, 0.002))
                for dx, dy in offsets:
                    residual, solution, probe = solve_column(dx, dy)
                    if residual < best_res:
                        best_res, final_q, best_target = residual, solution, probe
                    if best_res <= 0.008:
                        break
                target = np.asarray(best_target, dtype=float)
            if best_res > 0.015:
                self.warn = True
                self.message = (f"{action}: the grasp point is {1000 * best_res:.0f} mm "
                                f"short of that point — out of reach, not moving")
                return
            # Plan the climb on the midpoint pose the arm can reach, then hand the final
            # pose to the same point. The final pose is exactly the solve above.
            self.move_tip(self.tip(0.0, final_q), grip=0.0, aim=0.0)
            if self.queue:
                self.queue[-1] = final_q
            else:
                # already at the target: there is no last leg to replace, and indexing
                # an empty queue raised "list assignment index out of range" into the
                # message the model then read
                self.target_q = np.asarray(final_q, dtype=float)
            self.final_joints = final_q
            self.aim_mm = 1e3 * best_res
            self.aim_used = 0.0
        else:
            aim_action = 0.0
            self.aim_used = aim_action
            for height in heights:
                target[2] = height
                solution = self.best_tip(target, aim_action, [self.q[:5], ready_q(self.arm)])
                if float(np.linalg.norm(self.tip(aim_action, solution) - target)) < 0.005:
                    break
        self.target_world = target.copy()
        self._trace_start(action, u, v)
        if action == "touch":
            # the competition's judge is contact within 28 mm, and contact is the one
            # thing this gripper does reliably: no closing, no lift
            cubes = {name: np.asarray(point, dtype=float)
                     for name, point in self.scene.state().cubes.items()
                     if name.endswith("_cube")}
            if cubes:
                name = min(cubes, key=lambda key: np.linalg.norm(target - cubes[key]))
                self.carry = {"name": name, "z": float(cubes[name][2]), "kind": "touch",
                              "point": cubes[name].copy(), "closest": float("inf"),
                              "samples": 0, "ready": True}
            self.warn = False
            self.arg = {"action": "touch", "pixel": [int(round(u)), int(round(v))]}
            self.message = "touch: down onto it"
            return
        if action == "pick":
            self.pick_height = float(target[2])
            self.pick_pending = True      # shut when the arm arrives, not before
            self.close_at = None
            self.close_then = []          # it grabs and reports; it does not lift
            cubes = {name: np.asarray(point, dtype=float)
                     for name, point in self.scene.state().cubes.items()
                     if name.endswith("_cube")}
            if cubes:
                here = self.tip(HOLD_GRIP, self.target_q)
                name = min(cubes, key=lambda key: np.linalg.norm(here - cubes[key]))
                self.carry = {"name": name, "z": float(cubes[name][2]), "kind": "pick",
                              "ready": True}
            self.warn = False
            self.arg = {"action": "pick", "pixel": [int(round(u)), int(round(v))]}
            self.message = "pick: down on it, shut"
            return
        if action == "place":
            # A place with nothing in the jaws is not an action, it is a mistake. Running
            # it anyway taught the model nothing: after a missed pick it answered `place`
            # sixteen times and the arm dutifully toured the bench.
            if self.held is None:
                self.warn = True
                self.message = ("place: nothing is held — the jaws are empty, pick an "
                                "object first")
                return
            self.place_name = self.held["name"]
            region = self.box_region()
            if region is not None and self.in_box(target):
                target[2] = max(target[2], float(region[2]) + 0.015)   # above the rim
            else:
                target[2] = BENCH_Z + 0.004          # the cube's own height, free placement
            self.target_world = target.copy()
            # Travel with the jaws shut and open at the target: opening on the way drops
            # the cube at the pick point, not where it was asked to go. Aim the shut
            # pinch point, because that is where the cube actually is: the open pinch
            # point sits about 52 mm away and put the release below the bench.
            self.travel_to(target, grip=1.0, aim=1.0, travel_grip=1.0, from_grip=1.0)
            self.release = True
            self.message = (f"place at {np.round(target, 3)} m, jaws opening")
            return
        if self.aim_mm > 15.0:
            self.warn = True
        self.message = (f"{action} over {np.round(point, 3)} m at z {target[2]:.3f}, "
                        f"fixed jaw {self.aim_mm:.0f} mm off {self.reach_note}"
                        + (" — at the edge of the arm's reach" if self.aim_mm > 15.0 else ""))

    def solve(self) -> None:
        points = np.asarray(self.truth, dtype=float)
        seen = np.asarray(self.clicks, dtype=float)
        cut = max(6, len(points) - HOLD_OUT)
        validation, fitting_inliers = calib.solve(points[:cut], seen[:cut])
        kept = points[:cut][fitting_inliers]
        self.fit_error = float(np.median(
            calib.errors(validation, kept, seen[:cut][fitting_inliers])))
        held = points[cut:]
        if len(held):
            self.held_error = float(np.median(
                calib.errors(validation, held, seen[cut:])))
        # Validate on poses the fit never saw, then use every click for the camera that
        # control actually runs. Keeping only the 12 fitting clicks threw away four good
        # observations and made the camera centre needlessly sensitive to pixel noise.
        self.projection, self.inliers = calib.solve(points, seen)
        self.fit_error = float(np.median(
            calib.errors(self.projection, points[self.inliers], seen[self.inliers])))
        self.centre_error = 1e3 * float(np.linalg.norm(
            calib.centre(self.projection) - self.scene.camera_frame("front")[0]))
        self.save()

    # --- what the page draws ---------------------------------------------------------
    def overlay(self) -> dict:
        points = []
        if self.projection is not None and self.revealed:
            seen = calib.project(self.projection, np.asarray(self.truth))
            points = [[float(u), float(v)] for u, v in seen]
        return {
            "mode": self.mode,
            "model_running": self.model_running,
            "model_status": self.model_status,
            "model_answer": self.model_answer,
            "model_log": self.model_log,
            "model_action": self.model_action,
            "model_pixel": (None if not self.model_action
                            else self.model_action.get("object")),
            "model_toward": (None if not self.model_action
                             else self.model_action.get("toward")),
            "model_task": self.model_task,
            "model_path": self.model_path,
            "model_mode": self.model_mode,
            "model_intent": self.model_intent,
            "closed_pct": self.closed_pct,
            # A pick is judged by whether the jaws took the cube, not by two numbers a
            # caller has to reinterpret. The client reads this flag directly.
            "held": self.held is not None,
            "held_name": None if self.held is None else self.held["name"],
            "push_moved_mm": self.push_moved,
            "push_off_mm": self.push_off,
            "push_left_mm": self.push_left,
            "scene_seed": int(self.scene.seed),
            "cubes": self.cube_pixels(),
            # The cube's own height, and how far it has risen since the last close. Only
            # the physics can raise it: nothing is pinned to the jaws any more.
            "cubes_world": {name: [round(float(x), 4) for x in point]
                            for name, point in self.scene.state().cubes.items()},
            "pick_rise_mm": self.pick_rise_mm(),
            "joints": [round(float(x), 4) for x in self.scene.joints()[:5]],
            "grip": round(self.measured_grip(), 3),
            "roll": round(float(self.scene.joints()[4]), 4),
            "pose": self.index + 1,
            "poses": len(self.poses),
            "clicks": [list(c) for c in self.clicks],
            "reprojected": points,
            "revealed": self.revealed,
            "fit_error": round(self.fit_error, 2),
            "held_error": round(self.held_error, 2),
            "bad_calibration": self.held_error > MAX_HELD_ERROR,
            "rejected": (0 if self.inliers is None else
                         int(len(self.inliers) - int(self.inliers.sum()))),
            "centre_error": round(self.centre_error, 1),
            "lambda": round(self.lam, 3),
            "target": list(self.target) if self.target else None,
            "push_from": (None if self.push_from is None
                          else [round(float(x), 1) for x in self.push_from]),
            "contact_mm": None if self.contact_mm is None else round(self.contact_mm),
            "grasp": self.grasp,
            "aim_mm": round(self.aim_mm, 1),
            "arg": self.arg,
            "target_world": (None if self.target_world is None
                             else [round(float(x), 3) for x in self.target_world]),
            "message": self.message,
            "warn": self.warn,
            "stuck": self.stuck(),
            "moving": not self.settled(0.02, measured=self.mode == "calibrate"),
            "min_clicks": MIN_CALIBRATION,
            "clicks_needed": len(self.poses),
            "solved": self.projection is not None,
            "capture": self.capture_path,
            "trace": str(TRACE),
        }

    # --- actions arrive from HTTP threads, run on the one that owns MuJoCo -----------
    def request(self, action: dict) -> None:
        with self.lock:
            self.pending.append(action)

    def wait(self, timeout: float = 0.6) -> None:
        """Let the page's reply wait for the action to be applied, not the one before it."""
        deadline = time.perf_counter() + timeout
        while time.perf_counter() < deadline:
            with self.lock:
                if not self.pending:
                    return
            time.sleep(0.004)

    def drain(self) -> None:
        with self.lock:
            actions, self.pending = self.pending, []
        for action in actions:
            try:
                if action.get("render"):
                    # On the thread that owns the renderer, and only after the scene
                    # change that was queued before it, so the frame returned is the
                    # reset scene and not a late picture of the previous one.
                    self.render()
                    if self.render_event is not None:
                        self.render_event.set()
                elif "model_start" in action:
                    body = action["model_start"]
                    self.start_model(body.get("task", self.model_task),
                                     body.get("model", self.model_path),
                                     body.get("mode", self.model_mode),
                                     body.get("intent", self.model_intent))
                elif action.get("model_stop"):
                    self.stop_model()
                elif "scene_seed" in action:
                    self.set_scene_seed(int(action["scene_seed"]))
                elif action.get("reset_scene"):
                    self.reset_scene()
                elif "primitive" in action:
                    primitive = Primitive.from_object(action["primitive"])
                    self.push_from = None
                    if primitive.action == "done":
                        self.message = "plan complete"
                    elif primitive.action == "jaw":
                        self.command_jaw(primitive.closed, primitive.rotation)
                    else:
                        self.command(primitive.action, *primitive.object,
                                     toward=primitive.toward)
                elif "click" in action:
                    self.click(*action["click"], action.get("action", "go"))
                elif action.get("load_camera"):
                    if not self.load():
                        self.warn = True
                        self.message = ("no saved camera to use: calibrate first, or the "
                                        "one on disk was rejected")
                elif action.get("undo"):
                    self.undo()
                elif action.get("capture"):
                    self.message = self.capture()
                elif action.get("retract"):
                    self.retract()
                elif action.get("home"):
                    self.home()
                elif "mode" in action:
                    self.set_mode(str(action["mode"]))
                elif action.get("reveal"):
                    self.revealed = True
                elif action.get("reset"):
                    self.stop_model()
                    self.reset()
            except Exception as problem:          # a bad click must not kill the lab
                self.message = f"error: {problem}"

    def render(self) -> None:
        image = self.scene.render(camera="front", size=SIZE, axes=True)
        buffer = BytesIO()
        Image.fromarray(image).save(buffer, format="JPEG", quality=90)
        self.frame = buffer.getvalue()
        # Bind the click's 3D truth to this rendered frame, on the MuJoCo thread. The
        # HTTP handler used to pair the previous JPEG with the latest commanded pose.
        self.served = (self.scene.joints()[:5].copy(), self.measured_grip())
        if self.trace is not None:
            self._trace_sample(frame=Image.fromarray(image).resize((320, 320)))


    # --- the model, in a worker thread -----------------------------------------------
    def start_model(self, task: str, path: str, mode: str = "point",
                    intent: str = "touch") -> None:
        """Load the VLM once and let it drive until Stop is pressed."""
        if self.model_thread is not None and self.model_thread.is_alive():
            self.model_status = "model already running"
            return
        if self.mode != "control" and self.projection is None and self.persist:
            self.load()                      # the saved camera is the intended default
        self.model_task = str(task).strip() or "grab the red cube"
        self.model_path = str(path).strip() or "styal/pointing-halo-multiturn-1e-merged"
        self.model_mode = "primitive" if str(mode) == "primitive" else "point"
        wanted = str(intent)
        self.model_intent = wanted if wanted in ACTIONS or wanted == "auto" else "auto"
        self.model_answer = ""
        self.model_log = ""
        self.model_history: list[dict] = []
        self.model_action = None
        self.model_status = "loading model ..."
        self.model_stop = threading.Event()
        self.model_running = True
        self.model_thread = threading.Thread(
            target=self._model_loop,
            args=(self.model_stop, self.model_task, self.model_path, self.model_mode),
            daemon=True, name="lab-model")
        self.model_thread.start()

    def stop_model(self) -> None:
        self.model_stop.set()
        if self.model_running:
            self.model_status = "stopping after this decision ..."

    def _model_token(self, piece: str) -> None:
        if not piece:
            return
        if not self.model_answer:
            label = self.model_status or "generation"
            self.model_log = (self.model_log + f"\n\n--- {label} ---\n")[-200000:]
        self.model_answer = (self.model_answer + piece)[-20000:]
        self.model_log = (self.model_log + piece)[-200000:]

    def cube_pixels(self) -> dict:
        """Where each cube sits in the picture right now, for scoring a pointer offline."""
        out = {}
        for name, point in self.scene.state().cubes.items():
            if not name.endswith("_cube"):
                continue
            pixel = self.scene.project(np.array([np.asarray(point, dtype=float)]),
                                       name="front", size=SIZE)[0]
            if np.isfinite(pixel).all() and 0 <= pixel[0] < SIZE and 0 <= pixel[1] < SIZE:
                out[name.replace("_cube", "")] = [int(round(pixel[0])),
                                                  int(round(pixel[1]))]
        return out

    def toward_pixel(self, u: float, v: float, direction: str) -> list[int] | None:
        """Six centimetres from a pixel's bench point, along a camera direction."""
        point = self.bench_point(u, v, PUSH_HEIGHT)
        if point is None:
            return None
        eye, rotation, _ = self.scene.camera_frame("front")
        right = rotation[:, 0].copy()
        right[2] = 0.0
        right /= np.linalg.norm(right)
        to_eye = eye - np.asarray(point, dtype=float)
        to_eye[2] = 0.0
        to_eye /= np.linalg.norm(to_eye)
        vector = {"right": right, "left": -right, "near": to_eye, "far": -to_eye}.get(
            direction)
        if vector is None:
            return None
        target = np.asarray(point, dtype=float) + vector * 0.06
        pixel = self.scene.project(np.array([target]), name="front", size=SIZE)[0]
        if not np.isfinite(pixel).all():
            return None
        if not (0 <= pixel[0] < SIZE and 0 <= pixel[1] < SIZE):
            return None
        return [int(round(pixel[0])), int(round(pixel[1]))]

    def verified(self, action: str) -> tuple[bool, str]:
        """Whether the last command did what the instruction asked, from measured state only.

        A pick is judged by how far the jaws actually closed: a 30 mm cube stops them well
        short of shut, and jaws that shut had nothing between them. A touch is judged by
        the distance the fingertip stopped from the target, against the competition gate.
        """
        if action == "pick":
            # Judged by the hold, not by the numbers: at HOLD_GRIP the jaws stop at the
            # same 73% around a 30 mm cube as in empty air, so closure cannot tell them
            # apart, and contact alone passed a close whose lift never solved.
            if self.held is not None:
                colour = self.held["name"].replace("_cube", "").replace("_", " ")
                return True, f"holding the {colour} cube, jaws {self.closed_pct:.0f}% closed"
            if self.contact_mm is None or self.closed_pct is None:
                return False, "no pick result"
            return False, (f"jaws {self.closed_pct:.0f}% closed, "
                           f"{self.contact_mm:.0f} mm from the nearest cube")
        if action == "touch":
            if self.contact_mm is None:
                return False, "no touch result"
            return self.contact_mm <= CONTACT_MM, f"{self.contact_mm:.0f} mm from the centre"
        if action == "jaw":
            requested = self.arg or {}
            want_closed = bool(requested.get("closed"))
            want_roll = float(requested.get("rotation", 0.0))
            measured = self.measured_grip()
            actual_roll = float(np.rad2deg(self.scene.joints()[4]))
            ok = (abs(measured - (1.0 if want_closed else 0.0)) < 0.08
                  and abs(actual_roll - want_roll) < 3.0)
            return ok, (f"jaw {'closed' if measured > 0.5 else 'open'} at "
                        f"{actual_roll:+.0f} degrees")
        if action == "done":
            return True, "plan complete"
        return True, self.message

    def _model_loop(self, stop: threading.Event, task: str, path: str,
                    mode: str = "point") -> None:
        try:
            from vla.policy import VlmPolicy

            policy = VlmPolicy(path, max_new_tokens=FAST_TOKENS, dtype="bfloat16")
            processor = getattr(policy.processor, "image_processor", None)
            if processor is not None and hasattr(processor, "size"):
                processor.size = {"longest_edge": SIZE}
            self.model_status = "model ready — waiting for control"
            first = True
            turns = 0
            self.last_primitives: list[str] = []
            while not stop.is_set():
                if self.mode != "control" or self.projection is None:
                    self.model_status = "waiting for control and a solved camera"
                    stop.wait(0.3)
                    continue
                if not self.settled(0.02):
                    self.model_status = "waiting for the arm to stop"
                    stop.wait(0.2)
                    continue
                frame = self.frame
                if not frame:
                    stop.wait(0.2)
                    continue
                image = Image.open(BytesIO(frame)).convert("RGB")
                marked = bool(self.model_action and self.model_action.get("object"))
                if marked:
                    draw_model_marker(image, self.model_action["object"])

                if mode == "point":
                    action = (intent_of(task) if self.model_intent == "auto"
                              else self.model_intent)
                    if action == "push":
                        self.model_status = "push needs a destination pixel; not wired yet"
                        stop.wait(0.5)
                        break
                    last: np.ndarray | None = None
                    for attempt in range(MAX_TRIES):
                        self.model_answer = ""
                        self.model_status = ("pointing ..." if attempt == 0
                                             else f"pointing again ({attempt + 1}/{MAX_TRIES})")
                        point = None
                        for _ask in range(2):
                            answer = policy([image], point_messages(task, last),
                                            on_token=self._model_token,
                                            max_new_tokens=FAST_TOKENS)
                            point = parse(answer, "col")
                            if point is not None:
                                break
                            self.model_answer += "\n\n[no pixel yet; asking again]\n"
                        if point is None:
                            self.model_status = "answer had no pixel"
                            break
                        current = np.asarray(point, dtype=float)
                        last = current
                        primitive = {"action": action,
                                     "object": [int(round(current[0])),
                                                int(round(current[1]))]}
                        self.model_action = primitive
                        self.model_status = f"execute {action}"
                        before = self.message
                        self.request({"primitive": primitive})
                        stop.wait(0.3)       # let the main loop apply the request
                        while (not stop.is_set()
                               and (not self.settled(0.02) or self.message == before)):
                            stop.wait(0.1)
                        ok, note = self.verified(action)
                        if ok:
                            self.model_status = f"done: {note}"
                            break
                        if attempt + 1 >= MAX_TRIES:
                            self.model_status = f"gave up after {MAX_TRIES}: {note}"
                            break
                        self.model_status = f"miss: {note} — lifting out and trying again"
                        self.request({"retract": True})
                        stop.wait(0.3)
                        while not stop.is_set() and not self.settled(0.02):
                            stop.wait(0.1)
                        stop.wait(0.3)
                        frame = self.frame
                        if not frame:
                            break
                        image = Image.open(BytesIO(frame)).convert("RGB")
                    break
                joints = np.asarray(self.q[:5], dtype=np.float64).copy()
                grip = self.measured_grip()
                roll = float(self.q[4])
                last = self.message
                if self.grasp and self.grasp not in last:
                    last += f" | {self.grasp}"
                previous = ""
                if marked:
                    previous = (f"Previous answer: {self.model_action.get('action')} "
                                f"at [{self.model_action['object'][0]}, "
                                f"{self.model_action['object'][1]}].")
                # One contract call per turn. The first decision asks for the
                # think block; later decisions see the history and answer JSON only.
                self.model_answer = ""
                self.model_status = "thinking ..." if first else "acting ..."
                instruction = task if first else "continue with the plan"
                conversation = messages(instruction, joints, grip, roll, last,
                                        think=False, marked=marked, previous=previous)
                if self.model_history:
                    conversation = [conversation[0]] + self.model_history + conversation[1:]
                answer = policy([image], conversation, on_token=self._model_token,
                                max_new_tokens=FAST_TOKENS)
                parsed = parse_primitive(answer)
                if not parsed.usable:
                    self.model_answer += "\n\n[answer incomplete; asking again]\n"
                    self.model_status = "answer incomplete — asking again ..."
                    answer = policy([image], conversation, on_token=self._model_token,
                                    max_new_tokens=FAST_TOKENS)
                    parsed = parse_primitive(answer)
                user_text = conversation[-1]["content"][-1]["text"]
                self.model_history += [
                    {"role": "user", "content": [{"type": "text", "text": user_text}]},
                    {"role": "assistant", "content": [{"type": "text", "text": answer}]},
                ]
                # Keep the original task and first-turn plan: truncating this list used
                # to erase them after three decisions, so later turns could not continue.
                first = False
                if not parsed.usable:
                    self.model_status = f"answer not executable: {parsed.error}"
                    stop.wait(1.0)
                    continue
                primitive = parsed.primitive
                self.model_action = primitive.as_object()
                if primitive.action == "done":
                    self.model_status = "plan complete"
                    break
                repeated = (self.last_primitives[-2:]
                            + [json.dumps(primitive.as_object(), sort_keys=True)]).count(
                                json.dumps(primitive.as_object(), sort_keys=True))
                if repeated >= 3:
                    self.model_status = (f"stopped: the same {primitive.action} three "
                                         f"times in a row — no progress")
                    break
                turns += 1
                if turns > MAX_DECISIONS:
                    self.model_status = f"stopped after {MAX_DECISIONS} decisions"
                    break
                self.model_status = f"execute {primitive.action}"
                before = self.message
                self.request({"primitive": primitive.as_object()})
                stop.wait(0.3)               # let the main loop apply the request
                while (not stop.is_set()
                       and (not self.settled(0.02) or self.message == before)):
                    stop.wait(0.1)
                self.model_status = f"result: {self.message}"
                self.last_primitives.append(
                    json.dumps(primitive.as_object(), sort_keys=True))
                stop.wait(0.3)
            if ((mode != "point" or stop.is_set())
                    and self.model_status != "plan complete"):
                self.model_status = "model stopped"
        except Exception as problem:
            self.model_status = f"model error: {problem}"
        finally:
            self.model_running = False


LAB: Lab


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_args) -> None:
        pass

    def _send(self, payload: bytes, kind: str = "application/json") -> None:
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self) -> None:  # noqa: N802
        if self.path.startswith("/frame.png"):
            self._send(LAB.frame or b"", "image/jpeg")
        elif self.path.startswith("/state"):
            self._send(json.dumps(LAB.overlay()).encode())
        else:
            self._send(PAGE.encode(), "text/html; charset=utf-8")

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length) or b"{}")
        if self.path.startswith("/model/start"):
            LAB.request({"model_start": body})
        elif self.path.startswith("/model/stop"):
            LAB.request({"model_stop": True})
        elif self.path.startswith("/render"):
            # Render now, on the lab's own thread, and answer with that exact frame.
            LAB.render_event = threading.Event()
            LAB.request({"render": True})
            LAB.render_event.wait(20.0)
            LAB.render_event = None
            self._send(LAB.frame or b"", "image/jpeg")
            return
        elif self.path.startswith("/plan"):
            primitive = body.get("primitive", {})
            ok = LAB.command(primitive.get("action", "go"),
                             *primitive.get("object", [320, 320]),
                             toward=primitive.get("toward"), dry_run=True)
            self._send(json.dumps({"ok": bool(ok),
                                   "message": LAB.message}).encode())
            return
        elif self.path.startswith("/toward"):
            pixel = LAB.toward_pixel(float(body["u"]), float(body["v"]),
                                     str(body.get("direction", "left")))
            self._send(json.dumps({"toward": pixel}).encode())
            return
        elif self.path.startswith("/primitive"):
            LAB.request({"primitive": body})
        elif self.path.startswith("/click"):
            LAB.request({"click": (body["u"], body["v"]),
                         "action": body.get("action", "go")})
        elif self.path.startswith("/loadcamera"):
            LAB.request({"load_camera": True})
        elif self.path.startswith("/undo"):
            LAB.request({"undo": True})
        elif self.path.startswith("/capture"):
            LAB.request({"capture": True})
        elif self.path.startswith("/retract"):
            LAB.request({"retract": True})
        elif self.path.startswith("/home"):
            LAB.request({"home": True})
        elif self.path.startswith("/reset_scene"):
            LAB.request({"reset_scene": True})
        elif self.path.startswith("/seed"):
            LAB.request({"scene_seed": int(body.get("seed", LAB.scene.seed))})
        elif self.path.startswith("/mode"):
            LAB.request({"mode": body.get("mode", "calibrate")})
        elif self.path.startswith("/reveal"):
            LAB.request({"reveal": True})
        elif self.path.startswith("/reset"):
            LAB.request({"reset": True})
        LAB.wait()                     # answer with the state *after* the action
        self._send(json.dumps(LAB.overlay()).encode())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8092)
    parser.add_argument("--seed", type=int, default=2)
    args = parser.parse_args()

    try:
        claim("calib_lab")
    except ArmBusy as busy:
        print(busy)
        raise SystemExit(1) from busy

    global LAB
    LAB = Lab(args.seed, persist=True)
    LAB.render()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"point-at-the-fingertip lab on http://127.0.0.1:{args.port}")

    last = time.perf_counter()
    frame_at = last
    try:
        while True:                       # MuJoCo's renderer lives on this thread
            now = time.perf_counter()
            LAB.drain()
            LAB.step(now - last)
            last = now
            if now - frame_at > 1.0 / 30.0:
                LAB.render()
                frame_at = now
            time.sleep(0.002)
    except KeyboardInterrupt:
        server.shutdown()


PAGE = """<!doctype html>
<meta charset="utf-8">
<title>point at the fingertips</title>
<style>
  :root { color-scheme: dark; }
  body { margin:0; display:grid; grid-template-columns: 1fr 340px; height:100vh;
         background:#0d0f14; color:#d8dee9; font:13px/1.5 -apple-system, system-ui, sans-serif; }
  #stage { position:relative; display:flex; align-items:center; justify-content:center; padding:10px; }
  #wrap { position:relative; }
  #img { display:block; width:min(92vh, 100%); cursor:crosshair; user-select:none; }
  .mark { position:absolute; width:10px; height:10px; margin:-5px 0 0 -5px; border-radius:50%;
          border:2px solid #ffd400; pointer-events:none; }
  .mark.old { border-color:#5f6b80; }
  .mark.re { border-color:#4fd1c5; }
  .mark.target { border-color:#ff6b6b; }
  .mark.push { border-color:#ff9f43; }
  .mark.model { width:14px; height:14px; margin:-7px 0 0 -7px; border-color:#ff2d55;
                box-shadow:0 0 0 2px #0d0f14; }
  aside { border-left:1px solid #232838; padding:16px; overflow-y:auto; }
  h1 { font-size:12px; letter-spacing:.08em; text-transform:uppercase; color:#9aa3b8; margin:18px 0 8px; }
  h1:first-child { margin-top:0; }
  .row { display:flex; justify-content:space-between; line-height:1.9; color:#b9c0cd; }
  .k { color:#7d869a; }
  button { width:100%; margin:6px 0; padding:9px; background:#1b2130; color:#d8dee9;
           border:1px solid #2c3444; border-radius:8px; font:inherit; cursor:pointer; }
  button:hover { background:#222a3b; }
  button:disabled { opacity:.4; cursor:default; }
  progress { width:100%; height:8px; accent-color:#4fd1c5; }
  button.act.on, button.mode.on { background:#26402f; border-color:#3d6b4f; color:#c9f0d3; }
  #modes { display:grid; grid-template-columns:1fr 1fr; gap:6px; }
  #msg.warn { border-color:#7a3b33; color:#ffb4a2; }
  #argbox { font-family: ui-monospace, monospace; font-size:11.5px; color:#8fa0bb;
            margin-top:4px; min-height:1.4em; }
  #msg { margin:0 0 12px; padding:10px; background:#151a22; border:1px solid #232a35;
         border-radius:8px; color:#cfd6e3; min-height:2.4em; }
  input[type=text], input[type=number] { width:100%; box-sizing:border-box; margin:4px 0; padding:7px;
                     background:#151a22; color:#d8dee9; border:1px solid #2c3444;
                     border-radius:6px; font:inherit; }
  label.check { display:flex; gap:7px; align-items:center; color:#9aa3b8; margin:6px 0; }
  #modelbuttons, #scenerow { display:grid; grid-template-columns:1fr 1fr; gap:6px; }
  #modelstatus { color:#8fa0bb; min-height:1.5em; margin:5px 0; }
  #modelanswer, #modellog { max-height:42vh; min-height:70px; overflow:auto; white-space:pre-wrap;
                 word-break:break-word; margin:6px 0 0; padding:8px;
                 background:#11161d; border:1px solid #232a35; border-radius:8px;
                 color:#b9c7da; font:11px/1.45 ui-monospace, monospace; }
  #modellog { max-height:55vh; border-color:#2d4a5a; }
</style>
<div id="stage"><div id="wrap"><img id="img" alt="scene" src="/frame.png"><div id="marks"></div></div></div>
<aside>
  <h1>mode</h1>
  <div id="modes">
    <button class="mode on" data-mode="calibrate">calibrate</button>
    <button class="mode" data-mode="control">control</button>
  </div>
  <div id="msg"></div>
  <div id="how" class="k"></div>
  <h1>model</h1>
  <input id="modeltask" type="text" placeholder="instruction" value="pick the red cube">
  <select id="modelform">
    <option value="">choose a training form…</option>
    <option value="pick">pick the …</option>
    <option value="grab">grab the …</option>
    <option value="touch">touch the …</option>
    <option value="go">go the …</option>
    <option value="hover over">hover over the …</option>
    <option value="push left">push the … left</option>
    <option value="push right">push the … right</option>
    <option value="push near">push the … near</option>
    <option value="push far">push the … far</option>
  </select>
  <input id="modelpath" type="text" placeholder="model or adapter"
         value="styal/pointing-halo-multiturn-1e-merged">
  <div id="modelrow">
    <select id="modelmode">
      <option value="point">point only</option>
      <option value="primitive" selected>full contract</option>
    </select>
    <select id="modelintent">
      <option value="auto" selected>from the words</option>
      <option value="touch">touch</option>
      <option value="go">go</option>
      <option value="pick">pick</option>
    </select>
  </div>
  <div class="k">point only: the adapter answers a pixel and the geometry runs the
    action. with "from the words", grab or pick closes the jaws, touch goes down,
    go hovers. the full contract asks the model for the action too.</div>
  <div id="modelbuttons">
    <button id="modelstart">start model</button>
    <button id="modelstop">stop model</button>
  </div>
  <div id="modelstatus">model stopped</div>
  <div id="modelpixel" class="k"></div>
  <pre id="modelanswer"></pre>
  <h1>model log</h1>
  <pre id="modellog"></pre>
  <h1>scene</h1>
  <div id="scenerow">
    <input id="seed" type="number" step="1" value="2" aria-label="scene seed">
    <button id="setseed">set seed</button>
  </div>
  <button id="resetscene">reset scene</button>
  <div id="scenestatus" class="k"></div>
  <h1>calibration</h1>
  <progress id="calprogress" max="16" value="0"></progress>
  <div id="cal"></div>
  <button id="undo">undo last click</button>
  <button id="capture">save a picture of the last command</button>
  <button id="usecamera">use saved camera</button>
  <button id="retract">lift out of the box</button>
  <button id="home">back to the ready pose</button>
  <button id="reveal">reveal reprojection</button>
  <button id="reset">start again</button>
  <div id="controls">
  <h1>click an action, then click the picture</h1>
  <div id="actions">
    <button class="act on" data-act="touch">touch it</button>
    <button class="act" data-act="go">go over it</button>
    <button class="act" data-act="pick">pick it</button>
    <button class="act" data-act="place">place it</button>
    <button class="act" data-act="push">push it (object, then destination)</button>
  </div>
  <h1>jaw</h1>
  <button id="jawopen">open jaws</button>
  <button id="jawclose">close jaws</button>
  <input id="jawroll" type="number" step="5" value="0" aria-label="wrist roll degrees">
  <button id="jawset">set wrist roll</button>
  <button id="done">done</button>
  <div id="argbox" class="k"></div>
  <div id="files" class="k"></div>
  </div>
  <h1>aim</h1>
  <div id="aim"></div>
</aside>
<script>
let status = {};
let modelEdited = false;
const img = document.getElementById('img');
const marks = document.getElementById('marks');

const put = () => fetch('/state').then(r => r.json());
const post = (url, body) => fetch(url, {method:'POST', body: JSON.stringify(body || {})})
  .then(r => r.json()).then(paint);

function row(key, value) {
  const div = document.createElement('div'); div.className = 'row';
  const a = document.createElement('span'); a.className = 'k'; a.textContent = key;
  const b = document.createElement('span'); b.textContent = value;
  div.append(a, b); return div;
}

function paint(next) {
  if (next) status = next;
  const message = document.getElementById('msg');
  message.textContent = status.message || '';
  message.className = (status.stuck ? 'warn' : (status.warn ? 'warn' : ''));
  if (status.stuck) message.textContent = 'the jaws are inside the box — press lift out';
  const control = status.mode === 'control';
  document.querySelectorAll('button.mode').forEach(button =>
    button.classList.toggle('on', button.dataset.mode === status.mode));
  document.getElementById('controls').style.display = control ? '' : 'none';
  document.getElementById('how').textContent = control
    ? (status.push_from ? 'push: click where the object should go' :
       'choose touch, go, pick, place or push, then click the picture; ' +
       'push takes two clicks, place needs a cube already held')
    : (status.moving ? 'arm moving — wait for it to stop' :
       'click where the two fingertips meet; 12 fitting poses + 4 held-out checks');
  img.style.cursor = !control && status.moving ? 'wait' : 'crosshair';
  const task = document.getElementById('modeltask');
  const path = document.getElementById('modelpath');
  if (!modelEdited) {
    if (status.model_task) task.value = status.model_task;
    if (status.model_path) path.value = status.model_path;
    if (status.model_mode) document.getElementById('modelmode').value = status.model_mode;
    if (status.model_intent) document.getElementById('modelintent').value = status.model_intent;
  }
  document.getElementById('modelstart').disabled = !!status.model_running;
  document.getElementById('modelstop').disabled = !status.model_running;
  document.getElementById('modelstatus').textContent =
    status.model_status || 'model stopped';
  const modelPixel = status.model_pixel;
  document.getElementById('modelpixel').textContent = modelPixel
    ? 'red marker = model pointed here: [' + modelPixel[0] + ', ' + modelPixel[1] + ']'
    : '';
  const modelAnswer = document.getElementById('modelanswer');
  modelAnswer.textContent = status.model_answer || '';
  if (status.model_running) modelAnswer.scrollTop = modelAnswer.scrollHeight;
  const modelLog = document.getElementById('modellog');
  modelLog.textContent = status.model_log || '';
  if (status.model_running) modelLog.scrollTop = modelLog.scrollHeight;
  const seed = document.getElementById('seed');
  if (document.activeElement !== seed) seed.value = status.scene_seed;
  const jawroll = document.getElementById('jawroll');
  if (document.activeElement !== jawroll) {
    jawroll.value = Math.round(((status.roll || 0) * 180) / Math.PI);
  }
  document.getElementById('scenestatus').textContent =
    'scene seed ' + status.scene_seed + ' · ' + Object.entries(status.cubes || {})
      .map(([name, pixel]) => name + ' [' + pixel[0] + ',' + pixel[1] + ']').join(' · ');
  const progress = document.getElementById('calprogress');
  progress.max = status.poses || 16;
  progress.value = (status.clicks || []).length;
  document.getElementById('undo').disabled = !(status.clicks || []).length;
  const cal = document.getElementById('cal');
  cal.replaceChildren(
    row('pose', status.pose + ' / ' + status.poses),
    row('clicks', String(status.clicks.length)),
    row('arm', status.moving ? 'moving — wait' : 'still — click'),
    row('fit error', status.fit_error + ' px'),
    row('held-out', status.solved ? status.held_error + ' px' : '—'),
    row('rejected fits', String(status.rejected || 0)),
    row('camera centre', status.solved ? status.centre_error + ' mm off' : '—'),
  );
  document.getElementById('argbox').textContent =
    status.arg ? JSON.stringify(status.arg) : '';
  const files = document.getElementById('files');
  if (files) files.textContent = status.capture ? 'picture: ' + status.capture : '';
  document.getElementById('aim').replaceChildren(
    row('λ', status.lambda + ' m'),
    row('contact', status.contact_mm === null ? '—' : status.contact_mm + ' mm'),
    row('jaws', status.grasp || '—'),
  );
  draw();
}

function draw() {
  const scale = img.getBoundingClientRect().width / 640;
  marks.replaceChildren();
  const add = (dot, kind) => {
    const div = document.createElement('div');
    div.className = 'mark ' + kind;
    div.style.left = (dot[0] * scale) + 'px';
    div.style.top = (dot[1] * scale) + 'px';
    marks.append(div);
  };
  const clicks = status.clicks || [];
  clicks.forEach((dot, i) => add(dot, i === clicks.length - 1 ? '' : 'old'));
  (status.reprojected || []).forEach(dot => add(dot, 're'));
  if (status.push_from) add(status.push_from, 'push');
  if (status.target) add(status.target, 'target');
  if (status.model_pixel) add(status.model_pixel, 'model');
  if (status.model_toward) add(status.model_toward, 'push');
}

document.querySelectorAll('button.mode').forEach(button => {
  button.onclick = () => post('/mode', {mode: button.dataset.mode});
});
let action = 'touch';
document.querySelectorAll('button.act').forEach(button => {
  button.onclick = () => {
    action = button.dataset.act;
    document.querySelectorAll('button.act').forEach(other =>
      other.classList.toggle('on', other === button));
  };
});
img.addEventListener('click', e => {
  if (status.mode === 'calibrate' && status.moving) return;
  const rect = img.getBoundingClientRect();
  post('/click', {action: action,
                  u: (e.clientX - rect.left) / rect.width * 640,
                  v: (e.clientY - rect.top) / rect.height * 640});
});
document.getElementById('modelform').onchange = () => {
  const form = document.getElementById('modelform').value;
  if (!form) return;
  const task = document.getElementById('modeltask');
  const text = task.value.trim() || 'red cube';
  const match = text.match(/^(pick|grab|touch|go|hover over|push)\\s+(?:the\\s+)?(.*)$/);
  let object = match ? match[2] : text;
  object = object.replace(/\\s+(left|right|near|far)$/, '');
  task.value = form.startsWith('push')
    ? 'push the ' + object + ' ' + form.split(' ')[1]
    : form + ' the ' + object;
  modelEdited = true;
};
['modeltask', 'modelform', 'modelpath', 'modelmode', 'modelintent'].forEach(id => {
  const field = document.getElementById(id);
  field.addEventListener('input', () => { modelEdited = true; });
  field.addEventListener('change', () => { modelEdited = true; });
});
document.getElementById('modelstart').onclick = () => post('/model/start', {
  task: document.getElementById('modeltask').value,
  model: document.getElementById('modelpath').value,
  mode: document.getElementById('modelmode').value,
  intent: document.getElementById('modelintent').value,
});
document.getElementById('modelstop').onclick = () => post('/model/stop');
// Every primitive the model can answer, so each one can be tried by hand. The jaw
// keeps the current roll when it only opens or shuts, and the roll button keeps the
// current opening, so one press changes one thing.
const currentRoll = () => Math.round(((status.roll || 0) * 180) / Math.PI);
const jaw = (closed, rotation) => post('/primitive', {action: 'jaw', closed, rotation});
document.getElementById('jawopen').onclick = () => jaw(false, currentRoll());
document.getElementById('jawclose').onclick = () => jaw(true, currentRoll());
document.getElementById('jawset').onclick = () => jaw((status.grip || 0) > 0.5,
  Number(document.getElementById('jawroll').value) || 0);
document.getElementById('done').onclick = () => post('/primitive', {action: 'done'});
document.getElementById('undo').onclick = () => post('/undo');
document.getElementById('capture').onclick = () => post('/capture');
document.getElementById('usecamera').onclick = () => post('/loadcamera');
document.getElementById('retract').onclick = () => post('/retract');
document.getElementById('home').onclick = () => post('/home');
document.getElementById('reveal').onclick = () => post('/reveal');
document.getElementById('reset').onclick = () => post('/reset');
document.getElementById('resetscene').onclick = () => post('/reset_scene');
document.getElementById('setseed').onclick = () => post('/seed', {
  seed: Number(document.getElementById('seed').value),
});
// the frame is a live feed: fetch it as a blob so the swap does not flash, and keep the
// last one on screen if a fetch fails
let frameUrl = null;
let pullingFrame = false;
async function pullFrame() {
  if (pullingFrame) return;
  pullingFrame = true;
  try {
    const response = await fetch('/frame.png', {cache: 'no-store'});
    if (!response.ok) throw new Error('frame ' + response.status);
    const blob = await response.blob();
    if (blob.size < 1000) throw new Error('empty frame');
    const next = URL.createObjectURL(blob);
    img.src = next;
    if (frameUrl) URL.revokeObjectURL(frameUrl);
    frameUrl = next;
  } catch (error) {
    document.getElementById('how').textContent = 'no frame yet: ' + error.message;
  } finally {
    pullingFrame = false;
  }
}
pullFrame();
setInterval(pullFrame, 45);
setInterval(async () => { status = await put(); paint(); }, 400);
paint();
</script>
"""

if __name__ == "__main__":
    main()
