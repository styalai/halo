"""The MuJoCo world: the SO-101 on the LeRobot tabletop scene.

Physics and pixels come from `lerobot/so101-tabletop-mujoco` (Apache-2.0): the
Menagerie arm, a table, four 3 cm cubes and an open box, two cameras and a wrist
camera. Our kinematic chain and IK drive its position actuators, which take joint
angles in radians in the same order as the URDF — so there is one convention
across the whole project.

The renderer is built at the size asked for, up to the 960-pixel buffer the model
declares; the camera is a fixed one the viewer rewrites from an orbit state.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SCENE = ROOT / "assets" / "mj" / "so101_tabletop.xml"
ARM = ROOT / "assets" / "mj" / "robotstudio_so101" / "so101.xml"

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")

# The frame is the robot's, not the camera's: see robot/frame.py. Re-exported here so
# the simulator, the viewer and the policy all name the same three vectors.
from robot.frame import to_graph  # noqa: E402
from robot.frame import FORWARD as CONTROL_FORWARD  # noqa: E402
from robot.frame import RIGHT as CONTROL_RIGHT      # noqa: E402
from robot.frame import UP as CONTROL_UP            # noqa: E402

# Where the camera starts: in front of and above the arm, looking back at it — the view
# the scene shipped with. It is only a viewpoint: the frame the keys and the dataset use
# is the arm's own, so moving this changes what you see and nothing else.
DEFAULT_AIM = {"target": (0.19, -0.02, 0.10), "yaw": -0.55, "pitch": 1.116, "distance": 0.546}
GRID_STEP = 0.1   # metres between the lines drawn on the table
CUBE_YAW = (-np.pi, np.pi)   # how far a cube may be turned from square to the table

# Where a cube may land, in the graph frame: the whole patch where the arm can hold its
# gripper vertical. A narrow patch let a policy answer the mean and score well without
# ever looking at the picture, which is exactly what one did.
# Measured, not wished for: the expert picks and places in 33 of 40 episodes across this
# patch. Wider, and the place point near the arm's base becomes unreachable and the
# grasp fails at the far corners.
CUBE_AREA = {"x": (-0.20, 0.20), "y": (0.12, 0.27)}
# And where the box may stand, so "carry it to the box" cannot be memorised either.
BOX_AREA = {"x": (-0.14, 0.14), "y": (0.19, 0.27)}
CLEARANCE = 0.13   # metres between a cube and the box centre
GRIPPER_OPEN = 1.745
GRIPPER_SHUT = -0.175
CONTROL_HZ = 30.0
FRAMEBUFFER = 960   # offscreen buffer the renderer is allowed to use


@dataclass
class MuJoCoState:
    joints: np.ndarray  # six, radians
    gripper: float  # radians, the jaw joint
    cubes: dict[str, np.ndarray]


def _quat_of(rotation: np.ndarray) -> np.ndarray:
    """(w, x, y, z) for a rotation matrix, the order MuJoCo stores."""
    trace = float(np.trace(rotation))
    if trace > 0.0:
        scale = np.sqrt(trace + 1.0) * 2.0
        return np.array([0.25 * scale, (rotation[2, 1] - rotation[1, 2]) / scale,
                         (rotation[0, 2] - rotation[2, 0]) / scale, (rotation[1, 0] - rotation[0, 1]) / scale])
    index = int(np.argmax(np.diag(rotation)))
    if index == 0:
        scale = np.sqrt(1.0 + rotation[0, 0] - rotation[1, 1] - rotation[2, 2]) * 2.0
        return np.array([(rotation[2, 1] - rotation[1, 2]) / scale, 0.25 * scale,
                         (rotation[0, 1] + rotation[1, 0]) / scale, (rotation[0, 2] + rotation[2, 0]) / scale])
    if index == 1:
        scale = np.sqrt(1.0 + rotation[1, 1] - rotation[0, 0] - rotation[2, 2]) * 2.0
        return np.array([(rotation[0, 2] - rotation[2, 0]) / scale, (rotation[0, 1] + rotation[1, 0]) / scale,
                         0.25 * scale, (rotation[1, 2] + rotation[2, 1]) / scale])
    scale = np.sqrt(1.0 + rotation[2, 2] - rotation[0, 0] - rotation[1, 1]) * 2.0
    return np.array([(rotation[1, 0] - rotation[0, 1]) / scale, (rotation[0, 2] + rotation[2, 0]) / scale,
                     (rotation[1, 2] + rotation[2, 1]) / scale, 0.25 * scale])


def _arm_spec(with_props: bool = False, physical: bool = False) -> mujoco.MjSpec:
    spec = mujoco.MjSpec.from_file(str(SCENE))
    if with_props:
        from mj.props import add_physical_pool, add_pool

        add_physical_pool(spec) if physical else add_pool(spec)
    arm = mujoco.MjSpec.from_file(str(ARM))
    for field in ("timestep", "iterations", "ls_iterations", "impratio", "integrator", "cone", "jacobian", "solver"):
        try:
            setattr(spec.option, field, getattr(arm.option, field))
        except (AttributeError, ValueError):
            continue
    spec.attach(arm, site="so101_mount", prefix="")
    # Aim the wrist camera down the fingers: the mounted 33-degree tilt made the image
    # axes cross the world axes, so a "forward" command in the camera frame smeared
    # sideways. Straight down the tool axis, image up is tool up and forward is the
    # approach — which is what a wrist camera is for.
    return spec


class Scene:
    def __init__(self, seed: int = 0, varied: bool = False, physical: bool = False,
                 box_under_jaw: bool = False) -> None:
        self.varied = varied
        self.physical = physical
        self.box_under_jaw = box_under_jaw
        self.model = _arm_spec(with_props=varied, physical=physical).compile()
        # The scene ships a 480-pixel framebuffer; anything larger is refused by the
        # renderer unless the model says it is allowed.
        self.model.vis.global_.offwidth = FRAMEBUFFER
        self.model.vis.global_.offheight = FRAMEBUFFER
        self.data = mujoco.MjData(self.model)
        self._budget = 0.0   # unspent simulated time, carried between calls
        self.seed = seed
        self._renderer: mujoco.Renderer | None = None
        self._aim = {"target": np.array(DEFAULT_AIM["target"], dtype=np.float64),
                     "yaw": DEFAULT_AIM["yaw"], "pitch": DEFAULT_AIM["pitch"],
                     "distance": DEFAULT_AIM["distance"]}
        self._aim_camera()
        self.actuator = {
            mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, index): index
            for index in range(self.model.nu)
        }
        # Where the arm's joints live in qpos. The first entries belong to the cubes'
        # free joints, so indexing qpos from zero reads a cube and looks like a pose.
        self.joint_address = np.array([
            self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)]
            for name in JOINTS])
        self.cube_bodies = [name for name in ("red_cube", "green_cube", "blue_cube", "yellow_cube")
                            if self._body(name) is not None]
        from mj.props import COLOURS as _COLOURS, SHAPES as _SHAPES, name_of

        self.prop_names = [name_of(shape, colour) for shape in _SHAPES for colour in _COLOURS]
        self.box_colour = "green"
        self.reset(seed)

    def _aim_camera(self, name: str = "front") -> None:
        """Place the fixed camera from the orbit state: target, yaw, pitch, distance."""
        index = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, name)
        if index < 0:
            return
        target = self._aim["target"]
        yaw = self._aim["yaw"]
        pitch = self._aim["pitch"]
        distance = self._aim["distance"]
        eye = target + distance * np.array([np.sin(pitch) * np.cos(yaw),
                                            np.sin(pitch) * np.sin(yaw),
                                            np.cos(pitch)])
        self._widen_camera(eye=eye, target=target, name=name)
        mujoco.mj_forward(self.model, self.data)

    def camera_state(self) -> dict:
        """The orbit state, so the page can show that a camera move landed."""
        return {"yaw": round(float(self._aim["yaw"]), 3), "pitch": round(float(self._aim["pitch"]), 3),
                "distance": round(float(self._aim["distance"]), 3)}

    def jitter_view(self, rng, yaw: float = 0.10, pitch: float = 0.035,
                    distance: float = 0.02) -> None:
        """Nudge the camera around its default, fixed for the whole episode.

        A camera that never moves lets a policy memorise "a red blob at this pixel means
        x = 0.14". A little wobble makes it read the relation between the cube and the
        jaws instead, while keeping the mapping learnable.
        """
        self._aim = {"target": np.array(DEFAULT_AIM["target"], dtype=np.float64),
                     "yaw": DEFAULT_AIM["yaw"] + float(rng.uniform(-yaw, yaw)),
                     "pitch": DEFAULT_AIM["pitch"] + float(rng.uniform(-pitch, pitch)),
                     "distance": DEFAULT_AIM["distance"] + float(rng.uniform(-distance, distance))}
        self._aim_camera()

    def reset_view(self) -> None:
        self._aim = {"target": np.array(DEFAULT_AIM["target"], dtype=np.float64),
                     "yaw": DEFAULT_AIM["yaw"], "pitch": DEFAULT_AIM["pitch"],
                     "distance": DEFAULT_AIM["distance"]}
        self._aim_camera()

    def orbit(self, yaw: float, pitch: float) -> None:
        self._aim["yaw"] -= yaw
        self._aim["pitch"] = float(np.clip(self._aim["pitch"] - pitch, -0.55, 0.55))
        self._aim_camera()

    def zoom(self, factor: float) -> None:
        self._aim["distance"] = float(np.clip(self._aim["distance"] * factor, 0.30, 2.0))
        self._aim_camera()

    def pan(self, dx: float, dy: float) -> None:
        index = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "front")
        rotation = self.model.cam_mat0[index].reshape(3, 3)
        right = rotation[:, 0]
        up = rotation[:, 1]
        step = self._aim["distance"] * 0.0015
        self._aim["target"] = self._aim["target"] + right * dx * step + up * -dy * step
        self._aim_camera()

    def control_axes(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The graph frame the policy and the viewer both speak."""
        from robot.frame import axes

        return axes()

    def _widen_camera(self, eye, target, name: str = "front") -> None:
        """Replace the scene's close front camera with a view of the whole workspace."""
        index = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, name)
        if index < 0:
            return
        eye = np.asarray(eye, dtype=np.float64)
        target = np.asarray(target, dtype=np.float64)
        forward = target - eye
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, np.array([0.0, 0.0, 1.0]))
        right /= np.linalg.norm(right)
        up = np.cross(right, forward)
        rotation = np.stack([right, up, -forward], axis=1)   # columns: camera axes in world
        self.model.cam_pos[index] = eye
        self.model.cam_mat0[index] = rotation.T.reshape(9)
        self.model.cam_quat[index] = _quat_of(rotation)
        self.model.cam_fovy[index] = 48.0

    def _body(self, name: str) -> int:
        index = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
        return index if index >= 0 else -1

    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            self.seed = seed
        mujoco.mj_resetData(self.model, self.data)
        rng = np.random.default_rng(self.seed)
        self.set_joints(np.array([0.0, -1.05, 1.05, 0.60, 0.0]), 0.3)
        box_index = self._body("box")
        self.box_colour = "green"
        if self.varied and box_index >= 0:
            from mj.props import COLOURS, park

            self.box_colour = str(rng.choice(list(COLOURS)))
            tint = COLOURS[self.box_colour]
            for geom in range(self.model.ngeom):
                if self.model.geom_bodyid[geom] == box_index:
                    self.model.geom_rgba[geom][:3] = tint[:3]
                    self.model.geom_rgba[geom][3] = 1.0
            for name in self.prop_names:            # nothing shows until place_props()
                park(self, self._body(name))
        if box_index >= 0:
            if self.box_under_jaw:
                # the box directly below the jaws, so the first frame already has the
                # target of "put it in the box" in view under the fingers
                from robot.kinematics import tcp_pose
                from robot.model import arm_state, grasp_offset

                arm = arm_state()
                tool, rotation = tcp_pose(arm, self.joints()[:5])
                jaws = to_graph(tool + rotation @ grasp_offset(0.8))
                bx = float(np.clip(jaws[0], *BOX_AREA["x"]))
                by = float(np.clip(jaws[1], *BOX_AREA["y"]))
            else:
                bx = float(rng.uniform(*BOX_AREA["x"]))
                by = float(rng.uniform(*BOX_AREA["y"]))
            self.model.body_pos[box_index][:2] = (CONTROL_RIGHT * bx + CONTROL_FORWARD * by)[:2]
        box_at = (self.model.body_pos[box_index][:2] if box_index >= 0
                  else np.zeros(2))
        for name in self.cube_bodies:
            body = self.model.body(self._body(name))
            if self.varied:
                # the description scenes draw their props from the pool, so the four
                # action cubes stay under the table: a picture with objects the text
                # does not mention is worse than no picture
                address = self.model.jnt_qposadr[body.jntadr[0]]
                self.data.qpos[address:address + 3] = [0.0, 0.0, -2.0]
                continue
            joint = body.jntadr[0]
            qadr = self.model.jnt_qposadr[joint]
            angle = float(rng.uniform(*CUBE_YAW))
            # Spread across the table: clustered in front of the arm they hide behind
            # it from the operator's view, and a cube nobody can see cannot be picked.
            # Placed in the graph frame, inside the patch where the arm can hold its
            # gripper vertical and grasp — sampled in world coordinates they landed
            # outside it and could not be picked up at all.
            for _ in range(200):
                gx = float(rng.uniform(*CUBE_AREA["x"]))
                gy = float(rng.uniform(*CUBE_AREA["y"]))
                spot = CONTROL_RIGHT * gx + CONTROL_FORWARD * gy
                if np.linalg.norm(spot[:2] - box_at) > CLEARANCE:   # not inside the box
                    break
            self.data.qpos[qadr + 0] = spot[0]
            self.data.qpos[qadr + 1] = spot[1]
            self.data.qpos[qadr + 3] = np.cos(angle)  # free joint: pos(3) then quat(w,x,y,z)
            self.data.qpos[qadr + 4] = 0.0
            self.data.qpos[qadr + 5] = 0.0
            self.data.qpos[qadr + 6] = np.sin(angle)
        mujoco.mj_forward(self.model, self.data)

    def set_joints(self, joints: np.ndarray, grip: float) -> None:
        """Absolute joint targets in radians, plus the gripper as 0 open .. 1 closed."""
        joints = np.clip(np.asarray(joints, dtype=np.float64), self.model.actuator_ctrlrange[:5, 0],
                         self.model.actuator_ctrlrange[:5, 1])
        jaw = GRIPPER_OPEN + (GRIPPER_SHUT - GRIPPER_OPEN) * float(np.clip(grip, 0.0, 1.0))
        self.data.ctrl[0:5] = joints
        self.data.ctrl[5] = jaw

    def step(self, ticks: int = 1) -> None:
        for _ in range(ticks):
            mujoco.mj_step(self.model, self.data)

    def control(self, seconds: float) -> None:
        """Advance by `seconds` of simulated time, carrying the remainder forward.

        Rounding each call to whole timesteps with a floor of one made a loop that
        called it every few milliseconds step 5 ms per 2 ms of wall time, and the
        world ran half again as fast as it should.
        """
        step = float(self.model.opt.timestep)
        self._budget += max(0.0, float(seconds))
        ticks = int(self._budget // step)
        if ticks <= 0:
            return
        self._budget -= ticks * step
        self.step(ticks)

    def joints(self) -> np.ndarray:
        """The arm's measured joint angles (five joints and the jaw), from qpos."""
        return self.data.qpos[self.joint_address].copy()

    def set_body_position(self, name: str, position: np.ndarray) -> None:
        """Put a prop at a world position, whether it is a mocap body or a free joint.

        A held cube has to move with the jaws. The varied props are mocap, but the four
        default cubes are free joints, so `mocap_pos` silently indexes -1 for them.
        """
        body = self._body(name)
        position = np.asarray(position, dtype=np.float64)
        mocap = int(self.model.body_mocapid[body])
        if mocap >= 0:
            self.data.mocap_pos[mocap] = position
        else:
            joint = int(self.model.body_jntadr[body])
            if joint < 0:
                raise ValueError(f"{name} has neither a mocap body nor a free joint")
            qadr = int(self.model.jnt_qposadr[joint])
            self.data.qpos[qadr:qadr + 3] = position
            dof = int(self.model.jnt_dofadr[joint])
            self.data.qvel[dof:dof + 6] = 0.0       # no drift once it is placed
        mujoco.mj_forward(self.model, self.data)

    def state(self) -> MuJoCoState:
        """The graspable objects on the bench, whatever the scene is made of.

        A varied scene draws slabs, prisms and cylinders instead of the four cubes, and
        the controller only ever asks this dict what is on the table. Reporting the props
        here is what lets one controller work for both.
        """
        joints = np.array([self.data.ctrl[index] for index in range(6)])
        cubes = {}
        if self.varied:
            for name in self.prop_names:
                body = self._body(name)
                if body < 0:
                    continue
                here = self.data.xpos[body].copy()
                if here[2] > 0.0:            # parked props sit under the table
                    cubes[name] = here
        else:
            for name in self.cube_bodies:
                body = self._body(name)
                cubes[name] = self.data.xpos[body].copy()
        return MuJoCoState(joints=joints, gripper=float(joints[5]), cubes=cubes)

    def camera_frame(self, name: str = "front") -> tuple[np.ndarray, np.ndarray, float]:
        """(eye, rotation, focal) of a camera: world = eye + R @ camera.

        The *runtime* pose, not the model's: a camera mounted on a body — the wrist one —
        has a fixed mount offset and an initial orientation in the model, while where it
        actually is and which way it looks live in `data.cam_xpos` / `data.cam_xmat`.
        Reading the model's copy made the wrist projection return pixels off the screen.
        """
        index = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, name)
        eye = self.data.cam_xpos[index].copy()
        # cam_xmat already has the camera's axes as *columns*; cam_mat0 has them as rows,
        # which is why the old code transposed it and this one must not
        rotation = self.data.cam_xmat[index].reshape(3, 3).copy()
        focal = 0.5 * FRAMEBUFFER / np.tan(np.radians(self.model.cam_fovy[index]) / 2.0)
        return eye, rotation, focal

    def project(self, points: np.ndarray, name: str = "front", size: int = FRAMEBUFFER) -> np.ndarray:
        """World points to pixels in the rendered frame."""
        eye, rotation, focal = self.camera_frame(name)
        focal *= size / FRAMEBUFFER
        out = []
        for point in np.atleast_2d(points):
            local = rotation.T @ (point - eye)
            depth = -local[2]
            if depth <= 1e-6:
                out.append([np.nan, np.nan])
                continue
            # MuJoCo's camera looks down -z with image y up; pixels index downward,
            # so the row is the negated image y.
            out.append([focal * local[0] / depth + size / 2.0,
                        size / 2.0 - focal * local[1] / depth])
        return np.array(out)

    def ray(self, u: float, v: float, name: str = "front", size: int = FRAMEBUFFER) -> tuple[np.ndarray, np.ndarray]:
        """Pixel to a world ray: (origin, direction)."""
        eye, rotation, focal = self.camera_frame(name)
        focal *= size / FRAMEBUFFER
        x = (u - size / 2.0) / focal
        y = -(v - size / 2.0) / focal   # pixels index downward
        direction = rotation @ np.array([x, y, -1.0])
        return eye, direction / np.linalg.norm(direction)

    def render(self, camera: str = "front", size: int = FRAMEBUFFER, axes: bool = True) -> np.ndarray:
        if self._renderer is None or self._renderer.height != size:
            self._renderer = mujoco.Renderer(self.model, height=size, width=size)
        self._renderer.update_scene(self.data, camera=camera)
        frame = np.ascontiguousarray(self._renderer.render())
        return self._draw_axes(frame, camera, size) if axes else frame

    def _draw_axes(self, frame: np.ndarray, camera: str, size: int) -> np.ndarray:
        """Draw the graph on the table: a 10 cm grid and the x, y, z of the base.

        The grid is what turns the picture into something a coordinate can be read
        from — for a person lining up a grasp, and for a model asked to say where a
        cube is in metres.
        """
        from PIL import Image, ImageDraw

        image = Image.fromarray(frame)
        layer = Image.new("RGBA", image.size, (0, 0, 0, 0))
        grid = ImageDraw.Draw(layer)
        z = 0.003
        xs = np.arange(-0.2, 0.601, GRID_STEP)
        ys = np.arange(-0.4, 0.401, GRID_STEP)
        for x in xs:
            ends = self.project(np.array([[x, ys[0], z], [x, ys[-1], z]]), camera, size)
            if np.isfinite(ends).all():
                grid.line([tuple(ends[0]), tuple(ends[1])], fill=(70, 60, 40, 70), width=1)
        for y in ys:
            ends = self.project(np.array([[xs[0], y, z], [xs[-1], y, z]]), camera, size)
            if np.isfinite(ends).all():
                grid.line([tuple(ends[0]), tuple(ends[1])], fill=(70, 60, 40, 70), width=1)
        image = Image.alpha_composite(image.convert("RGBA"), layer).convert("RGB")

        # Drawn on a clear patch of the table, not at the mount: the arm's own base
        # hides it there. The orientation is what the gizmo is for.
        origin = np.array([0.02, 0.24, 0.004])
        length = 0.055
        right, forward, up = self.control_axes()
        ends = np.stack([origin + right * length, origin + forward * length, origin + up * length])
        pixels = self.project(np.concatenate([origin[None, :], ends]), camera, size)
        image = image
        draw = ImageDraw.Draw(image)
        colours = ((235, 80, 80), (90, 200, 110), (90, 140, 235))
        labels = ("x", "y", "z")
        for index in range(3):
            start, end = pixels[0], pixels[index + 1]
            if np.isfinite(start).all() and np.isfinite(end).all():
                draw.line([tuple(start), tuple(end)], fill=colours[index], width=3)
                draw.text((end[0] + 5, end[1] - 6), labels[index], fill=colours[index])
        return np.asarray(image)

    def cubes_in_box(self) -> int:
        """How many cubes are resting inside the box.

        Measured from where a dropped cube actually settles: the floor is at z = 4 mm,
        so a cube in the box has its centre near 19 mm. The old test wanted more than
        20 mm above the box body's origin and could never be satisfied — no episode could
        ever be scored a success.
        """
        box = self._body("box")
        if box < 0:
            return 0
        centre = self.data.xpos[box]
        inside = 0
        for name in self.cube_bodies:
            position = self.data.xpos[self._body(name)]
            if (abs(position[0] - centre[0]) < 0.045 and abs(position[1] - centre[1]) < 0.045
                    and 0.005 < position[2] < 0.05):
                inside += 1
        return inside


if __name__ == "__main__":
    from PIL import Image

    scene = Scene()
    scene.set_joints(np.array([0.0, -1.05, 1.05, 0.60, 0.0]), 0.3)
    scene.control(1.0)
    Image.fromarray(scene.render()).save("/tmp/mj_scene.png")
    print("joints", np.round(scene.state().joints, 3), "| cubes", {k: np.round(v, 2).tolist() for k, v in scene.state().cubes.items()})
