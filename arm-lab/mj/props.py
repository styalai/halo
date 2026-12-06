"""The props a scene can hold: shapes, colours, and where they stand.

The action scenes carry four cubes because that is what the expert grasps. Descriptions
need more to talk about — a slab, a prism, a cylinder — in colours that are not always
the same four. So the spec is built with a pool of bodies parked out of sight, and each
episode shows the ones it wants.

A triangle is the one shape MuJoCo has no geom for, so it is a three-sided prism loaded
from `assets/mj/prism.obj` (six vertices, eight faces).
"""

from __future__ import annotations

import colorsys

import mujoco
import numpy as np

SHAPES = ("cube", "slab", "prism", "cylinder")
COLOURS = {
    "red": (0.80, 0.12, 0.12, 1.0),
    "green": (0.10, 0.55, 0.20, 1.0),
    "blue": (0.12, 0.30, 0.85, 1.0),
    "yellow": (0.92, 0.80, 0.10, 1.0),
    "orange": (0.95, 0.50, 0.10, 1.0),
    "purple": (0.55, 0.20, 0.70, 1.0),
}
PARKED_Z = -2.0     # where a hidden prop waits, under the table and out of frame
# Sizes, as a multiplier on a shape's base extent. Three words, because a description that
# never mentions size is one a model can pass by naming only colour and shape.
SIZES = ((0.70, "small"), (0.95, "medium"), (1.30, "large"))
SPACING = 0.075     # metres between two props on the table
EXTENT = {"cube": (0.015, 0.015, 0.015), "slab": (0.025, 0.012, 0.008),
          "prism": (0.017, 0.017, 0.008), "cylinder": (0.012, 0.012, 0.010)}


ARM_YELLOW = np.array([1.0, 0.82, 0.12])


def recolour_arm(scene, rng) -> tuple[float, float, float]:
    """A new tint for the arm, on every material that was Menagerie's yellow.

    The arm is the largest object in the picture and it looked the same in every frame
    we ever trained on, which is a shortcut: "the table with the yellow arm" is what the
    model can learn to recognise instead of the table. The new colour is desaturated on
    purpose — the props keep the vivid palette, so a tinted grey can never be mistaken
    for one of them, and "which is the red cube" stays answerable.

    The motors stay black: they are what makes the arm read as an arm.
    """
    hue = float(rng.uniform())
    saturation = float(rng.uniform(0.06, 0.30))
    value = float(rng.uniform(0.45, 0.92))
    tint = colorsys.hsv_to_rgb(hue, saturation, value)
    # Which materials were yellow is read once per scene: after the first recolour they
    # no longer are, and a second episode would quietly keep the first colour.
    indices = getattr(scene, "_arm_materials", None)
    if indices is None:
        indices = [index for index in range(scene.model.nmat)
                   if np.allclose(scene.model.mat_rgba[index][:3], ARM_YELLOW, atol=0.02)]
        scene._arm_materials = indices
    for index in indices:
        scene.model.mat_rgba[index][:3] = tint
    return tint


def size_of(rng) -> tuple[float, str]:
    """(scale, word) for a new prop."""
    scale, word = SIZES[int(rng.integers(len(SIZES)))]
    return float(scale) * float(rng.uniform(0.94, 1.06)), word


def scaled_extent(shape: str, scale: float) -> list[float]:
    extent = np.asarray(EXTENT[shape], dtype=np.float64)
    if shape == "cylinder":
        return [float(extent[0] * scale), float(extent[2] * scale), 0.0]
    if shape == "prism":
        return [scale, scale, scale]
    return [float(value * scale) for value in extent]


def name_of(shape: str, colour: str) -> str:
    return f"prop_{shape}_{colour}"


def add_physical_pool(spec) -> list[str]:
    """The same pool with physics: free joints, so the arm can touch, push and lift them.

    Descriptions only need a prop to be *visible* — a mocap body is placed exactly and
    never moves. Skills need it to be an object: a free joint, resting on the table, that
    the jaws can reach and displace.
    """
    spec.add_mesh(name="prop_prism", file="prism.obj")
    names = []
    for shape in SHAPES:
        for colour, rgba in COLOURS.items():
            body = spec.worldbody.add_body(name=name_of(shape, colour),
                                           pos=[0.0, 0.0, PARKED_Z])
            body.add_freejoint()
            geom = body.add_geom(mass=0.02, rgba=list(rgba), contype=1, conaffinity=1)
            if shape in ("cube", "slab"):
                geom.type = mujoco.mjtGeom.mjGEOM_BOX
                geom.size = list(EXTENT[shape])
            elif shape == "cylinder":
                geom.type = mujoco.mjtGeom.mjGEOM_CYLINDER
                geom.size = [EXTENT[shape][0], EXTENT[shape][2], 0.0]
            else:
                geom.type = mujoco.mjtGeom.mjGEOM_MESH
                geom.meshname = "prop_prism"
                geom.size = [1.0, 1.0, 1.0]
            names.append(name_of(shape, colour))
    return names


def add_pool(spec) -> list[str]:
    """Every shape in every colour, parked under the table. Returns their body names."""
    spec.add_mesh(name="prop_prism", file="prism.obj")
    names = []
    for shape in SHAPES:
        for colour, rgba in COLOURS.items():
            # mocap: placed exactly where we say and never moved by physics. The
            # description stage only needs them *visible*; a free body fell straight
            # through the table, which has nothing under it.
            body = spec.worldbody.add_body(name=name_of(shape, colour), pos=[0.0, 0.0, PARKED_Z])
            body.mocap = True
            geom = body.add_geom(mass=0.02, rgba=list(rgba), contype=0, conaffinity=0)
            if shape == "cube":
                geom.type = mujoco.mjtGeom.mjGEOM_BOX
                geom.size = list(EXTENT[shape])
            elif shape == "slab":
                geom.type = mujoco.mjtGeom.mjGEOM_BOX
                geom.size = list(EXTENT[shape])
            elif shape == "cylinder":
                geom.type = mujoco.mjtGeom.mjGEOM_CYLINDER
                geom.size = [EXTENT[shape][0], EXTENT[shape][2], 0.0]
            else:
                geom.type = mujoco.mjtGeom.mjGEOM_MESH
                geom.meshname = "prop_prism"
                geom.size = [1.0, 1.0, 1.0]
            names.append(name_of(shape, colour))
    return names


def park(scene, address: int) -> None:
    """Hide a prop: under the table, out of the picture, out of the physics.

    A mocap prop is moved by writing its mocap pose. A physical one has a free joint, so
    it is moved by writing qpos — and its velocity has to be cleared too: a body parked
    below the table keeps falling under gravity, and without this the stored 12 m/s
    carries over into the next episode and fires the prop through the table.
    """
    model, data = scene.model, scene.data
    geom = model.body_geomadr[address]
    model.geom_rgba[geom][3] = 0.0
    index = model.body_mocapid[address]
    if index >= 0:
        data.mocap_pos[index] = [0.0, 0.0, PARKED_Z]
        return
    joint = model.body_jntadr[address]
    if joint < 0:
        return
    qadr = model.jnt_qposadr[joint]
    data.qpos[qadr:qadr + 3] = [0.0, 0.0, PARKED_Z]
    data.qpos[qadr + 3:qadr + 7] = [1.0, 0.0, 0.0, 0.0]
    data.qvel[model.jnt_dofadr[joint]:model.jnt_dofadr[joint] + 6] = 0.0
    model.geom_contype[geom] = 0
    model.geom_conaffinity[geom] = 0


def show(scene, address: int, rgba, position, yaw: float = 0.0) -> None:
    """Put a prop at `position` in the world, make it visible, and stop it dead.

    A physical prop is placed by writing its free joint: position, orientation, and zero
    velocity. The velocity matters — a parked body has been falling since it was parked,
    and without clearing it the prop is fired through the table at 12 m/s.
    """
    model, data = scene.model, scene.data
    geom = model.body_geomadr[address]
    model.geom_rgba[geom] = rgba
    index = model.body_mocapid[address]
    if index >= 0:
        data.mocap_pos[index] = position
        return
    joint = model.body_jntadr[address]
    qadr = model.jnt_qposadr[joint]
    dof = model.jnt_dofadr[joint]
    data.qpos[qadr:qadr + 3] = position
    data.qpos[qadr + 3:qadr + 7] = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]
    data.qvel[dof:dof + 6] = 0.0
    model.geom_contype[geom] = 1
    model.geom_conaffinity[geom] = 1


def scatter(rng, count: int, area: dict, avoid=None,
            spacing: float | None = None) -> list[np.ndarray]:
    """`count` positions in the graph frame, spaced apart and clear of every `avoid`.

    `avoid` is one point or several — the box, and now the jaws, because the arm moves
    between episodes and a prop under the gripper makes "where is it" a trick question.

    `spacing` defaults to the bench value. A scene that has to look like a real bench
    passes a smaller one, because the real bench puts cubes close together.
    """
    keep_clear = [] if avoid is None else list(np.atleast_2d(np.asarray(avoid, dtype=float)))
    base = SPACING if spacing is None else float(spacing)
    # Two keep-clear discs (the box and the jaws) eat a good part of a small table, so the
    # spacing is given up before the count is: a scene with three props is still a scene,
    # a scene with a prop inside the gripper is not.
    for spacing in (base, base * 0.8, base * 0.6):
        spots: list[np.ndarray] = []
        for _ in range(1500):
            if len(spots) == count:
                break
            candidate = np.array([rng.uniform(*area["x"]), rng.uniform(*area["y"])])
            if any(np.linalg.norm(candidate - point) < 0.12 for point in keep_clear):
                continue
            if any(np.linalg.norm(candidate - other) < spacing for other in spots):
                continue
            spots.append(candidate)
        if len(spots) == count:
            return spots
    return spots
