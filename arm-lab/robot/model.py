"""The arm as data: the chain, the tool frame, the limits, the gripper, the home pose.

`assets/so101/arm.json` is written by `tools/convert_so101.py` from the SO-101 URDF
(`lerobot/robot-urdfs`, Apache-2.0). Nothing here knows about a simulator: this is the
description a real arm and a simulated one share, and it is what the kinematics, the IK
and the controller are written against.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets"

AXES = {
    "x": np.array([1.0, 0.0, 0.0]),
    "y": np.array([0.0, 1.0, 0.0]),
    "z": np.array([0.0, 0.0, 1.0]),
}


def rot_axis(axis: str, angle: float) -> np.ndarray:
    """Right-handed rotation about a principal axis."""
    unit = AXES[axis]
    c, s = np.cos(angle), np.sin(angle)
    if axis == "x":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float64)
    if axis == "y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)


def transform(rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = translation
    return matrix


@dataclass(frozen=True)
class JointSpec:
    axis: str  # "x" | "y" | "z"
    offset: tuple[float, float, float]  # joint origin, in the parent frame
    limit: tuple[float, float]  # radians, hard stop
    rpy: tuple[float, float, float] = (0.0, 0.0, 0.0)  # joint frame rotation, URDF order


@dataclass(frozen=True)
class GripperSpec:
    open_span: float  # jaw separation when open, metres
    closed_span: float
    length: float  # jaw length along the approach axis
    width: float
    force: float = 6.0  # newtons the servo can squeeze with; bounds the friction


@dataclass(frozen=True)
class ArmSpec:
    name: str
    joints: tuple[JointSpec, ...]
    tcp_offset: tuple[float, float, float]  # tool centre point, in the last joint frame
    radii: tuple[float, ...]  # capsule radius per link, used for collision
    gripper: GripperSpec
    tcp_rpy: tuple[float, float, float] = (0.0, 0.0, 0.0)  # tool frame rotation
    model: str = ""  # mesh set under assets/<model>; empty means draw capsules
    ready: tuple[float, float, float] = (0.16, 0.0, 0.30)  # home pose, tool frame


@dataclass
class ArmState:
    axes: list[str]
    offsets: np.ndarray  # (n, 3)
    limits: np.ndarray  # (n, 2)
    tcp_offset: np.ndarray  # (3,)
    radii: np.ndarray  # (n,)
    origin_rpy: np.ndarray  # (n, 3)
    tcp_rpy: np.ndarray  # (3,)
    model: str
    ready: np.ndarray  # (3,) tool target of the home pose
    gripper_open: float
    gripper_closed: float
    jaw_length: float
    jaw_width: float
    gripper_force: float



# Where the jaws actually grip, relative to the tool centre point, in the tool frame and
# per opening. The SO-101's gripper is asymmetric: the moving jaw swings, so the point
# between the fingers travels both down and sideways as the jaws open. Aiming the tool
# centre at a cube put the cube under the fixed finger and the fingertips on its top
# face — nothing could ever be picked up.
#
# Measured in MuJoCo from the two fingertips at the home pose (the offsets are fixed in
# the tool frame, so they hold at any pose).
GRASP_OFFSETS = (
    (0.00, (-0.051, 0.002, 0.013)),
    (0.25, (-0.049, 0.000, 0.031)),
    (0.50, (-0.037, 0.000, 0.046)),
    (0.75, (-0.019, 0.000, 0.053)),
    (1.00, (-0.001, 0.000, 0.051)),
)
GRASP_OPEN = 0.75   # jaws about 41 mm apart: room for a 30 mm cube

# The non-moving jaw's tip, measured in MuJoCo from fixed_jaw_sph_tip1. It does not
# change with the opening: this is the point the pointing model is asking for.
FIXED_TIP_OFFSET = np.array([0.0002, 0.0002, 0.0515], dtype=np.float64)


def fixed_tip_offset() -> np.ndarray:
    """Tool-frame vector from the tool centre to the fixed jaw tip."""
    return FIXED_TIP_OFFSET.copy()


def grasp_offset(grip: float) -> np.ndarray:
    """Tool-frame vector from the tool centre to the point between the fingers."""
    grip = float(min(max(grip, 0.0), 1.0))
    for (g0, o0), (g1, o1) in zip(GRASP_OFFSETS, GRASP_OFFSETS[1:]):
        if grip <= g1:
            blend = (grip - g0) / (g1 - g0)
            return np.asarray(o0) * (1.0 - blend) + np.asarray(o1) * blend
    return np.asarray(GRASP_OFFSETS[-1][1])


def manifest_path(name: str = "so101") -> Path:
    return ASSETS / name / "arm.json"


def arm_from_manifest(name: str = "so101") -> ArmSpec:
    """The ArmSpec for a model: joints, tool frame, radii, gripper, home pose."""
    data = json.loads(manifest_path(name).read_text())
    joints = tuple(
        JointSpec(axis=joint["axis"], offset=tuple(joint["offset"]), limit=tuple(joint["limit"]),
                  rpy=tuple(joint["rpy"]))
        for joint in data["joints"]
    )
    gripper = data["gripper"]
    return ArmSpec(
        name=data["name"],
        joints=joints,
        tcp_offset=tuple(data["tcp_offset"]),
        radii=tuple(data["radii"]),
        gripper=GripperSpec(open_span=gripper["open_span"], closed_span=gripper["closed_span"],
                            length=gripper["length"], width=gripper["width"], force=gripper["force"]),
        tcp_rpy=tuple(data["tcp_rpy"]),
        model=data["name"],
        ready=tuple(data.get("ready", (0.16, 0.0, 0.30))),
    )


def arm_state(name: str = "so101") -> ArmState:
    """The kinematic ArmState the IK solves against, built from the manifest alone."""
    spec = arm_from_manifest(name)
    return ArmState(
        axes=[joint.axis for joint in spec.joints],
        offsets=np.asarray([joint.offset for joint in spec.joints], dtype=np.float64),
        limits=np.asarray([joint.limit for joint in spec.joints], dtype=np.float64),
        tcp_offset=np.asarray(spec.tcp_offset, dtype=np.float64),
        radii=np.asarray(spec.radii, dtype=np.float64),
        origin_rpy=np.asarray([joint.rpy for joint in spec.joints], dtype=np.float64),
        tcp_rpy=np.asarray(spec.tcp_rpy, dtype=np.float64),
        model=spec.model,
        ready=np.asarray(spec.ready, dtype=np.float64),
        gripper_open=spec.gripper.open_span,
        gripper_closed=spec.gripper.closed_span,
        jaw_length=spec.gripper.length,
        jaw_width=spec.gripper.width,
        gripper_force=spec.gripper.force,
    )
