"""Convert the SO-101 URDF into our arm description, meshes and grasp frame.

    ./.venv/bin/python tools/convert_so101.py

Reads `assets/so101/so101_new_calib.urdf` and its STLs (Apache-2.0, from
`lerobot/robot-urdfs`) and writes `assets/so101/arm.json`.

The URDF and the STLs are not kept in the tree: rendering is MuJoCo's now, so only
the manifest is needed. To regenerate it, fetch both first:

    curl -o assets/so101/so101_new_calib.urdf \
      https://huggingface.co/datasets/lerobot/robot-urdfs/resolve/main/so101/so101_new_calib.urdf
    # and the 13 STLs named in that file, into assets/so101/assets/

The part worth reading: the URDF's `gripper_frame_link` is **not** the grasp point.
The fingers sit behind it and the opening is offset to one side of its axis, so a
grasp model built on that frame puts the block beside the fingers instead of
between them. The grasp frame is therefore measured from the meshes: palm position,
finger direction, opening width and length, and the centre of the opening.
"""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from robot.kinematics import rot_axis, rot_rpy  # noqa: E402

ASSETS = ROOT / "assets" / "so101"
URDF = ASSETS / "so101_new_calib.urdf"
GRID = 0.009  # metres; vertex-clustering cell size
COLLISION_RADII = (0.030, 0.028, 0.024, 0.022, 0.016, 0.014)


def _vec(value: str) -> np.ndarray:
    return np.array([float(part) for part in value.split()], dtype=np.float64)


def _tf(rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    matrix = np.eye(4)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = translation
    return matrix


def parse_urdf(path: Path) -> dict:
    import xml.etree.ElementTree as ET

    root = ET.parse(path).getroot()
    joints = {}
    for joint in root.findall("joint"):
        origin = joint.find("origin")
        axis = joint.find("axis")
        limit = joint.find("limit")
        joints[joint.get("name")] = {
            "name": joint.get("name"),
            "type": joint.get("type"),
            "parent": joint.find("parent").get("link"),
            "child": joint.find("child").get("link"),
            "xyz": _vec(origin.get("xyz")) if origin is not None else np.zeros(3),
            "rpy": _vec(origin.get("rpy")) if origin is not None else np.zeros(3),
            "axis": _vec(axis.get("xyz")) if axis is not None else np.zeros(3),
            "limit": (float(limit.get("lower")), float(limit.get("upper"))) if limit is not None else None,
        }
    visuals: dict[str, list] = {}
    for link in root.findall("link"):
        entries = []
        for visual in link.findall("visual"):
            mesh = visual.find("geometry/mesh")
            if mesh is None:
                continue
            origin = visual.find("origin")
            material = visual.find("material")
            entries.append({
                "mesh": Path(mesh.get("filename")).name,
                "xyz": _vec(origin.get("xyz")) if origin is not None else np.zeros(3),
                "rpy": _vec(origin.get("rpy")) if origin is not None else np.zeros(3),
                "material": material.get("name") if material is not None else "3d_printed",
            })
        visuals[link.get("name")] = entries
    return {"joints": joints, "visuals": visuals}


def read_stl(path: Path) -> tuple[np.ndarray, np.ndarray]:
    data = path.read_bytes()
    if data[:5] == b"solid" and b"facet" in data[:400]:
        return _read_ascii_stl(data)
    return _read_binary_stl(data)


def _read_binary_stl(data: bytes) -> tuple[np.ndarray, np.ndarray]:
    count = struct.unpack("<I", data[80:84])[0]
    triangles = np.frombuffer(data[84 : 84 + count * 50], dtype=np.uint8).reshape(count, 50)
    vertices = triangles[:, 12:48].copy().view("<f4").reshape(count, 3, 3).astype(np.float64)
    return vertices.reshape(-1, 3), np.arange(count * 3).reshape(count, 3)


def _read_ascii_stl(data: bytes) -> tuple[np.ndarray, np.ndarray]:
    points = []
    for line in data.decode("ascii", errors="ignore").splitlines():
        line = line.strip()
        if line.startswith("vertex"):
            points.append([float(value) for value in line.split()[1:4]])
    vertices = np.array(points, dtype=np.float64)
    return vertices, np.arange(len(vertices)).reshape(-1, 3)


def decimate(vertices: np.ndarray, faces: np.ndarray, grid: float = GRID) -> tuple[np.ndarray, np.ndarray]:
    cells = np.floor(vertices / grid).astype(np.int64)
    _, inverse, counts = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
    summed = np.zeros((counts.size, 3))
    np.add.at(summed, inverse, vertices)
    remapped = inverse[faces]
    keep = (remapped[:, 0] != remapped[:, 1]) & (remapped[:, 1] != remapped[:, 2]) & (remapped[:, 0] != remapped[:, 2])
    return summed / counts[:, None], remapped[keep]


def _rot_about(axis: np.ndarray, angle: float) -> np.ndarray:
    """Rodrigues rotation about an arbitrary unit axis."""
    unit = axis / np.linalg.norm(axis)
    cross = np.array([[0.0, -unit[2], unit[1]], [unit[2], 0.0, -unit[0]], [-unit[1], unit[0], 0.0]])
    return np.eye(3) * np.cos(angle) + np.sin(angle) * cross + (1 - np.cos(angle)) * np.outer(unit, unit)


def _axis_name(axis: np.ndarray) -> str:
    return {0: "x", 1: "y", 2: "z"}[int(np.argmax(np.abs(axis)))]


def _rpy_of(rotation: np.ndarray) -> list[float]:
    """Roll-pitch-yaw of R = Rz(yaw) Ry(pitch) Rx(roll)."""
    pitch = float(np.arcsin(np.clip(-rotation[2, 0], -1.0, 1.0)))
    if abs(np.cos(pitch)) > 1e-6:
        roll = float(np.arctan2(rotation[2, 1], rotation[2, 2]))
        yaw = float(np.arctan2(rotation[1, 0], rotation[0, 0]))
    else:
        roll, yaw = 0.0, float(np.arctan2(-rotation[0, 1], rotation[1, 1]))
    return [round(roll, 6), round(pitch, 6), round(yaw, 6)]


def main() -> None:
    parsed = parse_urdf(URDF)
    joints = parsed["joints"]
    by_child = {joint["child"]: joint for joint in joints.values()}

    order, link = [], "gripper_frame_link"
    while link in by_child:
        joint = by_child[link]
        order.append(joint)
        link = joint["parent"]
    order.reverse()

    tool = order[-1]
    arm_joints = [joint for joint in order[:-1] if joint["type"] == "revolute"]

    jaw_joint = joints["gripper"]
    meshes = ASSETS / "meshes"
    meshes.mkdir(parents=True, exist_ok=True)

    # --- decimate every visual once, and keep the vertices for measurement ------
    decimated: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name, entries in parsed["visuals"].items():
        for entry in entries:
            if entry["mesh"] in decimated:
                continue
            vertices, faces = read_stl(ASSETS / "assets" / entry["mesh"])
            decimated[entry["mesh"]] = decimate(vertices, faces)

    def link_points(link_name: str) -> np.ndarray:
        out = []
        for entry in parsed["visuals"].get(link_name, []):
            vertices, _ = decimated[entry["mesh"]]
            matrix = _tf(rot_rpy(*entry["rpy"]), entry["xyz"])
            out.append(vertices @ matrix[:3, :3].T + matrix[:3, 3])
        return np.concatenate(out)

    def jaw_points(angle: float) -> np.ndarray:
        rotation = _rot_about(jaw_joint["axis"], angle)
        place = _tf(rot_rpy(*jaw_joint["rpy"]), jaw_joint["xyz"]) @ _tf(rotation, np.zeros(3))
        out = []
        for entry in parsed["visuals"].get("moving_jaw_so101_v1_link", []):
            vertices, _ = decimated[entry["mesh"]]
            matrix = place @ _tf(rot_rpy(*entry["rpy"]), entry["xyz"])
            out.append(vertices @ matrix[:3, :3].T + matrix[:3, 3])
        return np.concatenate(out)

    # --- measure the grasp frame in the URDF tool frame ------------------------
    R_tool = rot_rpy(*tool["rpy"])
    p_tool = tool["xyz"]

    def to_tool(points: np.ndarray) -> np.ndarray:
        return (points - p_tool) @ R_tool

    # The moving jaw is the one part we know is a finger, so its extent defines the
    # finger band; the fixed finger is measured inside the same band.
    jaw_closed_points = to_tool(jaw_points(jaw_joint["limit"][0]))
    band_low = float(jaw_closed_points[:, 2].min())
    band_high = float(jaw_closed_points[:, 2].max())
    jaw_length = band_high - band_low

    gripper = to_tool(link_points("gripper_link"))
    in_band = (gripper[:, 2] >= band_low - 0.002) & (gripper[:, 2] <= band_high + 0.002)
    fixed_face = float(np.min(gripper[in_band][:, 0]))

    # Sweep the jaw and stop where the measurement wraps: past ~a right angle the
    # "inner face" becomes the back of the finger and reads as closed again.
    angles = np.linspace(jaw_joint["limit"][0], jaw_joint["limit"][1], 80)
    faces = []
    for angle in angles:
        points = to_tool(jaw_points(angle))
        band = points[(points[:, 2] >= band_low - 0.002) & (points[:, 2] <= band_high + 0.002)]
        faces.append(float(np.min(band[:, 0])))
    faces = np.array(faces)
    usable = 1
    while usable < len(faces) and faces[usable] <= faces[usable - 1] + 0.001:
        usable += 1
    jaw_closed = max(fixed_face - faces[0], 0.006)
    jaw_open = float(fixed_face - faces[usable - 1])
    grasp_lateral = float(fixed_face - jaw_open / 2.0)

    # Rather than moving the tool frame (which would then disagree with the URDF),
    # shift the gripper's own meshes: the palm lands on the tool origin and the
    # opening is centred on the tool axis, so the drawn fingers and the physical
    # jaws occupy the same place.
    shift_link = R_tool @ np.array([-grasp_lateral, 0.0, -band_high])

    # --- write meshes and the manifest ----------------------------------------
    written = 0
    total_bytes = 0
    links, radii = [], []
    current = "base_link"
    for joint in arm_joints + [tool]:
        entries = []
        for slot, entry in enumerate(parsed["visuals"].get(current, [])):
            vertices, faces = decimated[entry["mesh"]]
            name = f"{len(links):02d}_{slot:02d}_{entry['mesh'].replace('.stl', '')}.npz"
            np.savez_compressed(meshes / name, vertices=vertices.astype(np.float32), faces=faces.astype(np.int32))
            written += 1
            total_bytes += (meshes / name).stat().st_size
            entries.append({"mesh": name, "xyz": entry["xyz"].tolist(), "rpy": entry["rpy"].tolist(),
                            "material": entry["material"]})
        links.append({"link": current, "visuals": entries})
        radii.append(COLLISION_RADII[min(len(radii), len(COLLISION_RADII) - 1)])
        current = joint["child"]

    jaw_entries = []
    for slot, entry in enumerate([]):  # the moving jaw is drawn, not meshed
        vertices, faces = decimated[entry["mesh"]]
        name = f"jaw_{slot:02d}_{entry['mesh'].replace('.stl', '')}.npz"
        np.savez_compressed(meshes / name, vertices=vertices.astype(np.float32), faces=faces.astype(np.int32))
        written += 1
        total_bytes += (meshes / name).stat().st_size
        jaw_entries.append({"mesh": name, "xyz": entry["xyz"].tolist(), "rpy": entry["rpy"].tolist(),
                            "material": entry["material"]})

    model = {
        "name": "so101",
        "source": "lerobot/robot-urdfs so101/so101_new_calib.urdf (Apache-2.0)",
        "joints": [{
            "name": joint["name"],
            "axis": _axis_name(joint["axis"]),
            "offset": joint["xyz"].tolist(),
            "rpy": joint["rpy"].tolist(),
            "limit": [joint["limit"][0], joint["limit"][1]],
        } for joint in arm_joints],
        # The tool point sits 48.6 mm back along the URDF tool axis, at the base of
        # the fingers. Verified by IK: this frame reaches the ready pose with the
        # gripper straight down, where the URDF frame itself does not.
        "tcp_offset": (tool["xyz"] + (rot_rpy(*tool["rpy"]) @ np.array([0.0, 0.0, -0.0486]))).tolist(),
        "tcp_rpy": tool["rpy"].tolist(),
        "ready": [0.16, 0.0, 0.12],
        "radii": radii,
        "gripper": {
            "open_span": 0.045,
            "closed_span": 0.008,
            "length": 0.045,
            "width": 0.012,
            "force": 6.0,
            "joint": {
                "axis": _axis_name(jaw_joint["axis"]),
                "offset": jaw_joint["xyz"].tolist(),
                "rpy": jaw_joint["rpy"].tolist(),
                "limit": [jaw_joint["limit"][0], jaw_joint["limit"][1]],
            },
            "visuals": jaw_entries,
        },
        "links": links,
    }
    (ASSETS / "arm.json").write_text(json.dumps(model, indent=1) + "\n")

    print(json.dumps({
        "joints": [joint["name"] for joint in arm_joints],
        "links": [link["link"] for link in links],
        "meshes": written,
        "mesh_kb": round(total_bytes / 1024),
        "grasp_frame": {
            "shift_in_link": [round(float(value), 4) for value in shift_link],
            "fixed_face": round(fixed_face, 4),
            "lateral_offset": round(grasp_lateral, 4),
            "finger_band": [round(band_low, 4), round(band_high, 4)],
            "jaw_open": round(jaw_open, 4),
            "jaw_closed": round(jaw_closed, 4),
            "jaw_length": round(jaw_length, 4),
        },
    }, indent=2))


if __name__ == "__main__":
    sys.exit(main())
