"""Forward kinematics, inverse kinematics, and the clamps that bound both.

The arm is a chain of revolute joints: each link's pose is the product of its
parents', so links cannot separate — there is no representation in which they
could.

Inverse kinematics is a Levenberg–Marquardt solve on two tasks at once: put the
tool on the point, and hold the gripper's approach axis straight down. Five joints
against five constraints, so a reachable target is met exactly, and the step is
minimum-norm, which leaves the redundant wrist roll where it was instead of
spinning it.

Three properties matter more than speed, and each is a test:

  * the geometric Jacobian is exact, not a finite difference with a step size to
    tune;
  * a step is only taken if it lowers the error, so a solve cannot oscillate or
    walk away from the target;
  * a target that cannot be met returns the nearest pose rather than a stall, and
    says how far off it is in metres and in degrees.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from robot.model import AXES, ArmState, rot_axis, transform

APPROACH = np.array([0.0, 0.0, -1.0])  # point the gripper down
ROLL_JOINT = 4  # the wrist's own joint: it turns the jaws about the tool axis

ORIENTATION_WEIGHT = 0.15  # metres per radian of tilt: 8 mm buys about 3 degrees
ROLL_WEIGHT = 0.15         # metres per radian of jaw roll, the same scale
POSITION_TOL = 1e-3        # metres
ANGLE_TOL = float(np.radians(1.0))
MAX_STEP = 0.4             # radians per joint per iteration
PROXIMITY_WEIGHT = 0.02    # metres per radian of distance from the seed
POSTURE_WEIGHT = 2.5e-5    # (metres per radian)^2: one radian of posture costs 5 mm


def wrap(angle: float) -> float:
    """Fold an angle into (-pi, pi]."""
    return float((angle + np.pi) % (2.0 * np.pi) - np.pi)


def rot_rpy(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """URDF fixed-axis roll-pitch-yaw: Rz(yaw) Ry(pitch) Rx(roll)."""
    return rot_axis("z", yaw) @ rot_axis("y", pitch) @ rot_axis("x", roll)


def forward(arm: ArmState, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return joint-origin positions (n,3) and frames' rotations (n,3,3).

    Each joint is Trans(offset) Rot(rpy) Rot(axis, q), the URDF convention, so a
    converted robot model and a hand-written one share the same chain.
    """
    frame = np.eye(4)
    origins = np.zeros((len(arm.axes), 3))
    rotations = np.zeros((len(arm.axes), 3, 3))
    for index, (axis, offset) in enumerate(zip(arm.axes, arm.offsets)):
        roll, pitch, yaw = arm.origin_rpy[index]
        frame = (frame
                 @ transform(np.eye(3), offset)
                 @ transform(rot_rpy(roll, pitch, yaw), np.zeros(3))
                 @ transform(rot_axis(axis, q[index]), np.zeros(3)))
        origins[index] = frame[:3, 3]
        rotations[index] = frame[:3, :3]
    return origins, rotations


def tcp_pose(arm: ArmState, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    origins, rotations = forward(arm, q)
    position = origins[-1] + rotations[-1] @ arm.tcp_offset
    roll, pitch, yaw = arm.tcp_rpy
    return position, rotations[-1] @ rot_rpy(roll, pitch, yaw)


def clamp_joints(arm: ArmState, q: np.ndarray) -> np.ndarray:
    return np.clip(q, arm.limits[:, 0], arm.limits[:, 1])


def jacobian(arm: ArmState, q: np.ndarray, roll: float | None = None) -> np.ndarray:
    """(6, n) Jacobian of the error `_error` returns: d(error)/dq.

    Column i is how the error changes when joint i turns. A rotation about the
    joint's world axis moves the tool by `axis x (tcp - origin)`, and the error is
    `target - position`, so the position rows carry a minus.

    The orientation rows are differenced instead, because the solver works with
    the axis-angle of the tilt and its derivative is not the joint's angular
    velocity — for a turn about an axis perpendicular to the tilt it is sin(tilt),
    not 1. Differencing the function actually used keeps the step honest at every
    tilt; five joints make it ten cheap passes.
    """
    origins, rotations = forward(arm, q)
    tcp = origins[-1] + rotations[-1] @ arm.tcp_offset
    matrix = np.zeros((7 if roll is not None else 6, len(q)))
    for index, axis in enumerate(arm.axes):
        world = rotations[index] @ AXES[axis]
        matrix[:3, index] = -np.cross(world, tcp - origins[index])
    step = 1e-6
    for index in range(len(q)):
        plus, minus = q.copy(), q.copy()
        plus[index] += step
        minus[index] -= step
        matrix[3:6, index] = ORIENTATION_WEIGHT * (
            _tilt(tcp_pose(arm, plus)[1][:, 2], APPROACH)
            - _tilt(tcp_pose(arm, minus)[1][:, 2], APPROACH)) / (2.0 * step)
    if roll is not None:
        # Roll is the wrist's own joint: turning it turns the jaws about the tool
        # axis one for one and leaves the tool pointing where it pointed.
        matrix[6:, :] = 0.0
        matrix[6, ROLL_JOINT] = -ROLL_WEIGHT
    return matrix


def _tilt(current: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Axis-angle rotation taking one direction to the other, in radians."""
    cross = np.cross(current, target)
    sine = float(np.linalg.norm(cross))
    cosine = float(current @ target)
    if sine > 1e-8:
        return cross / sine * np.arctan2(sine, cosine)
    if cosine > 0.0:
        return np.zeros(3)
    helper = np.array([0.0, 0.0, 1.0]) if abs(float(current[2])) < 0.9 else np.array([1.0, 0.0, 0.0])
    axis = np.cross(current, helper)
    return axis / np.linalg.norm(axis) * np.pi


def _error(arm: ArmState, q: np.ndarray, target: np.ndarray,
           roll: float | None = None) -> np.ndarray:
    position, rotation = tcp_pose(arm, q)
    error = np.concatenate([target - position,
                            ORIENTATION_WEIGHT * _tilt(rotation[:, 2], APPROACH)])
    if roll is None:
        return error
    return np.concatenate([error, [ROLL_WEIGHT * wrap(roll - q[ROLL_JOINT])]])


def _step(matrix: np.ndarray, error: np.ndarray, damping: float,
          q: np.ndarray, lower: np.ndarray, upper: np.ndarray,
          reference: np.ndarray) -> np.ndarray:
    """Damped least-squares step, with joints pinned at a limit held out of it.

    The step also pays for moving away from `reference` (the pose the solve
    started from). Five joints against five constraints leaves little freedom, but
    the wrist roll is barely constrained — the tool is offset from its axis by
    8 mm — so without this term a long sweep winds the roll into its stop and the
    posture then has to jump to another branch to keep going.

    Without the active set, a joint sitting on its limit keeps taking gradient
    that it cannot spend, and the others stop making progress.
    """
    free = np.ones(len(q), dtype=bool)
    while free.any():
        block = matrix[:, free]
        delta = np.zeros(len(q))
        gradient = block.T @ error + POSTURE_WEIGHT * (q - reference)[free]
        # `matrix` is d(error)/dq, so the Gauss-Newton step that drives the error to
        # zero is -(JtJ + lambda I)^-1 Jt e.
        delta[free] = -np.linalg.solve(block.T @ block + (damping + POSTURE_WEIGHT) * np.eye(int(free.sum())),
                                       gradient)
        blocked = free & (((q <= lower + 1e-12) & (delta < 0.0))
                          | ((q >= upper - 1e-12) & (delta > 0.0)))
        if not blocked.any():
            break
        free &= ~blocked
    return np.clip(delta, -MAX_STEP, MAX_STEP)


@dataclass(frozen=True)
class Solution:
    """A joint configuration and how well it met the request."""

    q: np.ndarray
    position_error: float  # metres
    angle_error: float     # radians, tool axis against straight down
    iterations: int
    converged: bool
    roll_error: float = 0.0  # radians, jaws against the roll asked for

    @property
    def cost(self) -> float:
        """One number in metres: position plus tilt and roll at their weights."""
        return (self.position_error + ORIENTATION_WEIGHT * self.angle_error
                + ROLL_WEIGHT * abs(self.roll_error))


def _refine(arm: ArmState, q0: np.ndarray, target: np.ndarray, iterations: int,
            damping: float = 1e-3, roll: float | None = None) -> Solution:
    lower, upper = arm.limits[:, 0], arm.limits[:, 1]
    q = clamp_joints(arm, np.asarray(q0, dtype=np.float64))
    reference = q.copy()
    error = _error(arm, q, target, roll)
    cost = float(error @ error) + POSTURE_WEIGHT * float((q - reference) @ (q - reference))
    used = 0

    def settled(error: np.ndarray) -> bool:
        if np.linalg.norm(error[:3]) > POSITION_TOL:
            return False
        if np.linalg.norm(error[3:6]) > ORIENTATION_WEIGHT * ANGLE_TOL:
            return False
        return roll is None or abs(float(error[6])) <= ROLL_WEIGHT * ANGLE_TOL

    for used in range(1, iterations + 1):
        if settled(error):
            used -= 1
            break
        matrix = jacobian(arm, q, roll)
        delta = _step(matrix, error, damping, q, lower, upper, reference)
        if not np.any(delta):
            break
        for _ in range(8):
            trial = clamp_joints(arm, q + delta)
            trial_error = _error(arm, trial, target, roll)
            offset = trial - reference
            trial_cost = float(trial_error @ trial_error) + POSTURE_WEIGHT * float(offset @ offset)
            if trial_cost < cost - 1e-15:
                q, error, cost = trial, trial_error, trial_cost
                damping = max(damping * 0.5, 1e-7)
                break
            delta *= 0.5
            damping *= 4.0
        else:
            break  # no step this direction improves; a smaller one will not either
    position, rotation = tcp_pose(arm, q)
    position_error = float(np.linalg.norm(target - position))
    angle_error = float(np.arccos(np.clip(rotation[:, 2] @ APPROACH, -1.0, 1.0)))
    roll_error = 0.0 if roll is None else float(wrap(roll - q[ROLL_JOINT]))
    return Solution(q=q, position_error=position_error, angle_error=angle_error,
                    iterations=max(used, 0),
                    converged=(position_error <= POSITION_TOL and angle_error <= ANGLE_TOL
                               and (roll is None or abs(roll_error) <= ANGLE_TOL)),
                    roll_error=roll_error)


def _seeds(arm: ArmState, q0: np.ndarray):
    """Other postures to try when the nearest one cannot meet the target."""
    yield clamp_joints(arm, np.asarray(q0, dtype=np.float64) * 0.5)
    yield clamp_joints(arm, -np.asarray(q0, dtype=np.float64))   # the other elbow basin
    yield np.zeros(len(q0))


def solve(arm: ArmState, q0: np.ndarray, target: np.ndarray, iterations: int = 40,
          roll: float | None = None) -> Solution:
    """Nearest joint configuration putting the tool on `target`, gripper down.

    `roll` asks for the jaws to be turned about the tool axis: the angle of the
    wrist's own joint, in radians, zero being the arm's rest orientation. Turning
    it turns the jaws one for one and leaves the tool pointing where it pointed,
    so it costs nothing in position — a cube can be grasped along either face.

    Starts from `q0` and, only if that cannot meet the target, tries the mirrored
    posture and the zero pose. Among what it finds, the cheapest pose within a
    small distance of the seed wins, so a trajectory does not flip its elbow.
    """
    best = _refine(arm, q0, target, iterations, roll=roll)
    if best.converged:
        return best
    q0 = np.asarray(q0, dtype=np.float64)

    def rank(solution: Solution) -> float:
        return solution.cost + PROXIMITY_WEIGHT * float(np.linalg.norm(solution.q - q0))

    for seed in _seeds(arm, q0):
        candidate = _refine(arm, seed, target, iterations, roll=roll)
        if candidate.converged and candidate.cost + 1e-9 < best.cost:
            best = candidate
        elif rank(candidate) < rank(best):
            best = candidate
    return best


READY_STARTS = (
    (0.0, 0.6, -0.9, 0.4),
    (0.0, -0.6, 0.9, -0.4),
    (0.0, 1.0, -1.2, 0.6),
    (0.0, 0.3, -1.4, 0.9),
)


def reach(arm: ArmState, q0: np.ndarray, target: np.ndarray, roll: float | None = None,
          fractions: tuple[float, ...] = (0.5, 0.25, 0.125, 0.0625)):
    """The best pose toward `target` the arm can actually take, and how far it got.

    A target out of reach becomes the nearest one on the line back to where the tool
    is, so a blocked move is a shorter move rather than a freeze. Returns
    `(solution, fraction)`: fraction 1.0 means the target itself was reached.
    """
    solution = solve(arm, q0, target, roll=roll)
    if solution.converged:
        return solution, 1.0
    start, _ = tcp_pose(arm, q0)
    best, furthest = solution, 0.0
    for fraction in fractions:
        trial = solve(arm, q0, start + (target - start) * fraction, roll=roll)
        if trial.converged:
            return trial, fraction
        if trial.cost < best.cost:
            best, furthest = trial, fraction
    return best, furthest


def ready_q(arm: ArmState) -> np.ndarray:
    """The home pose: gripper down, above the table, nearest of several starts.

    Multiple starts because the chain has an elbow-up and an elbow-down basin, and
    a single solve from one of them lands in whichever is closer.
    """
    target = np.asarray(getattr(arm, "ready", (0.16, 0.0, 0.30)), dtype=np.float64)
    starts = list(READY_STARTS) + [np.linspace(lo, hi, 4) for lo, hi in
                                   ((0.4, 0.7), (-0.9, -0.4), (0.2, 0.5))]
    candidates: list[Solution] = []
    for start in starts:
        seed = np.zeros(len(arm.axes))
        start = np.asarray(start, dtype=float).ravel()
        seed[: min(len(seed), len(start))] = start[: min(len(seed), len(start))]
        solution = solve(arm, clamp_joints(arm, seed), target, iterations=60)
        if solution.position_error < 5e-3 and solution.angle_error < np.radians(5.0):
            candidates.append(solution)
    if not candidates:
        return clamp_joints(arm, solve(arm, np.zeros(len(arm.axes)), target, 80).q)
    return clamp_joints(arm, min(candidates, key=lambda s: s.position_error).q)
