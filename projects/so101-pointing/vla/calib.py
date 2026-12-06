"""A camera learned from clicks: the projection matrix, the ray behind a pixel.

The model never sees the camera. It sees a picture and says where the fingertip is; the
arm knows where the fingertip is in 3D, because forward kinematics does not lie. Six or
more such pairs fix a 3×4 projection matrix (DLT), and once that exists a pixel becomes a
ray in the arm's own frame — no intrinsics, no mount, no tape measure.

    P: X_world (4-vector, homogeneous) -> pixel (u, v, w)

The matrix is solved with normalised coordinates, because the raw system is badly
conditioned when the points are a few centimetres from the origin, and robustly, because
some of the clicks are wrong and a wrong click is not a small error: it pulls the fit.
"""

from __future__ import annotations

import numpy as np


def _normalise(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Hartley normalisation: centre on the centroid, scale to a mean radius of √k."""
    points = np.asarray(points, dtype=float)
    centroid = points.mean(axis=0)
    shifted = points - centroid
    mean = float(np.mean(np.linalg.norm(shifted, axis=1))) or 1.0
    scale = np.sqrt(points.shape[1]) / mean
    matrix = np.eye(points.shape[1] + 1)
    matrix[:-1, :-1] *= scale
    matrix[:-1, -1] = -scale * centroid
    return matrix, shifted * scale


def dlt(points_3d: np.ndarray, pixels: np.ndarray) -> np.ndarray:
    """The 3×4 projection matrix that best maps 3D points to their clicked pixels."""
    world = np.asarray(points_3d, dtype=float)
    seen = np.asarray(pixels, dtype=float)
    if len(world) < 6:
        raise ValueError("six points is the minimum for a 3x4 projection matrix")
    t3, world_h = _normalise(np.hstack([world, np.ones((len(world), 1))])[:, :3])
    t2, seen_h = _normalise(seen)

    rows = []
    for (x, y, z), (u, v) in zip(world_h, seen_h):
        rows.append([x, y, z, 1.0, 0, 0, 0, 0, -u * x, -u * y, -u * z, -u])
        rows.append([0, 0, 0, 0, x, y, z, 1.0, -v * x, -v * y, -v * z, -v])
    matrix = np.asarray(rows, dtype=float)
    _, _, vectors = np.linalg.svd(matrix)
    normalised = vectors[-1].reshape(3, 4)
    projection = np.linalg.inv(t2) @ normalised @ t3
    if abs(projection[2, 3]) > 1e-12:
        projection /= projection[2, 3]
    return projection / np.linalg.norm(projection)


def project(projection: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Pixels for 3D points; the world frame is the arm's, as forward kinematics gives it."""
    points = np.atleast_2d(np.asarray(points, dtype=float))
    homogeneous = np.hstack([points, np.ones((len(points), 1))])
    seen = homogeneous @ np.asarray(projection, dtype=float).T
    with np.errstate(divide="ignore", invalid="ignore"):
        return seen[:, :2] / seen[:, 2:3]


def errors(projection: np.ndarray, points_3d: np.ndarray, pixels: np.ndarray) -> np.ndarray:
    """Distance in pixels between each click and the reprojection of its 3D point."""
    seen = project(projection, points_3d)
    return np.linalg.norm(seen - np.asarray(pixels, dtype=float), axis=1)


def solve(points_3d: np.ndarray, pixels: np.ndarray, threshold: float = 4.0,
          iterations: int = 400, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """(projection, inlier mask) with RANSAC, refitted on the inliers.

    A mis-clicked fingertip is tens of pixels away, not a few, and least squares would let
    it drag the whole matrix. Six points and a threshold: that is all a projection matrix
    needs to be defended against a bad click.
    """
    world = np.asarray(points_3d, dtype=float)
    seen = np.asarray(pixels, dtype=float)
    if len(world) < 6:
        raise ValueError("six points is the minimum")
    rng = np.random.default_rng(seed)
    best: tuple[int, float, np.ndarray | None, np.ndarray | None] = (0, np.inf, None, None)
    for _ in range(iterations):
        pick = rng.choice(len(world), size=6, replace=False)
        try:
            candidate = dlt(world[pick], seen[pick])
        except np.linalg.LinAlgError:
            continue
        residual = errors(candidate, world, seen)
        inliers = residual < threshold
        count = int(inliers.sum())
        if count < 6:
            continue
        score = float(np.median(residual[inliers]))
        if best[2] is None or count > best[0] or (count == best[0] and score < best[1]):
            best = (count, score, candidate, inliers)
    if best[2] is None:
        # every sample was degenerate: fall back to all the points and say so by mask
        return dlt(world, seen), np.ones(len(world), dtype=bool)
    mask = best[3]
    return dlt(world[mask], seen[mask]), mask


def centre(projection: np.ndarray) -> np.ndarray:
    """Where the camera is, in the world frame: C = -M⁻¹ p₄."""
    matrix = np.asarray(projection, dtype=float)[:, :3]
    offset = np.asarray(projection, dtype=float)[:, 3]
    return -np.linalg.solve(matrix, offset)


def ray(projection: np.ndarray, u: float, v: float) -> tuple[np.ndarray, np.ndarray]:
    """(camera centre, unit direction) of the ray through pixel (u, v), world frame.

    This is the whole point of the calibration: a model that can point gives a direction,
    and the only thing left unknown is how far along it to travel.
    """
    matrix = np.asarray(projection, dtype=float)[:, :3]
    offset = np.asarray(projection, dtype=float)[:, 3]
    origin = -np.linalg.solve(matrix, offset)
    direction = np.linalg.solve(matrix, np.array([u, v, 1.0]))
    return origin, direction / np.linalg.norm(direction)


def look_at(points: np.ndarray, projection: np.ndarray) -> np.ndarray:
    """Distance along each point's own ray, i.e. the λ a point would sit at."""
    origin = centre(projection)
    return np.linalg.norm(np.asarray(points, dtype=float) - origin, axis=1)
