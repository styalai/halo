"""The frame the model speaks: the arm's own, laid out like graph paper.

Origin at the base, x to the arm's right, y away across the table, z up, in metres.
Standing behind the arm facing the table with z up, your right hand points along
world -y, which is why x is -y and not +y.

It is fixed on purpose. It used to be derived from the camera so the keys matched the
picture; the same point of the table then got a different pair of numbers every time the
view moved, which is fine for a viewer and fatal for a dataset.
"""

from __future__ import annotations

import numpy as np

RIGHT = np.array([0.0, -1.0, 0.0])     # +x
FORWARD = np.array([1.0, 0.0, 0.0])    # +y
UP = np.array([0.0, 0.0, 1.0])         # +z


def axes() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return RIGHT, FORWARD, UP


def to_graph(point: np.ndarray) -> tuple[float, float, float]:
    """A world point in the arm's graph coordinates."""
    point = np.asarray(point)
    return float(point @ RIGHT), float(point @ FORWARD), float(point[2])


def from_graph(x: float, y: float, z: float) -> np.ndarray:
    """A graph coordinate back in the world the arms and the camera live in."""
    return RIGHT * float(x) + FORWARD * float(y) + UP * float(z)
