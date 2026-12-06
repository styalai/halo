"""A scripted pick and place: the teacher whose moves become the demonstrations.

No learning, no images — it is told where the cube and the box are and it writes the
waypoints a person would: get above the cube, come down onto it, close, lift, carry it
over the box, lower, let go, back away.

Every coordinate is the point *between the jaws*, not the tool centre; the executor
compensates for the opening when it solves the IK.

The heights came from a sweep rather than a guess: at 80% open the jaws hit the table
before they straddle a 30 mm cube, and grasping higher than 25 mm closes above it. At
65% open and a grasp point 10 mm above the table, six of six cubes lift.
"""

from __future__ import annotations

from vla.schema import Waypoint

APPROACH_Z = 0.07   # where the jaws travel between cubes
GRASP_Z = 0.01      # fingers either side of a cube lying on the table
PLACE_Z = 0.05      # just above the box rim, where the cube is let go
RETREAT_Z = 0.08
OPEN = 0.65         # jaws about 35 mm apart: room for a 30 mm cube, not the table's


def pick_and_place(cube: tuple[float, float, float], place: tuple[float, float, float],
                   roll: float) -> list[Waypoint]:
    """The moves that carry `cube` into the box at `place`, in graph coordinates."""
    x, y, _ = cube
    px, py, _ = place
    return [
        Waypoint(x=x, y=y, z=APPROACH_Z, grip=OPEN, roll=roll),
        Waypoint(x=x, y=y, z=GRASP_Z, grip=OPEN, roll=roll),
        Waypoint(x=x, y=y, z=GRASP_Z, grip=1.0, roll=roll),
        Waypoint(x=x, y=y, z=APPROACH_Z, grip=1.0, roll=roll),
        Waypoint(x=px, y=py, z=APPROACH_Z, grip=1.0, roll=roll),
        Waypoint(x=px, y=py, z=PLACE_Z, grip=1.0, roll=roll),
        Waypoint(x=px, y=py, z=PLACE_Z, grip=0.0, roll=roll),
        Waypoint(x=px, y=py, z=RETREAT_Z, grip=0.0, roll=roll),
    ]
