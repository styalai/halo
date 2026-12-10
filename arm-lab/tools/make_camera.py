"""Write a clean camera from the simulator's own fingertip truth.

The saved camera was calibrated by hand and misses by 4.12 px, which is 25-30 mm on the
bench at the cube positions. This runs the same fit as the lab's 12-click flow, but with
the true fingertip as the click, so the bench and the demo start from a camera that is
only as wrong as the model's own pointing.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from tools.calib_lab import Lab

lab = Lab(seed=2, persist=False)
for pose in lab.poses:
    lab.place(np.asarray(pose, dtype=float), 1.0)
    tip = lab.tip(1.0, np.asarray(pose, dtype=float))
    pixel = lab.scene.project(np.array([tip]), name="front", size=640)[0]
    lab.clicks.append((int(round(pixel[0])), int(round(pixel[1]))))
    lab.truth.append(np.asarray(tip, dtype=float))
lab.solve()
print(f"fit {lab.fit_error:.2f} px, held {lab.held_error:.2f} px, "
      f"centre {1000 * lab.centre_error:.0f} mm")
lab.save()
