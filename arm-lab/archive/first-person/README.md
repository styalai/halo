# First-person control, Dec 2026 — what it was and what it measured

The work here made the wrist camera the model's world: commands were defined in the
picture the hand sees (`move left` = left in that picture), the hand measured its own
camera mount, and steps were sized as a fraction of the frame instead of in millimetres.

It is preserved because the measurements are worth more than the design. The design was
set aside on Dec 4 in favour of one camera plus a depth model; nothing below is deleted
from the tree — only the viewer's use of it changed.

## What is in the tree, and what it does

| file | what it is |
|---|---|
| `robot/ego.py` | `EgoArm`: move / turn / grip expressed in the camera's frame, `CAMERA_IN_TOOL` |
| `robot/pixels.py` | movement from two frames: phase correlation, masked block matching, high-pass, scale from the frequency centroid |
| `robot/discover.py` | `Mount`: the arm nudges six ways, fits tool→pixel, and learns its own pixels-per-metre as it works |
| `vla/ego_text.py` | the command language and its parser, including `grasp`, `search`, `retreat` |
| `vla/aim.py` | where / height / size classes and the step controller that halves on reversal |
| `vla/actions.py` | the masked alphabet: 17 commands, built from the model's own tokens (still in use) |
| `tools/mount_grid.py` | the mount × scale experiment |
| `tools/try_act.py` | headless episodes with the real weights, one line per decision (still in use) |
| `tests/test_ego.py`, `test_pixels.py`, `test_discover.py`, `test_actions.py` | the tests |

## What it measured

**The wrist view is mostly the hand.** With a 6 mm nudge, 55% of the frame never changes on
the arm's own side mount, 65–73% on the on-axis mounts. The lens sits beside its own servo,
so the picture the model is asked to read is two-thirds its own body, with the table at
grazing incidence in a corner.

**The model never touched the cube.** Twenty decisions per episode, real weights:

| run | change | commands | distinct | mostly | closest |
|---|---|---|---|---|---|
| 1 | the prompt as it was | 31 | 4 | `roll_ccw` ×13, `pan_right` ×13 | 218 mm |
| 2 | prompt rewritten around `search` / `grasp` | 49 | 6 | `search` ×24, `move forward` ×14 | **78 mm** |
| 3 | `grip close` removed from the alphabet | 52 | 3 | `search` ×36 | 111 mm |
| 4 | the sweep alternates bands | 60 | 4 | `search` ×41 | 97 mm |

**The mask works, and it found the failure.** A command is picked from the token set, one
forward per token, 1.7 s per decision, no parse failures. The probabilities separated the
two behaviours: `roll_ccw` at 69–71% — a confident, repeated, useless action — against
`pan_*` at 20–30%, which was guessing. Mean confidence rose in the runs that did worst.

**The arm can measure its own mount, and the frame convention is easy to get wrong.** The
fit returns the direction that moves the *picture*; a command asks about the *hand*, which
moves the other way. Discovery reproduced a synthetic rolled camera to 1° only after that
was corrected (`robot/discover.py`, tests in `tests/test_discover.py`).

**A bench with no texture cannot be measured.** On flat paint the largest change between
two frames is the arm's shadow, which moves opposite to the hand — it inverts every
direction the arm reports. `assets/mj/so101_tabletop.xml` now carries a wood grain for that
reason; the board and the probe below both show why.

## What survived into the next design

The masked alphabet (`vla/actions.py`), the primitives (`grasp`, `search`, `retreat`), the
confidence per turn, the per-turn log, and `tools/try_act.py`. Those are about the
*interface*, not the frame, and they were validated on the real weights.

## What replaced it, and what replaced that

For a day: one camera (the wrist) plus a metric depth map beside it. Depth Pro 2 is sharp
on edges and structurally right on these renders, and its metres are about 4× too far —
0.82 m for a cube at 0.195 m — so it was only ever good for ordering. Both are now in
`archive/depth/` and out of the viewer.

The active viewer went back to the third-person camera in front of the bench — the framing
`styal/visual-basics` shows and the first closed loop used — with waypoint JSON from
`vla/prompt.py` and the before/after picture pair the touch dataset was recorded under.

## How to go back

Everything is one commit: `git log` in `arm-lab`. The viewer's ego path is the `ego` branch
of `_policy_loop` and the `/ego` handler in `tools/mj_play.py`; the tests still run.
