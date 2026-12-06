"""The policy and the robot must not know that a simulator exists.

`vla/` is the model side and `robot/` is the arm; both have to run on a real machine and
inside the judged offline eval, where MuJoCo is not installed. The simulator is allowed
to depend on them — it is one implementation of an arm — never the other way round.

This is a test rather than a convention because the rule is invisible in review: one
`from mj.scene import ...` for a convenient camera matrix would tie the policy to the
simulator and nothing would fail until the eval ran somewhere without it.
"""

from __future__ import annotations

import ast
from pathlib import Path

FORBIDDEN = {"mj", "sim", "mujoco"}
ROOT = Path(__file__).resolve().parent.parent


def _imported_names(path: Path) -> set[str]:
    tree = ast.parse(path.read_text())
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module.split(".")[0])
    return names


def test_neither_the_policy_nor_the_robot_imports_the_simulator():
    offenders = []
    for folder in ("vla", "robot"):
        for path in sorted((ROOT / folder).glob("*.py")):
            bad = _imported_names(path) & FORBIDDEN
            if bad:
                offenders.append(f"{path.relative_to(ROOT)} imports {sorted(bad)}")
    assert not offenders, "; ".join(offenders)


def test_the_policy_side_can_be_imported_without_touching_mujoco():
    """A fresh interpreter, the policy modules only, and no MuJoCo in sight."""
    import subprocess
    import sys

    code = (
        "import sys; sys.path.insert(0, %r)\n"
        "import vla.schema, vla.parse, vla.prompt, robot.frame, robot.control, robot.kinematics\n"
        "banned = [name for name in sys.modules if name.split('.')[0] in {'mujoco', 'mj', 'sim'}]\n"
        "print('loaded:', banned)\n"
        "raise SystemExit(1 if banned else 0)\n" % str(ROOT)
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
