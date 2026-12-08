"""One controller at a time for the arm.

Two scripts drive the same robot through different brains — the manual viewer and the
policy pilot. They cannot share it, so the first one to start writes its pid here and
the second refuses with a message naming the process that holds it. A stale file (a
script that was killed) is taken over rather than left to block the arm forever.
"""

from __future__ import annotations

import atexit
import os
from pathlib import Path

LOCK = Path(os.environ.get("ARM_LAB_LOCK", "/tmp/arm_lab_control.pid"))


class ArmBusy(RuntimeError):
    pass


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def claim(name: str) -> None:
    if LOCK.exists():
        try:
            holder = int(LOCK.read_text().split()[0])
        except (ValueError, IndexError):
            holder = -1
        if holder > 0 and _alive(holder):
            other = LOCK.read_text().strip()
            raise ArmBusy(
                f"the arm is already driven by {other}. Stop it first: only one controller at a time."
            )
    LOCK.write_text(f"{os.getpid()} {name}")
    atexit.register(release)


def release() -> None:
    try:
        if LOCK.exists() and int(LOCK.read_text().split()[0]) == os.getpid():
            LOCK.unlink()
    except (ValueError, IndexError, FileNotFoundError):
        pass
