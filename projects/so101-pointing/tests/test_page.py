from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from tools.mj_play import PAGE


def test_the_served_page_script_parses():
    """`PAGE` is a Python string as well as JavaScript, and the two escape rules differ.

    A `\\n` written once in the source is a newline by the time Python is done with
    it, which ends a single-quoted JavaScript string and kills the whole script —
    the page then shows a blank view and never asks for a frame, looking exactly
    like a broken renderer. Check the text the browser receives, not the source.
    """
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    script = PAGE.split("<script>", 1)[1].split("</script>", 1)[0]
    path = Path("/tmp") / "arm_lab_page_check.js"
    path.write_text(script)
    result = subprocess.run([node, "--check", str(path)], capture_output=True, text=True)
    path.unlink(missing_ok=True)
    assert result.returncode == 0, result.stderr


def test_the_page_carries_no_stray_escapes():
    """Every quote-delimited JavaScript string must open and close on one line."""
    script = PAGE.split("<script>", 1)[1].split("</script>", 1)[0]
    for number, line in enumerate(script.splitlines(), start=1):
        for quote in ("'", '"'):
            assert line.count(quote) % 2 == 0, f"line {number} has an unclosed {quote}: {line}"
