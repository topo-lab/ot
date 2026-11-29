"""THIRD_PARTY_LICENSES.md is the output of scripts/notices.py for the current lock file."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "notices.py"


@pytest.mark.skipif(shutil.which("cargo") is None or not SCRIPT.exists(), reason="needs cargo and the repository")
def test_notices_are_up_to_date():
    done = subprocess.run([sys.executable, str(SCRIPT), "--check"], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
