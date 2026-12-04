"""Helpers for running commands and inspecting their artifacts."""

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def run_python(cwd, *arguments, code=0, message=None):
    result = subprocess.run(
        [sys.executable, *map(str, arguments)],
        cwd=cwd,
        env={**os.environ, "PYTHONPATH": str(REPO)},
        text=True,
        capture_output=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == code, (arguments, result.returncode, result.stderr)
    if message:
        assert message in result.stderr, (arguments, result.stderr)
    return result.stdout


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))
