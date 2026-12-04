"""Report schemas, summary statistics and atomic artifact writers."""

from __future__ import annotations

import csv
import json
import platform
import tempfile
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np

PACKAGES = (
    "numpy",
    "scipy",
    "Pillow",
    "scikit-image",
    "scikit-learn",
    "skops",
    "threadpoolctl",
)
REPORT_SCHEMA = 1
Record = dict[str, object]


def summarize(values: Sequence[float] | np.ndarray) -> Record:
    return {
        "count": len(values),
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "median": float(np.median(values)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
    }


@contextmanager
def output_file(path: Path) -> Iterator[Path]:
    """Publish a complete artifact after its writer succeeds."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
        temporary = Path(directory) / path.name
        yield temporary
        temporary.replace(path)


class ReportGenerator:
    """Write and aggregate local experiment reports."""

    @staticmethod
    def json(path: Path, data: Record) -> None:
        with output_file(path) as temporary:
            temporary.write_text(
                json.dumps(data, indent=2, allow_nan=False) + "\n",
                encoding="utf-8",
            )

    @staticmethod
    def csv(path: Path, rows: list[Record]) -> None:
        with (
            output_file(path) as temporary,
            temporary.open(
                "w",
                encoding="utf-8",
                newline="",
            ) as stream,
        ):
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    @staticmethod
    def metadata(task: str, seed: int) -> Record:
        packages = {}
        for name in PACKAGES:
            try:
                packages[name] = version(name)
            except PackageNotFoundError:
                continue
        return {
            "schema": REPORT_SCHEMA,
            "task": task,
            "seed": seed,
            "python": platform.python_version(),
            "packages": packages,
        }

    @classmethod
    def combine(cls, inputs: Sequence[Path], output: Path) -> None:
        reports = []
        for path in inputs:
            report = json.loads(path.read_text(encoding="utf-8"))
            if (
                not isinstance(report, dict)
                or report.get("schema") != REPORT_SCHEMA
                or report.get("task") not in ("privacy", "tracer", "chimera")
            ):
                raise ValueError(f"Unsupported research report: {path}")
            reports.append(report)
        cls.json(output, {"schema": REPORT_SCHEMA, "reports": reports})
