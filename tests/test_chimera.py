from itertools import combinations

import numpy as np
import pytest

from task3_chimera.benchmark import NumericalBenchmark
from tests.support import read_csv, read_json, run_python

CLI = ("-m", "task3_chimera.main")


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_numpy_matmul(dtype):
    left = np.array([[1.0, -2.0], [3.0, 4.0]], dtype=dtype)
    right = np.array([[6.0, 5.0], [-4.0, 2.0]], dtype=dtype)
    output = np.empty_like(left)
    NumericalBenchmark.numpy_matmul(left, right, output)
    np.testing.assert_array_equal(output, [[14, 1], [2, 23]])
    np.testing.assert_array_equal(left, [[1, -2], [3, 4]])
    np.testing.assert_array_equal(right, [[6, 5], [-4, 2]])


def test_seeded_numerical_results_and_missing_backends(tmp_path, monkeypatch):
    monkeypatch.setattr("task3_chimera.benchmark.find_library", lambda _name: None)
    outputs = [tmp_path / name for name in ("run", "replay")]
    for output in outputs:
        NumericalBenchmark.run(214, [8, 16], 2, output)
    first, second = [read_json(output / "chimera.json") for output in outputs]
    assert first["missing_optional_backends"] == ["openblas", "blis"]
    assert first["repeats"] == 2

    for report in (first, second):
        for row in report["measurements"]:
            assert (
                0
                < row["time_min_seconds"]
                <= row["time_median_seconds"]
                <= row["time_max_seconds"]
            )
            assert 0 <= row["relative_frobenius_error"] < 1e-5
            assert row["epsilon"] == np.finfo(row["dtype"]).eps
            if row["dtype"] == "float64":
                assert row["mean_abs_error"] == row["max_abs_error"] == 0
                assert row["agreement_with_numpy_float64"] == 1
        report["measurements"] = [
            {key: value for key, value in row.items() if not key.startswith("time_")}
            for row in report["measurements"]
        ]
    assert len(first["measurements"]) == 4
    assert first == second


def test_independent_cli_writes_all_comparisons(tmp_path):
    assert "demo" in run_python(tmp_path, *CLI, "--help")
    run_python(tmp_path, *CLI)
    report_dir = tmp_path / "reports" / "chimera"
    report = read_json(report_dir / "chimera.json")
    assert report["seed"] == 18
    assert report["machine"] and report["system"]
    assert isinstance(report["numpy_build_blas"], dict)
    assert isinstance(report["loaded_blas_runtimes"], list)
    expected_backends = {"numpy", "openblas", "blis"} - set(
        report["missing_optional_backends"]
    )
    runs = {
        (name, dtype) for name in expected_backends for dtype in ("float32", "float64")
    }
    assert {
        (row["size"], row["backend"], row["dtype"]) for row in report["measurements"]
    } == {(size, *run) for size in (64, 256) for run in runs}
    expected_pairs = {frozenset(pair) for pair in combinations(runs, 2)}
    for size in (64, 256):
        measured = [
            row for row in report["prediction_agreement"] if row["size"] == size
        ]
        assert {
            frozenset(
                (
                    (row["first_backend"], row["first_dtype"]),
                    (row["second_backend"], row["second_dtype"]),
                )
            )
            for row in measured
        } == expected_pairs
        assert all(0 <= row["agreement"] <= 1 for row in measured)

    for filename, key in (
        ("chimera.csv", "measurements"),
        ("agreement.csv", "prediction_agreement"),
    ):
        assert read_csv(report_dir / filename) == [
            {field: str(value) for field, value in row.items()} for row in report[key]
        ]


@pytest.mark.parametrize("flag", ["--sizes", "--repeats"])
def test_invalid_benchmark_bounds(tmp_path, flag):
    run_python(tmp_path, *CLI, "demo", flag, 0, code=2, message="Expected an integer")


def test_invalid_library_path(tmp_path):
    run_python(
        tmp_path,
        *CLI,
        "demo",
        "--openblas-library",
        "missing",
        code=1,
        message="missing",
    )
    assert not (tmp_path / "reports").exists()
