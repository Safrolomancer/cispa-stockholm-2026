"""The original CLI smoke scenarios, including optional CBLAS validation."""

import json
import os

import numpy as np
import pytest
from PIL import Image

from research import Configuration, DatasetManager
from tests.support import REPO, read_csv, read_json, run_python


def test_legacy_cli_smoke(tmp_path):
    root = tmp_path
    passed = 0

    def cli(*arguments, code=0, message=None):
        nonlocal passed
        result = run_python(
            root, REPO / "research.py", *arguments, code=code, message=message
        )
        passed += 1
        return result

    def read(path):
        return read_json(root / path)

    def rows(path):
        return read_csv(root / path)

    cli("--help")
    cli("self-test")
    cli("self-test", "--seed", 999)
    cli("privacy", "--count", 5, "--size", 24, "--seed", 123)
    cli("privacy", "--count", 5, "--size", 24, "--seed", 123, "--output", "replay")
    assert read("reports/privacy/privacy.json") == read("replay/privacy.json")
    assert len(rows("reports/privacy/images.csv")) == 5
    with Image.open(root / "reports/privacy/comparison.png") as comparison:
        comparison.verify()
    archive = root / "reports/privacy/paired-images.npz"
    assert json.loads(cli("validate-npz", archive)) == {
        "originals": [5, 24, 24, 3],
        "reconstructions": [5, 24, 24, 3],
    }
    cli("evaluate", "privacy", archive, "--size", 24)
    assert (
        read("reports/privacy-evaluation/privacy.json")["mse"]
        == read(
            "reports/privacy/privacy.json",
        )["mse"]
    )

    rgba = np.zeros((1, 16, 20, 4), dtype=np.uint8)
    rgba[..., :2], rgba[..., 3] = 128, 200
    np.savez(root / "rgba.npz", images=rgba)
    assert json.loads(cli("validate-npz", "rgba.npz")) == {"images": [1, 16, 20, 3]}
    cli("privacy", "--source", "rgba.npz", "--size", 8, "--output", "privacy-npz")
    assert (
        read("privacy-npz/privacy.json")["reference_diversity"]["mean_pairwise_rms"]
        is None
    )
    directory = root / "public-images"
    directory.mkdir()
    Image.fromarray(rgba[0]).save(directory / "sample.png")
    cli("privacy", "--source", directory, "--size", 8, "--output", "privacy-files")
    np.testing.assert_array_equal(
        DatasetManager.read_archive(root / "privacy-files/paired-images.npz")[
            "originals"
        ],
        DatasetManager.read_archive(root / "privacy-npz/paired-images.npz")[
            "originals"
        ],
    )

    cli("train-tracer", "--count", 8)
    demo = read("reports/tracer/tracer.json")
    assert demo["dataset"] == "synthetic textures" and demo["count"] == 16
    assert len(rows("reports/tracer/predictions.csv")) == 16
    for name in ("training", "external"):
        seed, count = (101, 6) if name == "training" else (202, 3)
        for sample, pixels, label in DatasetManager.demo_textures(
            count, Configuration(seed, 48)
        ):
            if label not in {"VAR-d16", "RAR-L", "Outlier"}:
                continue
            destination = root / name / label / (sample.rsplit("/", 1)[1] + ".png")
            destination.parent.mkdir(exist_ok=True, parents=True)
            Image.fromarray(np.rint(pixels * 255).astype(np.uint8)).save(destination)

    cli("train-tracer", "--dataset", "training", "--output", "local-tracer")
    local = read("local-tracer/tracer.json")
    assert local["training_count"] == 8 and local["calibration_count"] == 2
    assert (
        local["count"] == 8
        and local["checkpoint_training_dataset"] == "user-supplied labeled images"
    )
    checkpoint = root / "local-tracer/tracer.skops"
    cli("evaluate", "tracer", checkpoint, "external")
    external = read("reports/tracer-evaluation/tracer.json")
    assert external["count"] == 9
    assert np.asarray(external["confusion_matrix"]).sum() == 9
    cli("predict-tracer", checkpoint, "external")
    predictions = rows("reports/predictions.csv")
    evaluated = rows("reports/tracer-evaluation/predictions.csv")
    assert predictions == [
        {key: value for key, value in row.items() if key != "actual"}
        for row in evaluated
    ]
    cli("predict-tracer", checkpoint, "external/Outlier/000.png", "--output", "one.csv")
    assert len(rows("one.csv")) == 1

    cli("chimera", "--sizes", 16, 64, "--repeats", 3)
    numerical = read("reports/chimera/chimera.json")
    assert {"float32", "float64"} == {m["dtype"] for m in numerical["measurements"]}
    cli(
        "report",
        "reports/privacy/privacy.json",
        "reports/tracer/tracer.json",
        "reports/chimera/chimera.json",
    )
    assert [r["task"] for r in read("reports/combined.json")["reports"]] == [
        "privacy",
        "tracer",
        "chimera",
    ]

    np.savez(root / "invalid.npz", images=np.array([[[np.nan]]]))
    cli("validate-npz", "invalid.npz", code=1, message="must be finite")
    np.savez(
        root / "mismatch.npz",
        originals=np.zeros((1, 8, 8)),
        reconstructions=np.zeros((2, 8, 8)),
    )
    cli("evaluate", "privacy", "mismatch.npz", code=1, message="matching counts")
    with (root / "wrong-format.npz").open("wb") as stream:
        np.save(stream, np.zeros((1, 8, 8)))
    cli("validate-npz", "wrong-format.npz", code=1, message="ZIP-based")
    np.savez(root / "objects.npz", images=np.array(["no"], dtype=object))
    cli("validate-npz", "objects.npz", code=1, message="allow_pickle=False")
    cli("evaluate", "privacy", "rgba.npz", code=1, message="requires a paired")
    cli("privacy", "--size", 4, code=2, message="Expected an integer")
    cli("train-tracer", "--dataset", "external", code=1, message="at least four")
    cli("predict-tracer", "rgba.npz", "external", code=1, message="checkpoint")
    cli("chimera", "--blis-library", "missing.dylib", code=1, message="missing.dylib")
    cli(
        "report", "reports/combined.json", code=1, message="Unsupported research report"
    )

    assert passed == 27


def test_legacy_explicit_blas_smoke(tmp_path):
    openblas = os.environ.get("CISPA_OPENBLAS_LIBRARY")
    blis = os.environ.get("CISPA_BLIS_LIBRARY")
    if not (openblas and blis):
        pytest.skip(
            "Set CISPA_OPENBLAS_LIBRARY and CISPA_BLIS_LIBRARY to run the explicit CBLAS check"
        )
    run_python(
        tmp_path,
        REPO / "research.py",
        "chimera",
        "--sizes",
        16,
        96,
        256,
        "--repeats",
        3,
        "--openblas-library",
        openblas,
        "--blis-library",
        blis,
        "--output",
        "all-blas",
    )
    explicit = read_json(tmp_path / "all-blas/chimera.json")
    assert not explicit["missing_optional_backends"]
    assert {"numpy", "openblas", "blis"} == {
        m["backend"] for m in explicit["measurements"]
    }
    assert len(read_csv(tmp_path / "all-blas/chimera.csv")) == 18
    assert len(read_csv(tmp_path / "all-blas/agreement.csv")) == 45
    assert all(
        0 <= m["relative_frobenius_error"] < 1e-5 for m in explicit["measurements"]
    )
    assert all(m["time_median_seconds"] > 0 for m in explicit["measurements"])
