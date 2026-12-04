import json

import numpy as np
import pytest
from PIL import Image

from common.images import Configuration, ImagePreprocessor
from task1_data_reconstruction.benchmark import (
    PrivacyBenchmark,
    read_archive,
    synthetic_images,
)
from tests.support import read_csv, read_json, run_python

CLI = ("-m", "task1_data_reconstruction.main")


def test_synthetic_images_are_seeded():
    config = Configuration(123, 24)
    images = synthetic_images(4, config)
    assert images.shape == (4, 24, 24, 3)
    assert images.dtype == np.float32
    assert 0 <= images.min() < images.max() <= 1
    np.testing.assert_array_equal(images, synthetic_images(4, config))
    assert not np.array_equal(images, synthetic_images(4, Configuration(124, 24)))


def test_image_normalization():
    grayscale = np.array([[0, 255]], dtype=np.uint8)
    np.testing.assert_array_equal(
        ImagePreprocessor.normalize(grayscale), [[[0, 0, 0], [1, 1, 1]]]
    )
    rgba = np.array([[[1, 0.5, 0.25, 0.5]]], dtype=np.float32)
    np.testing.assert_array_equal(
        ImagePreprocessor.normalize(rgba), [[[0.5, 0.25, 0.125]]]
    )


@pytest.mark.parametrize(
    ("image", "message"),
    [
        (np.empty((0, 8, 3)), "Expected an HW or HWC"),
        (np.zeros((4, 4, 2)), "Expected an HW or HWC"),
        (np.zeros((8, 8), dtype=np.int16), "Expected uint8"),
        (np.full((8, 8), np.inf), "must be finite"),
        (np.full((8, 8), 1.01), "must be finite"),
    ],
)
def test_invalid_image_pixels(image, message):
    with pytest.raises(ValueError, match=message):
        ImagePreprocessor.normalize(image)


@pytest.mark.parametrize(
    ("arrays", "message"),
    [
        ({"unexpected": np.zeros((1, 8, 8))}, "must contain images"),
        ({"images": np.empty((0, 8, 8))}, "must be nonempty"),
        (
            {"originals": np.zeros((1, 8, 8)), "reconstructions": np.zeros((1, 8, 9))},
            "matching counts, heights and widths",
        ),
    ],
)
def test_invalid_archives(tmp_path, arrays, message):
    archive = tmp_path / "input.npz"
    np.savez(archive, **arrays)
    with pytest.raises(ValueError, match=message):
        read_archive(archive)


def test_identity_and_constant_error_metrics(tmp_path):
    config = Configuration(18, 8)
    originals = np.zeros((2, 8, 8, 3), dtype=np.float32)
    reconstructed = originals.copy()
    reconstructed[1] = 0.25
    PrivacyBenchmark.evaluate(
        originals, reconstructed, config, tmp_path, "synthetic", {}
    )
    rows = read_csv(tmp_path / "images.csv")
    assert [float(row["mse"]) for row in rows] == [0, 0.0625]
    assert [float(row["ssim"]) for row in rows] == pytest.approx(
        [1.0, 0.01**2 / (0.25**2 + 0.01**2)]
    )
    report = read_json(tmp_path / "privacy.json")
    assert report["mse"]["mean"] == 0.03125
    assert report["reference_diversity"]["mean_pairwise_rms"] == 0
    assert report["reconstruction_diversity"]["mean_pairwise_rms"] == 0.25


def test_independent_cli_and_generated_artifacts(tmp_path):
    assert "reconstruct" in run_python(tmp_path, *CLI, "--help")
    run_python(tmp_path, *CLI)
    report_dir = tmp_path / "reports" / "privacy"
    run_python(tmp_path, *CLI, "demo", "--output", "replay")
    report = read_json(report_dir / "privacy.json")
    assert report == read_json(tmp_path / "replay" / "privacy.json")
    assert report["dataset"] == "synthetic geometry"
    assert report["low_resolution"] == 16

    archive = report_dir / "paired-images.npz"
    arrays = read_archive(archive)
    originals, reconstructions = arrays["originals"], arrays["reconstructions"]
    np.testing.assert_array_equal(originals, synthetic_images(16, Configuration()))
    expected_mse = np.mean(
        (originals - reconstructions) ** 2, axis=(1, 2, 3), dtype=np.float64
    )
    rows = read_csv(report_dir / "images.csv")
    assert [int(row["index"]) for row in rows] == list(range(16))
    np.testing.assert_allclose([float(row["mse"]) for row in rows], expected_mse)
    assert report["mse"]["mean"] == pytest.approx(expected_mse.mean())
    assert report["ssim"]["mean"] == pytest.approx(
        np.mean([float(row["ssim"]) for row in rows])
    )
    assert 0 < report["ssim"]["mean"] < 1

    with Image.open(report_dir / "comparison.png") as comparison:
        assert comparison.size == (512, 252)
        pixels = np.asarray(comparison)
        for row, expected in enumerate(
            (originals[0], reconstructions[0], abs(originals[0] - reconstructions[0]))
        ):
            top = 84 * row + 20
            np.testing.assert_array_equal(
                pixels[top : top + 64, :64], np.rint(expected * 255).astype(np.uint8)
            )

    shapes = json.loads(run_python(tmp_path, *CLI, "validate-npz", archive))
    assert shapes == {"originals": [16, 64, 64, 3], "reconstructions": [16, 64, 64, 3]}
    run_python(tmp_path, *CLI, "evaluate", archive)
    evaluation = read_json(tmp_path / "reports" / "privacy-evaluation" / "privacy.json")
    assert evaluation["mse"] == report["mse"]
    assert evaluation["ssim"] == report["ssim"]


def test_cli_rejects_invalid_size_and_archive(tmp_path):
    run_python(
        tmp_path, *CLI, "demo", "--size", 4, code=2, message="Expected an integer"
    )
    archive = tmp_path / "batches.npz"
    np.savez(archive, images=np.zeros((1, 8, 8), dtype=np.uint8))
    run_python(tmp_path, *CLI, "evaluate", archive, code=1, message="requires a paired")
    run_python(tmp_path, *CLI, "reconstruct", "--source", archive, "--size", 8)
    report = read_json(tmp_path / "reports" / "privacy" / "privacy.json")
    assert report["dataset"] == "user-supplied public images"
    assert report["reference_diversity"]["mean_pairwise_rms"] is None
