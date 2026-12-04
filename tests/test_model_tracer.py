import numpy as np
import pytest
from PIL import Image

from common.images import Configuration
from task2_model_tracer.tracer import (
    MODEL_CLASSES,
    FeatureExtractor,
    ModelTracer,
    classification_metrics,
    demo_textures,
    labeled_paths,
)
from tests.support import read_csv, read_json, run_python

CLI = ("-m", "task2_model_tracer.main")


def write_dataset(root, seed, count, labels):
    for name, pixels, label in demo_textures(
        count, Configuration(seed, ModelTracer.IMAGE_SIZE)
    ):
        if label in labels:
            path = root / (name.removeprefix("demo/") + ".png")
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(np.rint(pixels * 255).astype(np.uint8)).save(path)


def test_seeded_textures_and_feature_vector():
    config = Configuration(18, ModelTracer.IMAGE_SIZE)
    samples = list(demo_textures(1, config))
    assert [label for _, _, label in samples] == list(MODEL_CLASSES)
    for (name, image, label), (again, duplicate, other) in zip(
        samples, demo_textures(1, config), strict=True
    ):
        assert (name, label) == (again, other)
        np.testing.assert_array_equal(image, duplicate)
        descriptor = FeatureExtractor.transform(image)
        assert descriptor.shape == (101,)
        assert np.isfinite(descriptor).all()
        np.testing.assert_array_equal(descriptor, FeatureExtractor.transform(duplicate))
    zeros = np.zeros((config.image_size, config.image_size, 3), dtype=np.float32)
    np.testing.assert_array_equal(FeatureExtractor.transform(zeros), np.zeros(101))


def test_classification_metrics():
    report = classification_metrics(
        ["VAR-d16", "VAR-d16", "RAR-L", "Outlier"],
        ["VAR-d16", "RAR-L", "RAR-L", "Outlier"],
    )
    assert report["labels"] == ["VAR-d16", "RAR-L", "Outlier"]
    assert report["confusion_matrix"] == [[1, 1, 0], [0, 1, 0], [0, 0, 1]]
    assert report["accuracy"] == 0.75
    assert report["macro_f1"] == pytest.approx(7 / 9)
    assert report["per_class"]["VAR-d16"] == {
        "precision": 1.0,
        "recall": 0.5,
        "f1": pytest.approx(2 / 3),
        "support": 2,
    }


@pytest.mark.parametrize("filename", ["loose.png", "Unknown/image.png"])
def test_invalid_class_directory(tmp_path, filename):
    path = tmp_path / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 8)).save(path)
    with pytest.raises(ValueError, match="Place labeled images in class directories"):
        labeled_paths(tmp_path)


def test_independent_demo_outputs_are_deterministic(tmp_path):
    assert "evaluate" in run_python(tmp_path, *CLI, "--help")
    run_python(tmp_path, *CLI)
    report_dir = tmp_path / "reports" / "tracer"
    run_python(tmp_path, *CLI, "demo", "--output", "replay")
    report = read_json(report_dir / "tracer.json")
    assert report == read_json(tmp_path / "replay" / "tracer.json")
    assert (
        report["dataset"]
        == report["checkpoint_training_dataset"]
        == "synthetic textures"
    )
    assert report["count"] == 28
    assert report["training_count"] == 64
    assert report["calibration_count"] == 16

    rows = read_csv(report_dir / "predictions.csv")
    assert rows == read_csv(tmp_path / "replay" / "predictions.csv")
    assert len(rows) == report["count"]
    assert (
        sum(row["prediction"] == row["actual"] for row in rows) / len(rows)
        == report["accuracy"]
    )
    assert np.asarray(report["confusion_matrix"]).sum() == len(rows)
    outliers = [row for row in rows if row["actual"] == "Outlier"]
    assert len(outliers) == 12
    assert all(row["prediction"] == "Outlier" for row in outliers)
    assert all(0 <= float(row["known_class_probability"]) <= 1 for row in rows)
    assert all(
        (row["prediction"] == "Outlier")
        == (float(row["ood_distance"]) > report["ood_threshold"])
        for row in rows
    )
    assert (
        ModelTracer.load(report_dir / "tracer.skops").threshold
        == report["ood_threshold"]
    )


def test_independent_training_evaluation_and_prediction(tmp_path):
    train = tmp_path / "training"
    heldout = tmp_path / "heldout"
    labels = {"VAR-d16", "RAR-L", "Outlier"}
    write_dataset(train, 101, 6, labels)
    write_dataset(heldout, 202, 3, labels)

    run_python(tmp_path, *CLI, "train", "--dataset", train, "--output", "model")
    checkpoint = tmp_path / "model" / "tracer.skops"
    run_python(
        tmp_path, *CLI, "evaluate", checkpoint, heldout, "--output", "evaluation"
    )
    run_python(
        tmp_path, *CLI, "predict", checkpoint, heldout, "--output", "predictions.csv"
    )
    report = read_json(tmp_path / "evaluation" / "tracer.json")
    assert (
        report["checkpoint_training_dataset"]
        == report["dataset"]
        == "user-supplied labeled images"
    )
    assert report["count"] == 9
    assert report["known_classes"] == ["RAR-L", "VAR-d16"]
    evaluated = read_csv(tmp_path / "evaluation" / "predictions.csv")
    predictions = read_csv(tmp_path / "predictions.csv")
    assert predictions == [
        {key: value for key, value in row.items() if key != "actual"}
        for row in evaluated
    ]
    assert all(row["image"].split("/")[0] == row["actual"] for row in evaluated)


def test_cli_rejects_bad_quantile_and_small_training_dataset(tmp_path):
    run_python(
        tmp_path,
        *CLI,
        "train",
        "--ood-quantile",
        "nan",
        code=2,
        message="Expected a probability",
    )
    dataset = tmp_path / "too-small"
    write_dataset(dataset, 18, 3, {"VAR-d16", "RAR-L"})
    run_python(
        tmp_path,
        *CLI,
        "train",
        "--dataset",
        dataset,
        code=1,
        message="at least four images",
    )
    assert not (tmp_path / "reports").exists()
