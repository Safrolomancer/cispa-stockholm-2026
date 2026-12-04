"""Procedural and labeled datasets, image descriptors and provenance models."""

from __future__ import annotations

import math
import warnings
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import skops.io
from numpy.typing import NDArray
from scipy.fft import dctn, fft2, fftshift
from scipy.spatial.distance import cdist
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler

from common.images import Configuration, ImagePreprocessor, Pixels, image_paths
from common.reports import Record, ReportGenerator, output_file

MODEL_CLASSES = (
    "VAR-d16",
    "VAR-d20",
    "VAR-d24",
    "VAR-d30",
    "RAR-B",
    "RAR-L",
    "RAR-XL",
    "RAR-XXL",
    "Outlier",
)
CHECKPOINT_SCHEMA = 1


def labeled_paths(directory: Path) -> list[tuple[str, Path, str]]:
    samples = []
    for path in image_paths(directory):
        relative = path.relative_to(directory)
        label = relative.parts[0]
        if len(relative.parts) < 2 or label not in MODEL_CLASSES:
            raise ValueError(f"Place labeled images in class directories: {relative}")
        samples.append((relative.as_posix(), path, label))
    return samples


def demo_textures(
    count: int,
    config: Configuration,
) -> Iterator[tuple[str, Pixels, str]]:
    rng = np.random.default_rng(config.seed)
    axis = np.arange(config.image_size) / config.image_size
    x, y = np.meshgrid(axis, axis)
    for index, label in enumerate(MODEL_CLASSES):
        angle = index * np.pi / 8
        coordinate = np.cos(angle) * x + np.sin(angle) * y
        for sample in range(count):
            if label == "Outlier":
                image = rng.random((*x.shape, 3))
            else:
                phase = rng.uniform(0, 2 * np.pi)
                frequency = 2 + 2 * index + rng.uniform(-0.25, 0.25)
                wave = np.sin(2 * np.pi * frequency * coordinate + phase)
                image = (
                    0.5 + 0.29 * wave[..., None] + rng.normal(0, 0.035, (*x.shape, 3))
                )
            pixels = np.clip(image, 0, 1).astype(np.float32)
            yield f"demo/{label}/{sample:03d}", pixels, label


class FeatureExtractor:
    """Extract fixed-length spatial, statistical and spectral features."""

    @staticmethod
    def transform(image: Pixels) -> NDArray[np.float64]:
        gray = image @ np.array([0.2126, 0.7152, 0.0722])
        centered = gray - gray.mean()
        blocks = gray.reshape(4, gray.shape[0] // 4, 4, gray.shape[1] // 4)
        dx, dy = np.diff(gray, axis=1), np.diff(gray, axis=0)
        power = np.abs(fftshift(fft2(centered))) ** 2
        y, x = np.indices(power.shape)
        radius = np.hypot(y - power.shape[0] // 2, x - power.shape[1] // 2)
        bands = np.digitize(radius, [2, 4, 8, 12, 16, 24])
        fft_features = np.bincount(bands.ravel(), weights=power.ravel(), minlength=7)
        fft_features /= max(power.sum(), 1e-12)
        dct = dctn(centered, norm="ortho")
        dct_features = np.log1p(np.abs(dct[:8, :8])).ravel()[1:]
        return np.concatenate(
            (
                image.mean(axis=(0, 1)),
                image.std(axis=(0, 1)),
                np.quantile(gray, [0.1, 0.25, 0.5, 0.75, 0.9]),
                blocks.mean(axis=(1, 3)).ravel(),
                [np.mean(np.abs(dx)), np.mean(np.abs(dy)), dx.std(), dy.std()],
                fft_features,
                dct_features,
            )
        )


def classification_metrics(actual: Sequence[str], predicted: Sequence[str]) -> Record:
    observed = set(actual) | set(predicted)
    labels = [label for label in MODEL_CLASSES if label in observed]
    precision, recall, f1, support = precision_recall_fscore_support(
        actual,
        predicted,
        labels=labels,
        zero_division=0,
    )
    matrix = confusion_matrix(actual, predicted, labels=labels)
    return {
        "count": len(actual),
        "accuracy": float(matrix.trace() / matrix.sum()),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "labels": labels,
        "confusion_matrix": matrix.tolist(),
        "per_class": {
            label: {
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
                "support": int(support[index]),
            }
            for index, label in enumerate(labels)
        },
    }


@dataclass
class ModelTracer:
    """Combine two classifiers and reject distant feature vectors as outliers."""

    scaler: StandardScaler
    logistic: LogisticRegression
    bayes: GaussianNB
    centers: NDArray[np.float64]
    threshold: float
    source: str
    seed: int

    IMAGE_SIZE = 48

    @classmethod
    def _load_features(cls, paths: Sequence[Path]) -> np.ndarray:
        return np.stack(
            [
                FeatureExtractor.transform(ImagePreprocessor.load(path, cls.IMAGE_SIZE))
                for path in paths
            ]
        )

    @classmethod
    def load_labeled(cls, directory: Path) -> tuple[list[str], np.ndarray, np.ndarray]:
        names, paths, labels = zip(*labeled_paths(directory), strict=True)
        return list(names), cls._load_features(paths), np.array(labels)

    @classmethod
    def load_unlabeled(cls, source: Path) -> tuple[list[str], np.ndarray]:
        if source.is_dir():
            paths = image_paths(source)
            names = [path.relative_to(source).as_posix() for path in paths]
        else:
            paths, names = [source], [source.name]
        return names, cls._load_features(paths)

    @classmethod
    def train(
        cls,
        source: Path | None,
        seed: int,
        count: int,
        quantile: float,
        output: Path,
    ) -> None:
        if source is None:
            config = Configuration(seed, cls.IMAGE_SIZE)
            samples = (
                (name, FeatureExtractor.transform(image), label)
                for name, image, label in demo_textures(count, config)
            )
            names, descriptors, labels = zip(*samples, strict=True)
            features = np.stack(descriptors)
            labels = np.array(labels)
        else:
            names, features, labels = cls.load_labeled(source)

        known = [label for label in MODEL_CLASSES[:-1] if label in labels]
        if len(known) < 2:
            raise ValueError("Tracer training needs at least two known model classes")
        rng = np.random.default_rng(seed)
        training, calibration, testing = [], [], []
        for label in known:
            indices = rng.permutation(np.flatnonzero(labels == label))
            if len(indices) < 4:
                raise ValueError(f"{label} needs at least four images")
            holdout = max(1, len(indices) // 5)
            calibration.extend(indices[:holdout])
            testing.extend(indices[holdout : 2 * holdout])
            training.extend(indices[2 * holdout :])
        testing.extend(np.flatnonzero(labels == "Outlier"))

        scaler = StandardScaler()
        fit = scaler.fit_transform(features[training])
        if not np.any(fit.var(axis=0)):
            raise ValueError("Tracer training features have zero variance")
        fit_labels = labels[training]
        logistic = LogisticRegression(max_iter=1000, random_state=seed).fit(
            fit, fit_labels
        )
        bayes = GaussianNB().fit(fit, fit_labels)
        centers = np.stack(
            [fit[fit_labels == label].mean(axis=0) for label in logistic.classes_]
        )
        tracer = cls(
            scaler,
            logistic,
            bayes,
            centers,
            0.0,
            "synthetic textures" if source is None else "user-supplied labeled images",
            seed,
        )
        distances = tracer.distances(scaler.transform(features[calibration]))
        tracer.threshold = float(np.quantile(distances, quantile, method="higher"))
        tracer.save(output / "tracer.skops")
        tracer.evaluate(
            [names[index] for index in testing],
            features[testing],
            labels[testing],
            output,
            tracer.source,
            {
                "training_count": len(training),
                "calibration_count": len(calibration),
                "ood_quantile": quantile,
            },
        )

    def distances(self, normalized: np.ndarray) -> NDArray[np.float64]:
        return cdist(normalized, self.centers, "euclidean").min(axis=1) / math.sqrt(
            normalized.shape[1]
        )

    def predict(self, names: Sequence[str], features: np.ndarray) -> list[Record]:
        normalized = self.scaler.transform(features)
        probabilities = (
            self.logistic.predict_proba(normalized)
            + self.bayes.predict_proba(normalized)
        ) / 2
        winners = probabilities.argmax(axis=1)
        return [
            {
                "image": name,
                "prediction": "Outlier"
                if distance > self.threshold
                else str(self.logistic.classes_[winner]),
                "known_class_probability": float(probability[winner]),
                "ood_distance": float(distance),
            }
            for name, winner, probability, distance in zip(
                names,
                winners,
                probabilities,
                self.distances(normalized),
                strict=True,
            )
        ]

    def evaluate(
        self,
        names: Sequence[str],
        features: np.ndarray,
        labels: Sequence[str],
        output: Path,
        source: str,
        details: Record,
    ) -> None:
        rows = self.predict(names, features)
        predictions = [str(row["prediction"]) for row in rows]
        ReportGenerator.csv(
            output / "predictions.csv",
            [
                dict(row, actual=str(label))
                for row, label in zip(rows, labels, strict=True)
            ],
        )
        ReportGenerator.json(
            output / "tracer.json",
            {
                **ReportGenerator.metadata("tracer", self.seed),
                "dataset": source,
                "checkpoint_training_dataset": self.source,
                "known_classes": self.logistic.classes_.tolist(),
                "ood_threshold": self.threshold,
                **details,
                **classification_metrics(labels, predictions),
            },
        )

    def save(self, path: Path) -> None:
        with output_file(path) as temporary:
            skops.io.dump(
                {
                    "schema": CHECKPOINT_SCHEMA,
                    "scaler": self.scaler,
                    "logistic": self.logistic,
                    "bayes": self.bayes,
                    "centers": self.centers,
                    "threshold": self.threshold,
                    "source": self.source,
                    "seed": self.seed,
                },
                temporary,
            )

    @classmethod
    def load(cls, path: Path) -> ModelTracer:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", InconsistentVersionWarning)
                state = skops.io.load(path)
        except (InconsistentVersionWarning, KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                f"Invalid or incompatible tracer checkpoint: {exc}"
            ) from exc
        expected = {
            "schema",
            "scaler",
            "logistic",
            "bayes",
            "centers",
            "threshold",
            "source",
            "seed",
        }
        if not isinstance(state, dict) or set(state) != expected:
            raise ValueError("Unrecognized tracer checkpoint")
        if (
            state.pop("schema") != CHECKPOINT_SCHEMA
            or not isinstance(state["scaler"], StandardScaler)
            or not isinstance(state["logistic"], LogisticRegression)
            or not isinstance(state["bayes"], GaussianNB)
            or not isinstance(state["centers"], np.ndarray)
            or not isinstance(state["threshold"], float)
            or not math.isfinite(state["threshold"])
            or state["threshold"] < 0
            or not isinstance(state["source"], str)
            or not isinstance(state["seed"], int)
            or not hasattr(state["logistic"], "classes_")
            or not hasattr(state["bayes"], "classes_")
            or not np.array_equal(state["logistic"].classes_, state["bayes"].classes_)
        ):
            raise ValueError("Unrecognized tracer checkpoint")
        return cls(**state)
