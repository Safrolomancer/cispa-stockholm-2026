"""Local, CPU-only benchmarks for the Team 18 retrospective."""

from __future__ import annotations

import argparse
import csv
import ctypes
import json
import logging
import math
import platform
import sys
import tempfile
import warnings
import zipfile
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from ctypes.util import find_library
from dataclasses import dataclass
from importlib.metadata import version
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np
import skops.io
from numpy.typing import NDArray
from PIL import Image, ImageDraw, ImageOps
from scipy.fft import dctn, fft2, fftshift
from scipy.spatial.distance import cdist, pdist
from skimage.metrics import structural_similarity
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_info, threadpool_limits

LOG = logging.getLogger(__name__)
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
IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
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
CHECKPOINT_SCHEMA = 1
Record = dict[str, object]
Pixels = NDArray[np.float32]
Matmul = Callable[[np.ndarray, np.ndarray, np.ndarray], None]


@dataclass(frozen=True)
class Configuration:
    """Shared seed and image dimensions for an experiment."""

    seed: int = 18
    image_size: int = 64


class ImagePreprocessor:
    """Convert supported images to square, normalized RGB arrays."""

    @staticmethod
    def normalize(image: np.ndarray) -> Pixels:
        if image.ndim == 2:
            image = image[..., None]
        if (
            image.ndim != 3
            or min(image.shape[:2]) < 1
            or image.shape[-1] not in (1, 3, 4)
        ):
            raise ValueError(f"Expected an HW or HWC image, got {image.shape}")
        if image.dtype == np.uint8:
            pixels = image.astype(np.float32) / 255
        elif image.dtype.kind == "f":
            if not np.isfinite(image).all() or image.min() < 0 or image.max() > 1:
                raise ValueError("Floating-point images must be finite and in [0, 1]")
            pixels = image.astype(np.float32)
        else:
            raise ValueError(
                f"Expected uint8 or floating-point pixels, got {image.dtype}"
            )
        if pixels.shape[-1] == 1:
            return np.repeat(pixels, 3, axis=-1)
        if pixels.shape[-1] == 4:
            return pixels[..., :3] * pixels[..., 3:]
        return pixels

    @staticmethod
    def resize(image: Pixels, size: int) -> Pixels:
        if image.shape[:2] == (size, size):
            return image
        channels = [
            np.asarray(
                Image.fromarray(channel).resize((size, size), Image.Resampling.LANCZOS)
            )
            for channel in image.transpose(2, 0, 1)
        ]
        return np.clip(np.stack(channels, axis=-1), 0, 1)

    @classmethod
    def load(cls, path: Path, size: int) -> Pixels:
        try:
            with Image.open(path) as source:
                image = ImageOps.exif_transpose(source)
                pixels = np.asarray(image.convert("RGBA"))
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            raise ValueError(f"Could not decode image {path}: {exc}") from exc
        return cls.resize(cls.normalize(pixels), size)


class DatasetManager:
    """Read local datasets and build seeded geometric or texture examples."""

    @staticmethod
    def image_paths(directory: Path) -> list[Path]:
        if not directory.is_dir():
            raise ValueError(f"Not an image directory: {directory}")
        paths = sorted(
            path
            for path in directory.rglob("*")
            if path.is_file()
            and path.suffix.lower() in IMAGE_SUFFIXES
            and not any(
                part.startswith(".") for part in path.relative_to(directory).parts
            )
        )
        if not paths:
            raise ValueError(f"No supported images found in {directory}")
        return paths

    @staticmethod
    def read_archive(path: Path) -> dict[str, Pixels]:
        if path.suffix.lower() != ".npz":
            raise ValueError("Image archives must have an .npz extension")
        with path.open("rb") as stream:
            if not zipfile.is_zipfile(stream):
                raise ValueError("Expected a ZIP-based NumPy NPZ archive")
            stream.seek(0)
            with np.load(stream, allow_pickle=False) as archive:
                keys = set(archive.files)
                if keys not in ({"images"}, {"originals", "reconstructions"}):
                    raise ValueError(
                        "NPZ must contain images or paired reconstructions"
                    )
                if len(archive.files) != len(keys):
                    raise ValueError("NPZ contains duplicate array names")
                arrays = {key: archive[key] for key in sorted(keys)}
        if any(
            array.ndim not in (3, 4) or array.shape[0] == 0 for array in arrays.values()
        ):
            raise ValueError("NPZ arrays must be nonempty NHW or NHWC image batches")
        if "originals" in arrays:
            if arrays["originals"].shape[:3] != arrays["reconstructions"].shape[:3]:
                raise ValueError(
                    "Paired NPZ arrays must have matching counts, heights and widths"
                )
        return {
            key: np.stack([ImagePreprocessor.normalize(image) for image in array])
            for key, array in arrays.items()
        }

    @classmethod
    def public_images(cls, source: Path, size: int) -> Pixels:
        if source.is_dir():
            return np.stack(
                [ImagePreprocessor.load(path, size) for path in cls.image_paths(source)]
            )
        arrays = cls.read_archive(source)
        if "images" not in arrays:
            raise ValueError("Use evaluate privacy for an archive of paired images")
        return np.stack(
            [ImagePreprocessor.resize(image, size) for image in arrays["images"]]
        )

    @classmethod
    def labeled_paths(cls, directory: Path) -> list[tuple[str, Path, str]]:
        samples = []
        for path in cls.image_paths(directory):
            relative = path.relative_to(directory)
            label = relative.parts[0]
            if len(relative.parts) < 2 or label not in MODEL_CLASSES:
                raise ValueError(
                    f"Place labeled images in class directories: {relative}"
                )
            samples.append((relative.as_posix(), path, label))
        return samples

    @staticmethod
    def synthetic_images(count: int, config: Configuration) -> Pixels:
        rng = np.random.default_rng(config.seed)
        axis = np.linspace(-1, 1, config.image_size)
        x, y = np.meshgrid(axis, axis)
        images = np.empty((count, *x.shape, 3), dtype=np.float32)
        for image in images:
            image[:] = rng.uniform(0.05, 0.35, 3)
            for _ in range(3):
                center_x, center_y = rng.uniform(-0.75, 0.75, 2)
                width, height = rng.uniform(0.15, 0.65, 2)
                mask = ((x - center_x) / width) ** 2 + (
                    (y - center_y) / height
                ) ** 2 < 1
                image[mask] = rng.uniform(0.35, 0.95, 3)
        return images

    @staticmethod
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
                        0.5
                        + 0.29 * wave[..., None]
                        + rng.normal(0, 0.035, (*x.shape, 3))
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


class EvaluationMetrics:
    """Summarize paired images, classification and numerical measurements."""

    @staticmethod
    def summary(values: Sequence[float] | np.ndarray) -> Record:
        return {
            "count": len(values),
            "mean": float(np.mean(values)),
            "std": float(np.std(values)),
            "median": float(np.median(values)),
            "min": float(np.min(values)),
            "max": float(np.max(values)),
        }

    @staticmethod
    def diversity(images: Pixels, seed: int) -> Record:
        count = min(len(images), 256)
        indices = np.random.default_rng(seed).choice(len(images), count, replace=False)
        thumbnails = np.stack(
            [ImagePreprocessor.resize(images[index], 8).ravel() for index in indices]
        )
        distances = pdist(thumbnails) / np.sqrt(thumbnails.shape[1])
        return {
            "sample_count": count,
            "mean_pixel_std": float(thumbnails.std(axis=0).mean()),
            "mean_pairwise_rms": float(distances.mean()) if distances.size else None,
        }

    @staticmethod
    def classification(actual: Sequence[str], predicted: Sequence[str]) -> Record:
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


@contextmanager
def output_file(path: Path) -> Iterator[Path]:
    """Publish a complete artifact after its writer succeeds."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
        temporary = Path(directory) / path.name
        yield temporary
        temporary.replace(path)


class ReportGenerator:
    """Write experiment measurements in formats suitable for local reuse."""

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
    def archive(path: Path, **arrays: Pixels) -> None:
        with output_file(path) as temporary:
            np.savez_compressed(temporary, **arrays)

    @staticmethod
    def comparison(path: Path, originals: Pixels, reconstructions: Pixels) -> None:
        count = min(8, len(originals))
        tile = originals.shape[1]
        height = 20
        sheet = Image.new("RGB", (max(112, count * tile), 3 * (height + tile)), "white")
        draw = ImageDraw.Draw(sheet)
        for row, (title, images) in enumerate(
            (
                ("Reference", originals[:count]),
                ("Reconstruction", reconstructions[:count]),
                ("Absolute error", np.abs(originals[:count] - reconstructions[:count])),
            )
        ):
            top = row * (height + tile)
            draw.text((2, top + 3), title, fill="black")
            for column, pixels in enumerate(images):
                image = Image.fromarray(np.rint(pixels * 255).astype(np.uint8))
                sheet.paste(image, (column * tile, top + height))
        with output_file(path) as temporary:
            sheet.save(temporary)

    @staticmethod
    def metadata(task: str, seed: int) -> Record:
        return {
            "schema": REPORT_SCHEMA,
            "task": task,
            "seed": seed,
            "python": platform.python_version(),
            "packages": {name: version(name) for name in PACKAGES},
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


class PrivacyBenchmark:
    """Measure recovery of local images from a controlled low-resolution view."""

    @staticmethod
    def run(
        config: Configuration,
        source: Path | None,
        count: int,
        downscale: int,
        output: Path,
    ) -> None:
        low_size = max(1, config.image_size // downscale)
        if source is None:
            images = DatasetManager.synthetic_images(count, config)
            dataset = "synthetic geometry"
        else:
            images = DatasetManager.public_images(source, config.image_size)
            dataset = "user-supplied public images"
        low_resolution = [ImagePreprocessor.resize(image, low_size) for image in images]
        reconstructions = np.stack(
            [
                ImagePreprocessor.resize(image, config.image_size)
                for image in low_resolution
            ]
        )
        PrivacyBenchmark.evaluate(
            images,
            reconstructions,
            config,
            output,
            dataset,
            {
                "method": "Lanczos downsampling and upsampling",
                "low_resolution": low_size,
            },
        )

    @staticmethod
    def evaluate(
        originals: Pixels,
        reconstructions: Pixels,
        config: Configuration,
        output: Path,
        dataset: str,
        method: Record,
    ) -> None:
        size = config.image_size
        if originals.shape[1:3] != (size, size):
            originals = np.stack(
                [ImagePreprocessor.resize(image, size) for image in originals]
            )
        if reconstructions.shape[1:3] != (size, size):
            reconstructions = np.stack(
                [ImagePreprocessor.resize(image, size) for image in reconstructions]
            )
        rows = [
            {
                "index": index,
                "mse": float(np.mean((original - restored) ** 2, dtype=np.float64)),
                "ssim": float(
                    structural_similarity(
                        original,
                        restored,
                        channel_axis=-1,
                        data_range=1.0,
                    )
                ),
            }
            for index, (original, restored) in enumerate(
                zip(originals, reconstructions, strict=True)
            )
        ]
        ReportGenerator.archive(
            output / "paired-images.npz",
            originals=originals,
            reconstructions=reconstructions,
        )
        ReportGenerator.comparison(
            output / "comparison.png", originals, reconstructions
        )
        ReportGenerator.csv(output / "images.csv", rows)
        ReportGenerator.json(
            output / "privacy.json",
            {
                **ReportGenerator.metadata("privacy", config.seed),
                "dataset": dataset,
                "image_size": size,
                **method,
                "mse": EvaluationMetrics.summary([row["mse"] for row in rows]),
                "ssim": EvaluationMetrics.summary([row["ssim"] for row in rows]),
                "reference_diversity": EvaluationMetrics.diversity(
                    originals, config.seed
                ),
                "reconstruction_diversity": EvaluationMetrics.diversity(
                    reconstructions, config.seed
                ),
            },
        )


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

    @staticmethod
    def load_labeled(directory: Path) -> tuple[list[str], np.ndarray, np.ndarray]:
        names, paths, labels = zip(
            *DatasetManager.labeled_paths(directory), strict=True
        )
        features = [
            FeatureExtractor.transform(
                ImagePreprocessor.load(path, ModelTracer.IMAGE_SIZE)
            )
            for path in paths
        ]
        return list(names), np.stack(features), np.array(labels)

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
                for name, image, label in DatasetManager.demo_textures(count, config)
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
                **EvaluationMetrics.classification(labels, predictions),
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


class NumericalBenchmark:
    """Compare local GEMM implementations on identical seeded operands."""

    @staticmethod
    def backend(name: str, path: Path | None) -> Matmul | None:
        location = (
            str(path.resolve(strict=True)) if path is not None else find_library(name)
        )
        if location is None:
            return None
        try:
            library = ctypes.CDLL(location)
            if name == "openblas":
                config = library.openblas_get_config
                config.argtypes = []
                config.restype = ctypes.c_char_p
                if b"USE64BITINT" in config():
                    raise ValueError("OpenBLAS must use 32-bit BLAS integers")
            else:
                integer_size = library.bli_info_get_blas_int_type_size
                integer_size.argtypes = []
                integer_size.restype = ctypes.c_longlong
                if integer_size() != 32:
                    raise ValueError("BLIS must use 32-bit BLAS integers")
            kernels = {}
            for prefix, scalar in (("s", ctypes.c_float), ("d", ctypes.c_double)):
                kernel = getattr(library, f"cblas_{prefix}gemm")
                integer, pointer = ctypes.c_int, ctypes.c_void_p
                kernel.argtypes = [integer] * 6 + [
                    scalar,
                    pointer,
                    integer,
                    pointer,
                    integer,
                    scalar,
                    pointer,
                    integer,
                ]
                kernel.restype = None
                kernels[np.dtype(f"float{ctypes.sizeof(scalar) * 8}")] = kernel
        except (AttributeError, OSError, ValueError) as exc:
            if path is not None:
                raise ValueError(f"Cannot use {name} CBLAS library: {exc}") from exc
            LOG.warning("Skipping discovered %s CBLAS library: %s", name, exc)
            return None

        def multiply(left: np.ndarray, right: np.ndarray, output: np.ndarray) -> None:
            size = left.shape[0]
            # CBLAS row-major (101), no transpose (111), and beta=0.
            kernels[left.dtype](
                101,
                111,
                111,
                size,
                size,
                size,
                1,
                left.ctypes.data,
                size,
                right.ctypes.data,
                size,
                0,
                output.ctypes.data,
                size,
            )

        return multiply

    @staticmethod
    def numpy_matmul(left: np.ndarray, right: np.ndarray, output: np.ndarray) -> None:
        np.matmul(left, right, out=output)

    @classmethod
    def run(
        cls,
        seed: int,
        sizes: Sequence[int],
        repeats: int,
        output: Path,
        openblas: Path | None = None,
        blis: Path | None = None,
    ) -> None:
        methods = {"numpy": cls.numpy_matmul}
        for name, path in (("openblas", openblas), ("blis", blis)):
            backend = cls.backend(name, path)
            if backend is not None:
                methods[name] = backend

        rng = np.random.default_rng(seed)
        rows, agreement = [], []
        with threadpool_limits(limits=1, user_api="blas"):
            runtimes = [
                {key: value for key, value in item.items() if key != "filepath"}
                for item in threadpool_info()
                if item["user_api"] == "blas"
            ]
            for size in sizes:
                operands = tuple(rng.standard_normal((size, size)) for _ in range(2))
                reference = operands[0] @ operands[1]
                positions = np.arange(min(16, size)) * size // min(16, size)
                stable_dots = np.array(
                    [
                        math.fsum(
                            float(a) * float(b)
                            for a, b in zip(
                                operands[0][row],
                                operands[1][:, col],
                                strict=True,
                            )
                        )
                        for row, col in zip(positions, positions[::-1], strict=True)
                    ]
                )
                reference_labels = reference[:, :8].argmax(axis=1)
                labels_by_run = {}
                for dtype in (np.float32, np.float64):
                    left, right = (
                        operand.astype(dtype, copy=False) for operand in operands
                    )
                    for name, multiply in methods.items():
                        result = np.empty_like(left)
                        multiply(left, right, result)
                        timings = []
                        for _ in range(repeats):
                            start = perf_counter()
                            multiply(left, right, result)
                            timings.append(perf_counter() - start)
                        delta = result.astype(np.float64) - reference
                        spot_delta = result[positions, positions[::-1]] - stable_dots
                        labels = result[:, :8].argmax(axis=1)
                        labels_by_run[name, np.dtype(dtype).name] = labels
                        rows.append(
                            {
                                "size": size,
                                "backend": name,
                                "dtype": np.dtype(dtype).name,
                                "epsilon": float(np.finfo(dtype).eps),
                                "mean_abs_error": float(np.abs(delta).mean()),
                                "max_abs_error": float(np.abs(delta).max()),
                                "relative_frobenius_error": float(
                                    np.linalg.norm(delta) / np.linalg.norm(reference)
                                ),
                                "max_sampled_dot_error": float(
                                    np.abs(spot_delta).max()
                                ),
                                "agreement_with_numpy_float64": float(
                                    np.mean(labels == reference_labels)
                                ),
                                **{
                                    f"time_{key}_seconds": value
                                    for key, value in EvaluationMetrics.summary(
                                        timings
                                    ).items()
                                    if key != "count"
                                },
                            }
                        )
                for (first, labels), (second, other) in combinations(
                    labels_by_run.items(), 2
                ):
                    agreement.append(
                        {
                            "size": size,
                            "first_backend": first[0],
                            "first_dtype": first[1],
                            "second_backend": second[0],
                            "second_dtype": second[1],
                            "agreement": float(np.mean(labels == other)),
                        }
                    )
        numpy_configuration = np.show_config(mode="dicts")
        build_blas = numpy_configuration.get("Build Dependencies", {}).get("blas", {})
        ReportGenerator.csv(output / "chimera.csv", rows)
        ReportGenerator.csv(output / "agreement.csv", agreement)
        ReportGenerator.json(
            output / "chimera.json",
            {
                **ReportGenerator.metadata("chimera", seed),
                "machine": platform.machine(),
                "system": platform.system(),
                "numpy_build_blas": {
                    key: build_blas[key]
                    for key in ("name", "version", "detection method")
                    if key in build_blas
                },
                "loaded_blas_runtimes": runtimes,
                "missing_optional_backends": [
                    name for name in ("openblas", "blis") if name not in methods
                ],
                "requested_blas_threads": 1,
                "repeats": repeats,
                "measurements": rows,
                "prediction_agreement": agreement,
            },
        )


def self_test(seed: int) -> None:
    """Check core workflows on small synthetic inputs without leaving files."""
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        config = Configuration(seed, 24)
        privacy = root / "privacy"
        PrivacyBenchmark.run(config, None, 4, 3, privacy)
        arrays = DatasetManager.read_archive(privacy / "paired-images.npz")
        np.testing.assert_array_equal(
            arrays["originals"],
            DatasetManager.synthetic_images(4, config),
        )
        with Image.open(privacy / "comparison.png") as comparison:
            comparison.verify()
        originals = arrays["originals"]
        PrivacyBenchmark.evaluate(
            originals, originals, config, root / "identity", "self-test", {}
        )
        identity = json.loads(
            (root / "identity" / "privacy.json").read_text(encoding="utf-8")
        )
        np.testing.assert_allclose(
            [identity["mse"]["mean"], identity["ssim"]["mean"]], [0, 1]
        )

        tracer_output = root / "tracer"
        ModelTracer.train(None, seed, 6, 0.95, tracer_output)
        tracer = ModelTracer.load(tracer_output / "tracer.skops")
        report = json.loads((tracer_output / "tracer.json").read_text(encoding="utf-8"))
        samples = list(
            DatasetManager.demo_textures(1, Configuration(seed, tracer.IMAGE_SIZE))
        )
        names, images, _ = zip(*samples, strict=True)
        predictions = tracer.predict(
            names, np.stack([FeatureExtractor.transform(i) for i in images])
        )
        if report["count"] != 14 or len(predictions) != len(MODEL_CLASSES):
            raise RuntimeError("Unexpected tracer evaluation or prediction count")
        if predictions[-1]["prediction"] != "Outlier":
            raise RuntimeError("Tracer did not reject the synthetic outlier")

        numerical = root / "chimera"
        NumericalBenchmark.run(seed, [16], 2, numerical)
        result = json.loads((numerical / "chimera.json").read_text(encoding="utf-8"))
        np.testing.assert_allclose(
            [row["relative_frobenius_error"] for row in result["measurements"]],
            0,
            atol=1e-5,
        )
        ReportGenerator.combine(
            [
                privacy / "privacy.json",
                tracer_output / "tracer.json",
                numerical / "chimera.json",
            ],
            root / "combined.json",
        )
        LOG.info("Self-test passed for privacy, tracer, chimera and report aggregation")


def bounded_int(lower: int, upper: int) -> Callable[[str], int]:
    def parse(value: str) -> int:
        number = int(value)
        if not lower <= number <= upper:
            raise argparse.ArgumentTypeError(
                f"Expected an integer in [{lower}, {upper}]"
            )
        return number

    return parse


def probability(value: str) -> float:
    number = float(value)
    if not 0 < number <= 1:
        raise argparse.ArgumentTypeError("Expected a probability in (0, 1]")
    return number


class CommandLineInterface:
    """Run individual experiments, evaluation and artifact utilities."""

    @staticmethod
    def parser() -> argparse.ArgumentParser:
        seed_type = bounded_int(0, 2**32 - 1)
        image_size = bounded_int(8, 1024)
        defaults = Configuration()
        parser = argparse.ArgumentParser(
            description=__doc__,
            formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        )
        parser.add_argument("--verbose", action="store_true", help="show debug logging")
        commands = parser.add_subparsers(dest="command", required=True)

        privacy = commands.add_parser(
            "privacy", help="run the local image recovery baseline"
        )
        privacy.add_argument(
            "--source", type=Path, help="directory or NPZ of public images"
        )
        privacy.add_argument("--count", type=bounded_int(1, 1000), default=16)
        privacy.add_argument("--downscale", type=bounded_int(2, 64), default=4)
        privacy.add_argument("--size", type=image_size, default=defaults.image_size)
        privacy.add_argument("--seed", type=seed_type, default=defaults.seed)
        privacy.add_argument("--output", type=Path, default=Path("reports/privacy"))

        train = commands.add_parser(
            "train-tracer", help="train, validate and save a tracer"
        )
        train.add_argument(
            "--dataset", type=Path, help="root of locally labeled image folders"
        )
        train.add_argument("--count", type=bounded_int(4, 1000), default=12)
        train.add_argument("--ood-quantile", type=probability, default=0.95)
        train.add_argument("--seed", type=seed_type, default=defaults.seed)
        train.add_argument("--output", type=Path, default=Path("reports/tracer"))

        predict = commands.add_parser(
            "predict-tracer", help="write tracer predictions as CSV"
        )
        predict.add_argument("checkpoint", type=Path)
        predict.add_argument(
            "images", type=Path, help="image file or directory of images"
        )
        predict.add_argument(
            "--output", type=Path, default=Path("reports/predictions.csv")
        )

        chimera = commands.add_parser(
            "chimera", help="compare GEMM and prediction consistency"
        )
        chimera.add_argument(
            "--sizes", type=bounded_int(8, 4096), nargs="+", default=[64, 256]
        )
        chimera.add_argument("--repeats", type=bounded_int(1, 1000), default=5)
        chimera.add_argument("--seed", type=seed_type, default=defaults.seed)
        chimera.add_argument(
            "--openblas-library", type=Path, help="32-bit OpenBLAS CBLAS library"
        )
        chimera.add_argument(
            "--blis-library", type=Path, help="32-bit BLIS CBLAS library"
        )
        chimera.add_argument("--output", type=Path, default=Path("reports/chimera"))

        evaluate = commands.add_parser(
            "evaluate", help="evaluate local reconstructions or images"
        )
        targets = evaluate.add_subparsers(dest="target", required=True)
        paired = targets.add_parser(
            "privacy", help="score reference and reconstruction pairs"
        )
        paired.add_argument("archive", type=Path)
        paired.add_argument("--size", type=image_size, default=defaults.image_size)
        paired.add_argument("--seed", type=seed_type, default=defaults.seed)
        paired.add_argument(
            "--output", type=Path, default=Path("reports/privacy-evaluation")
        )
        labeled = targets.add_parser(
            "tracer", help="evaluate a checkpoint on a labeled dataset"
        )
        labeled.add_argument("checkpoint", type=Path)
        labeled.add_argument("dataset", type=Path)
        labeled.add_argument(
            "--output", type=Path, default=Path("reports/tracer-evaluation")
        )

        validate = commands.add_parser(
            "validate-npz", help="validate a local image archive"
        )
        validate.add_argument("archive", type=Path)

        report = commands.add_parser("report", help="aggregate experiment JSON reports")
        report.add_argument("inputs", type=Path, nargs="+")
        report.add_argument(
            "--output", type=Path, default=Path("reports/combined.json")
        )

        check = commands.add_parser(
            "self-test", help="run a small synthetic verification suite"
        )
        check.add_argument("--seed", type=seed_type, default=defaults.seed)
        return parser

    @staticmethod
    def execute(args: argparse.Namespace) -> None:
        match args.command:
            case "privacy":
                PrivacyBenchmark.run(
                    Configuration(args.seed, args.size),
                    args.source,
                    args.count,
                    args.downscale,
                    args.output,
                )
            case "train-tracer":
                ModelTracer.train(
                    args.dataset,
                    args.seed,
                    args.count,
                    args.ood_quantile,
                    args.output,
                )
            case "predict-tracer":
                tracer = ModelTracer.load(args.checkpoint)
                if args.images.is_dir():
                    paths = DatasetManager.image_paths(args.images)
                    names = [path.relative_to(args.images).as_posix() for path in paths]
                else:
                    paths, names = [args.images], [args.images.name]
                features = np.stack(
                    [
                        FeatureExtractor.transform(
                            ImagePreprocessor.load(path, tracer.IMAGE_SIZE)
                        )
                        for path in paths
                    ]
                )
                ReportGenerator.csv(args.output, tracer.predict(names, features))
            case "chimera":
                NumericalBenchmark.run(
                    args.seed,
                    args.sizes,
                    args.repeats,
                    args.output,
                    args.openblas_library,
                    args.blis_library,
                )
            case "evaluate" if args.target == "privacy":
                arrays = DatasetManager.read_archive(args.archive)
                if "originals" not in arrays:
                    raise ValueError("Evaluation requires a paired NPZ archive")
                PrivacyBenchmark.evaluate(
                    arrays["originals"],
                    arrays["reconstructions"],
                    Configuration(args.seed, args.size),
                    args.output,
                    "user-supplied image pairs",
                    {"method": "paired comparison"},
                )
            case "evaluate":
                tracer = ModelTracer.load(args.checkpoint)
                names, features, labels = ModelTracer.load_labeled(args.dataset)
                tracer.evaluate(
                    names,
                    features,
                    labels,
                    args.output,
                    "user-supplied labeled images",
                    {},
                )
            case "validate-npz":
                arrays = DatasetManager.read_archive(args.archive)
                print(
                    json.dumps(
                        {key: list(value.shape) for key, value in arrays.items()}
                    )
                )
            case "report":
                ReportGenerator.combine(args.inputs, args.output)
            case "self-test":
                self_test(args.seed)
        if hasattr(args, "output"):
            LOG.info("Wrote %s", args.output)

    @classmethod
    def main(cls) -> int:
        args = cls.parser().parse_args()
        logging.basicConfig(
            level=logging.DEBUG if args.verbose else logging.INFO,
            format="%(levelname)s %(message)s",
        )
        try:
            cls.execute(args)
        except (EOFError, OSError, ValueError, RuntimeError, zipfile.BadZipFile) as exc:
            if args.verbose:
                LOG.exception("%s", exc)
            else:
                LOG.error("%s", exc)
            return 1
        return 0


if __name__ == "__main__":
    sys.exit(CommandLineInterface.main())
