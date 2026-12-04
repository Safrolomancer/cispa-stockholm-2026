"""Local image datasets, reconstruction and paired-image evaluation."""

from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.distance import pdist
from skimage.metrics import structural_similarity

from common.images import Configuration, ImagePreprocessor, Pixels, image_paths
from common.reports import Record, ReportGenerator, output_file, summarize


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
                raise ValueError("NPZ must contain images or paired reconstructions")
            if len(archive.files) != len(keys):
                raise ValueError("NPZ contains duplicate array names")
            arrays = {key: archive[key] for key in sorted(keys)}
    if any(
        array.ndim not in (3, 4) or array.shape[0] == 0 for array in arrays.values()
    ):
        raise ValueError("NPZ arrays must be nonempty NHW or NHWC image batches")
    if "originals" in arrays and (
        arrays["originals"].shape[:3] != arrays["reconstructions"].shape[:3]
    ):
        raise ValueError(
            "Paired NPZ arrays must have matching counts, heights and widths"
        )
    return {
        key: np.stack([ImagePreprocessor.normalize(image) for image in array])
        for key, array in arrays.items()
    }


def public_images(source: Path, size: int) -> Pixels:
    if source.is_dir():
        return np.stack(
            [ImagePreprocessor.load(path, size) for path in image_paths(source)]
        )
    arrays = read_archive(source)
    if "images" not in arrays:
        raise ValueError("Use the paired-image evaluation command for this archive")
    return np.stack(
        [ImagePreprocessor.resize(image, size) for image in arrays["images"]]
    )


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
            mask = ((x - center_x) / width) ** 2 + ((y - center_y) / height) ** 2 < 1
            image[mask] = rng.uniform(0.35, 0.95, 3)
    return images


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


def write_archive(path: Path, **arrays: Pixels) -> None:
    with output_file(path) as temporary:
        np.savez_compressed(temporary, **arrays)


def write_comparison(path: Path, originals: Pixels, reconstructions: Pixels) -> None:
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
            images = synthetic_images(count, config)
            dataset = "synthetic geometry"
        else:
            images = public_images(source, config.image_size)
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
        write_archive(
            output / "paired-images.npz",
            originals=originals,
            reconstructions=reconstructions,
        )
        write_comparison(output / "comparison.png", originals, reconstructions)
        ReportGenerator.csv(output / "images.csv", rows)
        ReportGenerator.json(
            output / "privacy.json",
            {
                **ReportGenerator.metadata("privacy", config.seed),
                "dataset": dataset,
                "image_size": size,
                **method,
                "mse": summarize([row["mse"] for row in rows]),
                "ssim": summarize([row["ssim"] for row in rows]),
                "reference_diversity": diversity(originals, config.seed),
                "reconstruction_diversity": diversity(reconstructions, config.seed),
            },
        )
