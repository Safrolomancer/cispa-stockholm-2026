"""Local image discovery, decoding and normalization."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageOps

IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
Pixels = NDArray[np.float32]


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


def image_paths(directory: Path) -> list[Path]:
    if not directory.is_dir():
        raise ValueError(f"Not an image directory: {directory}")
    paths = sorted(
        path
        for path in directory.rglob("*")
        if path.is_file()
        and path.suffix.lower() in IMAGE_SUFFIXES
        and not any(part.startswith(".") for part in path.relative_to(directory).parts)
    )
    if not paths:
        raise ValueError(f"No supported images found in {directory}")
    return paths
