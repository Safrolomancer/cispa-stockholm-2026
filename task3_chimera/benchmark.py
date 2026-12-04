"""Seeded matrix multiplication, optional CBLAS backends and numerical comparisons."""

from __future__ import annotations

import ctypes
import logging
import math
import platform
from collections.abc import Callable, Sequence
from ctypes.util import find_library
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

from common.reports import ReportGenerator, summarize

LOG = logging.getLogger(__name__)
Matmul = Callable[[np.ndarray, np.ndarray, np.ndarray], None]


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
                                    for key, value in summarize(timings).items()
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
