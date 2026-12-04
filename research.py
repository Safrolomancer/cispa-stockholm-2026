"""Compatibility entry point for the Team 18 research benchmarks."""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

from common.cli import add_seed, command_parser, run_cli
from task1_data_reconstruction import main as privacy_cli
from task2_model_tracer import main as tracer_cli
from task3_chimera import main as chimera_cli

__all__ = [
    "MODEL_CLASSES",
    "CommandLineInterface",
    "Configuration",
    "DatasetManager",
    "EvaluationMetrics",
    "FeatureExtractor",
    "ImagePreprocessor",
    "ModelTracer",
    "NumericalBenchmark",
    "PrivacyBenchmark",
    "ReportGenerator",
    "self_test",
]


def combine_reports(args: argparse.Namespace) -> None:
    from common.reports import ReportGenerator

    ReportGenerator.combine(args.inputs, args.output)


def self_test(seed: int) -> None:
    """Check core workflows on small synthetic inputs without leaving files."""
    import json
    from tempfile import TemporaryDirectory

    import numpy as np
    from PIL import Image

    from common.images import Configuration
    from common.reports import ReportGenerator
    from task1_data_reconstruction.benchmark import (
        PrivacyBenchmark,
        read_archive,
        synthetic_images,
    )
    from task2_model_tracer.tracer import (
        MODEL_CLASSES,
        FeatureExtractor,
        ModelTracer,
        demo_textures,
    )
    from task3_chimera.benchmark import NumericalBenchmark

    with TemporaryDirectory() as directory:
        root = Path(directory)
        config = Configuration(seed, 24)
        privacy = root / "privacy"
        PrivacyBenchmark.run(config, None, 4, 3, privacy)
        originals = read_archive(privacy / "paired-images.npz")["originals"]
        np.testing.assert_array_equal(originals, synthetic_images(4, config))
        with Image.open(privacy / "comparison.png") as comparison:
            comparison.verify()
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
        names, images, _ = zip(
            *demo_textures(1, Configuration(seed, tracer.IMAGE_SIZE)), strict=True
        )
        predictions = tracer.predict(
            names, np.stack([FeatureExtractor.transform(image) for image in images])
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
    logging.getLogger(__name__).info(
        "Self-test passed for privacy, tracer, chimera and report aggregation"
    )


class CommandLineInterface:
    """Route legacy subcommands to the independent challenge implementations."""

    @staticmethod
    def parser() -> argparse.ArgumentParser:
        parser = command_parser(__doc__)
        commands = parser.add_subparsers(dest="command", required=True)
        privacy_cli.add_run_arguments(
            commands.add_parser(
                "privacy", help="run the local image recovery baseline"
            ),
            public_source=True,
        )
        tracer_cli.add_train_arguments(
            commands.add_parser(
                "train-tracer", help="train, validate and save a tracer"
            ),
            local_dataset=True,
        )
        tracer_cli.add_predict_arguments(
            commands.add_parser(
                "predict-tracer", help="write tracer predictions as CSV"
            )
        )
        chimera_cli.add_arguments(
            commands.add_parser(
                "chimera", help="compare GEMM and prediction consistency"
            )
        )
        evaluation = commands.add_parser(
            "evaluate", help="evaluate local reconstructions or images"
        )
        targets = evaluation.add_subparsers(dest="target", required=True)
        privacy_cli.add_evaluate_arguments(
            targets.add_parser(
                "privacy", help="score reference and reconstruction pairs"
            )
        )
        tracer_cli.add_evaluate_arguments(
            targets.add_parser(
                "tracer", help="evaluate a checkpoint on a labeled dataset"
            )
        )
        privacy_cli.add_validate_arguments(
            commands.add_parser("validate-npz", help="validate a local image archive")
        )

        report = commands.add_parser("report", help="aggregate experiment JSON reports")
        report.add_argument("inputs", type=Path, nargs="+")
        report.add_argument(
            "--output", type=Path, default=Path("reports/combined.json")
        )
        report.set_defaults(handler=combine_reports)

        check = commands.add_parser(
            "self-test", help="run a small synthetic verification suite"
        )
        add_seed(check)
        check.set_defaults(handler=lambda args: self_test(args.seed))
        return parser

    @staticmethod
    def execute(args: argparse.Namespace) -> None:
        args.handler(args)

    @classmethod
    def main(cls, argv: Sequence[str] | None = None) -> int:
        return run_cli(cls.parser(), argv)


if __name__ == "__main__":
    raise SystemExit(CommandLineInterface.main())
else:
    # Preserve the original experiment imports for existing scripts.
    from common.images import Configuration, ImagePreprocessor, image_paths
    from common.reports import ReportGenerator as BaseReportGenerator
    from common.reports import summarize
    from task1_data_reconstruction.benchmark import (
        PrivacyBenchmark,
        diversity,
        public_images,
        read_archive,
        synthetic_images,
        write_archive,
        write_comparison,
    )
    from task2_model_tracer.tracer import (
        MODEL_CLASSES,
        FeatureExtractor,
        ModelTracer,
        classification_metrics,
        demo_textures,
        labeled_paths,
    )
    from task3_chimera.benchmark import NumericalBenchmark

    class DatasetManager:
        image_paths = staticmethod(image_paths)
        read_archive = staticmethod(read_archive)
        public_images = staticmethod(public_images)
        labeled_paths = staticmethod(labeled_paths)
        synthetic_images = staticmethod(synthetic_images)
        demo_textures = staticmethod(demo_textures)

    class EvaluationMetrics:
        summary = staticmethod(summarize)
        diversity = staticmethod(diversity)
        classification = staticmethod(classification_metrics)

    class ReportGenerator(BaseReportGenerator):
        archive = staticmethod(write_archive)
        comparison = staticmethod(write_comparison)
