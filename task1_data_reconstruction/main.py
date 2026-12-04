"""Run or score the local image reconstruction benchmark."""

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from common.cli import add_seed, bounded_int, command_parser, run_cli


def add_run_arguments(parser: argparse.ArgumentParser, *, public_source: bool) -> None:
    if public_source:
        parser.add_argument(
            "--source", type=Path, help="directory or NPZ of public images"
        )
    else:
        parser.set_defaults(source=None)
    parser.add_argument("--count", type=bounded_int(1, 1000), default=16)
    parser.add_argument("--downscale", type=bounded_int(2, 64), default=4)
    parser.add_argument("--size", type=bounded_int(8, 1024), default=64)
    add_seed(parser)
    parser.add_argument("--output", type=Path, default=Path("reports/privacy"))
    parser.set_defaults(handler=run)


def add_evaluate_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "archive", type=Path, help="NPZ of synthetic or public image pairs"
    )
    parser.add_argument("--size", type=bounded_int(8, 1024), default=64)
    add_seed(parser)
    parser.add_argument(
        "--output", type=Path, default=Path("reports/privacy-evaluation")
    )
    parser.set_defaults(handler=evaluate)


def add_validate_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("archive", type=Path)
    parser.set_defaults(handler=validate)


def run(args: argparse.Namespace) -> None:
    from common.images import Configuration
    from task1_data_reconstruction.benchmark import PrivacyBenchmark

    PrivacyBenchmark.run(
        Configuration(args.seed, args.size),
        args.source,
        args.count,
        args.downscale,
        args.output,
    )


def evaluate(args: argparse.Namespace) -> None:
    from common.images import Configuration
    from task1_data_reconstruction.benchmark import PrivacyBenchmark, read_archive

    arrays = read_archive(args.archive)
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


def validate(args: argparse.Namespace) -> None:
    from task1_data_reconstruction.benchmark import read_archive

    arrays = read_archive(args.archive)
    print(json.dumps({key: list(value.shape) for key, value in arrays.items()}))


def main(argv: Sequence[str] | None = None) -> int:
    parser = command_parser(
        "Evaluate reconstruction on synthetic or public images. Defaults to demo."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    add_run_arguments(
        commands.add_parser("demo", help="run a seeded synthetic demo"),
        public_source=False,
    )
    add_run_arguments(
        commands.add_parser("reconstruct", help="reconstruct public images"),
        public_source=True,
    )
    add_evaluate_arguments(
        commands.add_parser("evaluate", help="score reference and reconstruction pairs")
    )
    add_validate_arguments(
        commands.add_parser("validate-npz", help="validate an image archive")
    )
    return run_cli(parser, argv, default_command="demo")


if __name__ == "__main__":
    raise SystemExit(main())
