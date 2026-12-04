"""Run the numerical robustness benchmark on seeded inputs."""

import argparse
from collections.abc import Sequence
from pathlib import Path

from common.cli import add_seed, bounded_int, command_parser, run_cli


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--sizes", type=bounded_int(8, 4096), nargs="+", default=[64, 256]
    )
    parser.add_argument("--repeats", type=bounded_int(1, 1000), default=5)
    add_seed(parser)
    parser.add_argument(
        "--openblas-library", type=Path, help="32-bit OpenBLAS CBLAS library"
    )
    parser.add_argument("--blis-library", type=Path, help="32-bit BLIS CBLAS library")
    parser.add_argument("--output", type=Path, default=Path("reports/chimera"))
    parser.set_defaults(handler=run)


def run(args: argparse.Namespace) -> None:
    from task3_chimera.benchmark import NumericalBenchmark

    NumericalBenchmark.run(
        args.seed,
        args.sizes,
        args.repeats,
        args.output,
        args.openblas_library,
        args.blis_library,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = command_parser(
        "Compare precision and BLAS backends on seeded operands. Defaults to demo."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    add_arguments(
        commands.add_parser("demo", help="compare GEMM and prediction consistency")
    )
    return run_cli(parser, argv, default_command="demo")


if __name__ == "__main__":
    raise SystemExit(main())
