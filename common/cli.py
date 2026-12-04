"""Argument validation and error reporting shared by the entry points."""

import argparse
import logging
import sys
import zipfile
from collections.abc import Callable, Sequence

LOG = logging.getLogger(__name__)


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


def add_seed(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--seed", type=bounded_int(0, 2**32 - 1), default=18)


def command_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=description,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--verbose", action="store_true", help="show debug logging")
    return parser


def run_cli(
    parser: argparse.ArgumentParser,
    argv: Sequence[str] | None = None,
    *,
    default_command: str | None = None,
) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if default_command and arguments in ([], ["--verbose"]):
        arguments.append(default_command)
    args = parser.parse_args(arguments)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(message)s",
    )
    try:
        args.handler(args)
    except (EOFError, OSError, ValueError, RuntimeError, zipfile.BadZipFile) as exc:
        if args.verbose:
            LOG.exception("Research command failed")
        else:
            LOG.error("%s", exc)
        return 1
    if hasattr(args, "output"):
        LOG.info("Wrote %s", args.output)
    return 0
