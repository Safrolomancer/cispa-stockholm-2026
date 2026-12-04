"""Train, evaluate or run inference with the local provenance classifier."""

import argparse
from collections.abc import Sequence
from pathlib import Path

from common.cli import add_seed, bounded_int, command_parser, probability, run_cli


def add_train_arguments(
    parser: argparse.ArgumentParser, *, local_dataset: bool
) -> None:
    if local_dataset:
        parser.add_argument(
            "--dataset", type=Path, help="root of locally labeled image folders"
        )
    else:
        parser.set_defaults(dataset=None)
    parser.add_argument("--count", type=bounded_int(4, 1000), default=12)
    parser.add_argument("--ood-quantile", type=probability, default=0.95)
    add_seed(parser)
    parser.add_argument("--output", type=Path, default=Path("reports/tracer"))
    parser.set_defaults(handler=train)


def add_evaluate_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("dataset", type=Path, help="held-out labeled image folders")
    parser.add_argument(
        "--output", type=Path, default=Path("reports/tracer-evaluation")
    )
    parser.set_defaults(handler=evaluate)


def add_predict_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("images", type=Path, help="image file or directory of images")
    parser.add_argument("--output", type=Path, default=Path("reports/predictions.csv"))
    parser.set_defaults(handler=predict)


def train(args: argparse.Namespace) -> None:
    from task2_model_tracer.tracer import ModelTracer

    ModelTracer.train(
        args.dataset, args.seed, args.count, args.ood_quantile, args.output
    )


def evaluate(args: argparse.Namespace) -> None:
    from task2_model_tracer.tracer import ModelTracer

    tracer = ModelTracer.load(args.checkpoint)
    names, features, labels = ModelTracer.load_labeled(args.dataset)
    tracer.evaluate(
        names, features, labels, args.output, "user-supplied labeled images", {}
    )


def predict(args: argparse.Namespace) -> None:
    from common.reports import ReportGenerator
    from task2_model_tracer.tracer import ModelTracer

    tracer = ModelTracer.load(args.checkpoint)
    names, features = tracer.load_unlabeled(args.images)
    ReportGenerator.csv(args.output, tracer.predict(names, features))


def main(argv: Sequence[str] | None = None) -> int:
    parser = command_parser(
        "Classify image provenance with local data. Defaults to demo."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    add_train_arguments(
        commands.add_parser("demo", help="train and evaluate on synthetic textures"),
        local_dataset=False,
    )
    add_train_arguments(
        commands.add_parser("train", help="train, validate and save a tracer"),
        local_dataset=True,
    )
    add_evaluate_arguments(
        commands.add_parser("evaluate", help="score a checkpoint on labeled images")
    )
    add_predict_arguments(
        commands.add_parser("predict", help="write tracer predictions as CSV")
    )
    return run_cli(parser, argv, default_command="demo")


if __name__ == "__main__":
    raise SystemExit(main())
