"""Command-line interface for pinnbench."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from pinnbench import __version__

EXPERIMENTS: dict[str, str] = {
    "burgers": "1D Burgers' equation (Raissi et al., 2019) [P1]",
    "convection": "1D Convection equation (PINNsFormer, ICLR 2024) [P2]",
    "reaction": "1D Reaction equation (PINNsFormer, ICLR 2024) [P2]",
    "navier_stokes": "2D Navier-Stokes equation (PINNsFormer, ICLR 2024) [P2]",
}


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="pinnbench",
        description="Verifiable, benchmarked Physics-Informed Neural Networks.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser(
        "list",
        help="List registered benchmark experiments.",
    )

    reproduce_parser = subparsers.add_parser(
        "reproduce",
        help="Run a benchmark reproduction experiment.",
    )
    reproduce_parser.add_argument(
        "experiment",
        choices=sorted(EXPERIMENTS),
        help="Name of the benchmark experiment to reproduce.",
    )
    reproduce_parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Optional path to a YAML config file overriding defaults.",
    )
    reproduce_parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional random seed override.",
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the ``pinnbench`` CLI."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "list":
        for name, description in sorted(EXPERIMENTS.items()):
            print(f"{name:<15} {description}")
        return 0

    if args.command == "reproduce":
        print(
            f"Experiment '{args.experiment}' is registered but not implemented yet "
            f"({EXPERIMENTS[args.experiment]})."
        )
        return 1

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
