"""Command-line interface for pinnbench."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from pinnbench import __version__
from pinnbench.benchmarks import run_burgers_reproduction, run_convection_reproduction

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
    reproduce_parser.add_argument(
        "--output-csv",
        type=str,
        default=None,
        help="Optional CSV path to append experiment metrics.",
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
        if args.experiment == "burgers":
            summary = run_burgers_reproduction(
                config_path=args.config,
                seed=args.seed,
                output_csv=args.output_csv,
                verbose=True,
            )
            print("1D Burgers' Equation Reproduction (Raissi et al., 2019)")
            print(f"  Adam final loss  : {summary['adam_final_loss']:.3e}")
            print(f"  L-BFGS final loss: {summary['lbfgs_final_loss']:.3e}")
            print(f"  Relative L2 error: {summary['relative_l2']:.4e}  (paper: 6.7e-04)")
            print(f"  L_inf error      : {summary['l_inf']:.4e}")
            print(f"  rRMSE            : {summary['rrmse']:.4e}")
            print(f"  rMAE             : {summary['rmae']:.4e}")
            print(f"  Wall-clock time  : {summary['wall_time_s']:.2f} s")
            return 0

        if args.experiment == "convection":
            summary = run_convection_reproduction(
                config_path=args.config,
                seed=args.seed,
                output_csv=args.output_csv,
                verbose=True,
            )
            print("1D Convection Equation Reproduction (PINNsFormer, ICLR 2024)")
            print(f"  Adam final loss  : {summary['adam_final_loss']:.3e}")
            print(f"  L-BFGS final loss: {summary['lbfgs_final_loss']:.3e}")
            print(f"  rRMSE            : {summary['rrmse']:.4e}  (paper PINNsFormer: 0.027)")
            print(f"  rMAE             : {summary['rmae']:.4e}")
            print(f"  Relative L2 error: {summary['relative_l2']:.4e}")
            print(f"  L_inf error      : {summary['l_inf']:.4e}")
            print(f"  Wall-clock time  : {summary['wall_time_s']:.2f} s")
            return 0

        print(
            f"Experiment '{args.experiment}' is registered but not implemented yet "
            f"({EXPERIMENTS[args.experiment]})."
        )
        return 1

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
