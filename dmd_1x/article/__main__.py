"""Reproduce the two article tables and optionally the figures."""

import argparse
import subprocess
import sys
from pathlib import Path

from . import tables


def run_module(name, *args):
    subprocess.run(
        [sys.executable, "-B", "-m", f"dmd_1x.article.{name}", *args], check=True
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--draws", type=Path, help="directory with the seven response-scale NPZ files"
    )
    source.add_argument(
        "--chains", type=Path, help="reconstruct the draws from the saved model chains"
    )
    source.add_argument(
        "--refit", action="store_true", help="sample all seven models again on CPU"
    )
    parser.add_argument(
        "--width",
        type=Path,
        help="override the earlier width in --draws with corrected Minimum_Feret_Diameter.npz",
    )
    parser.add_argument(
        "--out", type=Path, required=True, help="new directory for the results"
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="require both CSVs to match the corrected manuscript byte for byte",
    )
    parser.add_argument(
        "--measurements",
        type=Path,
        help="corrected directory containing fields.csv and measurements_cleaned.csv",
    )
    parser.add_argument("--study", type=Path, default=Path("data/DMD_1X"))
    parser.add_argument(
        "--supplement", action="store_true", help="render the five forest plots"
    )
    parser.add_argument(
        "--main",
        action="store_true",
        help="render the main figures using the study images",
    )
    parser.add_argument("--artwork", type=Path, help="original artwork for Figure 1")
    args = parser.parse_args(argv)
    if args.width and not args.draws:
        parser.error("--width only overrides a saved file in --draws")
    if args.artwork and not args.main:
        parser.error("use --artwork with --main")
    if args.refit and args.verify:
        parser.error(
            "use --verify for archived draws or chains only. New Monte Carlo draws can differ"
        )
    if (args.main or not args.draws) and not args.measurements:
        parser.error("supply --measurements for model runs or the main figures")
    out = args.out
    if out.exists():
        parser.error(f"{out} exists. Choose a new directory")
    try:
        if args.draws:
            draws = args.draws
        else:
            chain_args = ["--chains", args.chains] if args.chains else []
            run_module(
                "models",
                "--measurements",
                args.measurements,
                "--out",
                out / "models",
                *chain_args,
            )
            draws = out / "models" / "draws"
        groups, contrasts = tables.build_tables(draws, args.width)
        out.mkdir(parents=True, exist_ok=not args.draws)
        tables.write_tables(out, groups, contrasts)
        print(
            f"Wrote {len(groups)} group estimates and {len(contrasts)} contrasts to {out}",
            flush=True,
        )
        if args.verify:
            tables.verify(out)
            print("Both article CSVs match the corrected release.", flush=True)
        if args.supplement:
            run_module(
                "figures.supplement",
                "--input",
                out / "Supplementary_values.csv",
                "--output",
                out / "supplement",
            )
        if args.main:
            artwork = ["--artwork", args.artwork] if args.artwork else []
            run_module(
                "figures.main",
                "--tables",
                out,
                "--measurements",
                args.measurements,
                "--study",
                args.study,
                "--output",
                out / "main",
                *artwork,
            )
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
