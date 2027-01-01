"""DMD 1× TEM analysis for the corrected 498-field cohort."""

import argparse
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m dmd_1x", description=__doc__)
    cmd = parser.add_subparsers(dest="stage", required=True)
    prep = cmd.add_parser("prepare", help="Inventory the DM3s and register fields within each sample")
    prep.add_argument("--raw", type=Path, help="Raw DM3 directory (default: data/DMD_1X/RAW)")
    prep.add_argument("--out", type=Path, help="New directory (default: data/DMD_1X/results/inputs)")
    prep.add_argument("--workers", type=int, default=4, help="Parallel CPU workers")
    prep.add_argument("--verify", action="store_true", help="Require both tables to match the study")
    run = cmd.add_parser("run", help="Segment, filter, clean, measure, validate and build reports")
    run.add_argument(
        "--from-reviewed-cache",
        action="store_true",
        help="Use verified original source masks instead of GPU inference for missing fields",
    )
    clean = cmd.add_parser("clean", help="Recompute final results from existing filtered parents")
    for stage in (run, clean):
        stage.add_argument(
            "--no-reports", action="store_true", help="Skip HTML and image rendering"
        )
    cmd.add_parser("validate", help="Check the final measurements without writing any files")
    cmd.add_parser("report", help="Rebuild the cohort and component reports from existing results")
    stats = cmd.add_parser("stats", help="Fit, validate and plot the corrected DMD comparison grid")
    stats.add_argument("--preview", action="store_true", help="Stop after the first 20 comparisons")
    stats.add_argument("--reports-only", action="store_true", help="Use verified traces without sampling")
    stats.add_argument("--check-flagged", action="store_true",
                       help="Independently check further mixing warnings and ≥0.1%% divergent draws")
    args = parser.parse_args(argv)

    if args.stage == "prepare":
        from .pipeline.prepare import prepare

        try:
            prepare(args.raw, args.out, workers=args.workers, verify=args.verify)
        except (OSError, ValueError) as error:
            prep.error(str(error))
        return

    if args.stage == "stats":
        from .pipeline import stats_run

        stats_run.main(preview=args.preview, reports_only=args.reports_only, check_flagged=args.check_flagged)
        return

    if args.stage == "validate":
        from .pipeline import validate_full

        validate_full.main([])
        return
    if args.stage in ("run", "clean"):
        from .pipeline import workflow

        workflow.run(
            from_cache=getattr(args, "from_reviewed_cache", False),
            reuse_filtered=args.stage == "clean",
        )
        if args.no_reports:
            return

    from .visualizations import build_reports

    build_reports(include_filtered=args.stage != "clean")


if __name__ == "__main__":
    main()
