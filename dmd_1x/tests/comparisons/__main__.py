"""Run optional scale comparisons and inspect the filtered parent cohort."""

import argparse

from dmd_1x.pipeline.dataset import CONFIGS
from dmd_1x.pipeline.early_filter import CONFIG


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m dmd_1x.tests.comparisons", description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    stages.add_parser("pilot", help="Run the 48-field comparison and build the review")
    stages.add_parser("review", help="Rebuild the blinded report from cached pilot masks")
    full = stages.add_parser("full", help="Measure the selected masks before component cleanup")
    full.add_argument("--config", required=True, choices=CONFIGS)
    full.add_argument("--from-reviewed-cache", action="store_true")
    args = parser.parse_args(argv)
    if args.stage == "full":
        from dmd_1x.pipeline.workflow import measure_segmentation
        from dmd_1x.visualizations import build_comparison

        if args.from_reviewed_cache and args.config != CONFIG:
            parser.error("The reviewed cache applies only to 4-2")
        measure_segmentation(args.config, from_cache=args.from_reviewed_cache)
        build_comparison(args.config)
        return
    if args.stage == "pilot":
        from dmd_1x.pipeline import fusion, segment

        segment.run()
        fusion.run()
    from .benchmark import build

    build()


if __name__ == "__main__":
    main()
