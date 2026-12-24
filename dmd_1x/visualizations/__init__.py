"""Offline DMD reports, field viewers and fibre-mask contact sheets."""


def build_comparison(config):
    """Render a field viewer for the pre-cleanup masks or another scale choice."""
    from dmd_1x.pipeline import early_filter
    from dmd_1x.pipeline.dataset import BASELINE, TESTS, VIEW, inventory

    from .cohort import build_report
    from .field_view import build_fields
    from .margin_sheet import build_sheets

    if config == early_filter.CONFIG:
        processed, tables = early_filter.ACTIVE, early_filter.OUTPUT
        name = f"{config}-filtered"
    else:
        processed, tables = BASELINE, TESTS / "measurements" / config
        name = config
    dest = VIEW / "comparisons/cohort" / name
    fields, pairs = inventory()
    build_fields(fields, pairs, processed, tables, dest / "fields", config)
    build_sheets(fields, processed, dest / "qc", config)
    return build_report(tables, dest, config)


def build_reports(*, include_filtered=True):
    """Build the linked component and final cohort reports, including parent fields."""
    from dmd_1x.pipeline.early_filter import CONFIG

    from . import cohort, split_review

    if include_filtered:
        build_comparison(CONFIG)
    split_review.run()
    print(cohort.run(), flush=True)
