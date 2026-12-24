"""Orchestrate the reviewed segmentation and its field and cohort measurements."""

import json

from . import early_filter
from .dataset import BASELINE, INPUTS, RESULTS, TESTS, inventory, save_json, sha


def measure_segmentation(config=early_filter.CONFIG, *, from_cache=False):
    """Measure the filtered parents before cleanup, or a separately selected comparison."""
    from . import expanded_review, fusion, segment
    from .analysis import analyze
    from .fragment_qc import audit_fragments
    from .validate_full import validate

    selection = {
        "config": config,
        "pilot": json.loads((INPUTS / "review_key.json").read_text())["run"],
        "protocol": sha(INPUTS / "protocol.json"),
    }
    if config == early_filter.CONFIG:
        pack = expanded_review.load_review()
        selection["early_filter"] = {k: pack[k] for k in ("mode", "removed", "run")}
        selection["early_filter"]["sha256"] = expanded_review.PACK_SHA
        processed, out = early_filter.ACTIVE, early_filter.OUTPUT
    else:
        processed, out = BASELINE, TESTS / "measurements" / config

    segment.run(config, from_cache=from_cache)
    fusion.run(config)
    rows, pairs = inventory()
    save_json(out / "selection.json", selection)
    diagnostics = analyze(rows, pairs, processed, out, config)
    if "early_filter" in selection:
        diagnostics["early_filter"] = selection["early_filter"]
        save_json(out / "diagnostics.json", diagnostics)
    save_json(out / "validation.json", validate(RESULTS, config, folder=out))
    audit_fragments(processed, out, config)
    print(f"Measured {diagnostics['primary_profiles']} primary profiles in {out}", flush=True)


def run(*, from_cache=False, reuse_filtered=False):
    """Apply the selected 4× + 2× protocol, then remeasure retained components."""
    from . import cleanup

    if not reuse_filtered:
        measure_segmentation(from_cache=from_cache)
    cleanup.run()
    print(f"Final measurements in {cleanup.OUTPUT}", flush=True)
