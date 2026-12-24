"""Regression tests for the default cohort and the optional comparison paths."""

import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from dmd_1x import visualizations
from dmd_1x.__main__ import main
from dmd_1x.pipeline import (
    analysis,
    cleanup,
    dataset,
    early_filter,
    expanded_review,
    fragment_qc,
    fusion,
    segment,
    validate_full,
    workflow,
)


class WorkflowTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(redirect_stdout(StringIO()))

    def test_run_filters_before_cleaning_and_publishing(self):
        stages = []
        with (
            patch.object(
                workflow,
                "measure_segmentation",
                side_effect=lambda **kw: stages.append(("filter", kw)),
            ),
            patch.object(cleanup, "run", side_effect=lambda: stages.append("clean")),
            patch.object(
                visualizations,
                "build_reports",
                side_effect=lambda **kw: stages.append(("reports", kw)),
            ),
        ):
            main(["run"])
        self.assertEqual(
            stages,
            [("filter", {"from_cache": False}), "clean", ("reports", {"include_filtered": True})],
        )

    def test_clean_can_reuse_parents_without_rendering(self):
        with (
            patch.object(workflow, "measure_segmentation") as measure,
            patch.object(cleanup, "run") as clean,
            patch.object(visualizations, "build_reports") as render,
        ):
            main(["clean", "--no-reports"])
        measure.assert_not_called()
        clean.assert_called_once_with()
        render.assert_not_called()

    def test_filtered_stage_writes_only_its_intermediate_tables(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        inputs = root / "inputs"
        inputs.mkdir()
        (inputs / "review_key.json").write_text('{"run": "pilot"}')
        (inputs / "protocol.json").write_text("{}")
        out = root / "intermediate/filtered"
        out.mkdir(parents=True)
        review = {"mode": "expanded", "removed": 293, "run": "review"}
        with (
            patch.object(workflow, "INPUTS", inputs),
            patch.object(workflow, "RESULTS", root),
            patch.object(workflow, "inventory", return_value=([], [])),
            patch.object(early_filter, "OUTPUT", out),
            patch.object(expanded_review, "load_review", return_value=review),
            patch.object(segment, "run") as segment_run,
            patch.object(fusion, "run") as fuse,
            patch.object(analysis, "analyze", return_value={"primary_profiles": 0}) as measure,
            patch.object(validate_full, "validate", return_value={"ok": True}) as validate,
            patch.object(fragment_qc, "audit_fragments"),
        ):
            workflow.measure_segmentation(from_cache=True)
        segment_run.assert_called_once_with("4-2", from_cache=True)
        fuse.assert_called_once_with("4-2")
        measure.assert_called_once_with([], [], early_filter.ACTIVE, out, "4-2")
        validate.assert_called_once_with(root, "4-2", folder=out)
        selection = json.loads((out / "selection.json").read_text())
        self.assertEqual(selection["early_filter"], {**review, "sha256": expanded_review.PACK_SHA})
        self.assertEqual(set(root.iterdir()), {inputs, root / "intermediate"})

    def test_validate_defaults_to_final_and_keeps_comparisons_separate(self):
        with patch.object(validate_full, "validate", return_value={}) as validate:
            main(["validate"])
            validate.assert_called_with(dataset.RESULTS, "4-2", folder=cleanup.OUTPUT)
            validate_full.main(["--filtered"])
            validate.assert_called_with(dataset.RESULTS, "4-2", folder=early_filter.OUTPUT)
            validate_full.main(["--baseline"])
            validate.assert_called_with(
                dataset.RESULTS, "4-2", folder=dataset.TESTS / "measurements/4-2"
            )
        self.assertEqual(cleanup.OUTPUT, dataset.RESULTS / "measurements")
        self.assertEqual(cleanup.PROCESSED, dataset.ROOT / "Processed/fields")
        self.assertFalse(early_filter.OUTPUT.is_relative_to(cleanup.OUTPUT))
        self.assertFalse(dataset.TESTS.is_relative_to(cleanup.OUTPUT))
