"""Counting input publication, review checks and optional article replay."""

import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from dmd_1x.__main__ import main
from dmd_1x.pipeline import dataset, expanded_review, prepare


class PreparationTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.raw = self.root / "RAW"
        self.raw.mkdir()
        self.out = self.root / "inputs"
        self.build = self.enterContext(
            patch.object(prepare, "build_inventory", return_value=[{"id": "1"}])
        )
        self.register = self.enterContext(
            patch.object(prepare, "build_overlaps", return_value=[])
        )

    def test_cli_writes_only_two_tables_and_removes_cache(self):
        main(
            [
                "prepare",
                "--raw",
                str(self.raw),
                "--out",
                str(self.out),
                "--workers",
                "2",
            ]
        )
        self.assertEqual(self.build.call_args.args[0], self.raw)
        cache = self.build.call_args.args[1]
        self.assertFalse(cache.parent.exists())
        self.register.assert_called_once_with(self.build.return_value, cache, 2)
        self.assertCountEqual(
            [p.name for p in self.out.iterdir()], ["inventory.tsv", "overlaps.tsv"]
        )
        for name, columns in (
            ("inventory", prepare.INVENTORY_COLUMNS),
            ("overlaps", prepare.OVERLAP_COLUMNS),
        ):
            table = (self.out / f"{name}.tsv").read_bytes()
            self.assertTrue(table.startswith(("\t".join(columns) + "\n").encode()))
            self.assertNotIn(b"\r", table)

    def test_refuse_existing_paths_and_outputs_inside_raw(self):
        self.out.mkdir()
        saved = self.out / "inventory.tsv"
        saved.write_text("unchanged")
        with self.assertRaises(FileExistsError):
            prepare.prepare(self.raw, self.out)
        with self.assertRaisesRegex(ValueError, "outside RAW"):
            prepare.prepare(self.raw, self.raw / "subdir" / "inputs")
        with self.assertRaisesRegex(ValueError, "workers"):
            prepare.prepare(self.raw, self.root / "new", workers=0)
        self.assertEqual(saved.read_text(), "unchanged")
        self.assertFalse(list(self.raw.iterdir()))
        self.build.assert_not_called()

    def test_no_partial_output_after_registration_or_verification_failure(self):
        self.register.side_effect = ValueError("unusable frame")
        with self.assertRaisesRegex(ValueError, "unusable frame"):
            prepare.prepare(self.raw, self.out)
        self.register.side_effect = None
        with self.assertRaisesRegex(ValueError, "inventory.tsv"):
            prepare.prepare(self.raw, self.out, verify=True)
        self.assertEqual(list(self.root.iterdir()), [self.raw])

    def test_archive_lookup_and_one_way_projection(self):
        self.out.mkdir()
        archive = self.out / "original.tsv"
        archive.write_text("original")
        compact = self.out / "inventory.tsv"
        self.assertEqual(dataset.inventory_path(self.out), compact)
        with patch.object(dataset, "ARCHIVED_INVENTORY", dataset.sha(archive)):
            self.assertEqual(dataset.inventory_path(self.out), archive)
            compact.write_text("edited")
            self.assertEqual(dataset.inventory_path(self.out), compact)
            self.assertFalse(
                dataset.inventory_matches(dataset.sha(compact), dataset.sha(archive))
            )
            self.assertTrue(
                dataset.inventory_matches(
                    dataset.COUNTING_INVENTORY, dataset.sha(archive)
                )
            )
            self.assertFalse(
                dataset.inventory_matches(
                    dataset.sha(archive), dataset.COUNTING_INVENTORY
                )
            )

    def test_review_and_snapshot_require_both_exact_tables(self):
        self.out.mkdir()
        inventory = self.out / "inventory.tsv"
        inventory.write_text("counting columns")
        links = self.out / "overlaps.tsv"
        links.write_text("registered fields")
        manifest = {
            "inventory": dataset.ARCHIVED_INVENTORY,
            "overlaps": dataset.sha(links),
        }
        protocol = self.out / "protocol.json"
        protocol.write_text(json.dumps(manifest))
        pack = self.out / expanded_review.PACK.name
        pack.write_text(
            json.dumps(
                {"inventory": manifest["inventory"], "protocol": dataset.sha(protocol)}
            )
        )
        with (
            patch.object(dataset, "COUNTING_INVENTORY", dataset.sha(inventory)),
            patch.object(dataset, "COUNTING_OVERLAPS", dataset.sha(links)),
            patch.object(expanded_review, "PACK_SHA", dataset.sha(pack)),
            patch.object(dataset, "SOURCE", self.out),
            patch.object(dataset, "INPUTS", self.out),
        ):
            for check in (
                prepare.verify_inputs,
                expanded_review.load_review,
                lambda _: dataset.snapshot(),
            ):
                check(self.out)
                for path in (inventory, links):
                    original = path.read_bytes()
                    path.write_bytes(original + b"\n")
                    with (
                        self.subTest(path=path.name, check=check),
                        self.assertRaises(ValueError),
                    ):
                        check(self.out)
                    path.write_bytes(original)


@unittest.skipUnless(
    os.getenv("DMD_1X_COUNT_STUDY"),
    "Set DMD_1X_COUNT_STUDY to the article study directory",
)
class ArticleCountTest(unittest.TestCase):
    def test_raw_to_counts_using_saved_masks(self):
        from dmd_1x.pipeline.analysis import analyze

        study = Path(os.environ["DMD_1X_COUNT_STUDY"])
        raw = study / "RAW"
        reference = study / "results/exact_feret/measurements"
        with TemporaryDirectory() as work:
            folder = Path(work) / "inputs"
            prepare.prepare(raw, folder, verify=True)
            fields, pairs = dataset.inventory(source=folder, raw=raw)
            out = Path(work) / "measurements"
            counts = analyze(fields, pairs, study / "Processed/fields", out, "4-2")
            self.assertEqual(counts["components"], 354)
            self.assertEqual(counts["raw_profiles"], 16308)
            self.assertEqual(counts["primary_profiles"], 11033)
            for name in (
                "measurements",
                "measurements_cleaned",
                "fields",
                "animals",
                "paired",
                "contrasts",
                "spatial",
            ):
                with self.subTest(table=name):
                    self.assertEqual(
                        dataset.sha(out / f"{name}.csv"),
                        dataset.sha(reference / f"{name}.csv"),
                    )
