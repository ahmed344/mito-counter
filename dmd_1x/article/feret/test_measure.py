"""Small CPU-only checks independent of the study files."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import tifffile

from dmd_1x.pipeline.dataset import read_table, write_table
from minimum_feret import compute_minimum_feret_diameter

from . import measure


class FeretReplayTest(unittest.TestCase):
    def test_support_lines_for_triangle_and_collinear_points(self):
        triangle = np.tri(5, 5, dtype=np.uint8)
        self.assertAlmostEqual(measure.reference_width(triangle), 4 / np.sqrt(2))
        self.assertEqual(measure.reference_width(np.eye(6)), 0.0)
        self.assertAlmostEqual(
            measure.reference_width(triangle), compute_minimum_feret_diameter(triangle)
        )

    def test_legacy_profile_and_source_protection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            case = root / "study/Processed/fields/0001"
            case.mkdir(parents=True)
            out = root / "new"
            (out / "per_field").mkdir(parents=True)
            (case / "input.json").write_text('{"id": 1, "nm": 2.5}')
            labels = np.zeros((10, 10), dtype=np.uint16)
            y, x = np.indices((4, 5))
            labels[1:5, 2:7] = (x + 2 * y <= 6) * 7
            tifffile.imwrite(case / "labels_4-2.tif", labels)
            metrics = case / "metrics_4-2.csv"
            record = {"Id": "7", "Area": "14", "Minimum_Feret_Diameter": "3.00"}
            write_table(metrics, [record])
            with patch.object(measure, "SHAPE", labels.shape):
                rows, _ = measure.field(1, study=root / "study", out=out)
                self.assertEqual(rows[0][:4], (1, 7, 2.5, 14))
                updated = read_table(out / "per_field/0001" / metrics.name)[0]
                self.assertAlmostEqual(
                    float(updated["Minimum_Feret_Diameter"]), 6 / np.sqrt(5)
                )
                self.assertEqual(read_table(metrics), [record])
                write_table(metrics, [{**record, "Minimum_Feret_Diameter": "4.00"}])
                with self.assertRaisesRegex(ValueError, "legacy width"):
                    measure.field(1, study=root / "study", out=out)

    def test_output_must_be_new_and_separate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            study = root / "study"
            study.mkdir()
            existing = root / "prior"
            existing.mkdir()
            for dest in (existing, study / "results/new"):
                with self.subTest(dest=dest), contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit) as stopped:
                        measure.main(["--study", str(study), "--out", str(dest)])
                    self.assertEqual(stopped.exception.code, 2)
            self.assertFalse((study / "results").exists())

    def test_reference_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out, ref = root / "out", root / "reference"
            out.mkdir()
            ref.mkdir()
            (out / "example.csv").write_text("1")
            (ref / "example.csv").write_text("2")
            with self.assertRaisesRegex(ValueError, "reference mismatch"):
                measure.verify(out, ref)


if __name__ == "__main__":
    unittest.main()
