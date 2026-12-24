"""Verify optional fibre corrections without any study files."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import tifffile

from dmd_1x.pipeline import fusion
from dmd_1x.pipeline.coverage import tissue_mask
from dmd_1x.pipeline.dataset import sha


class ReviewedTissueTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = Path(tmp.name)
        self.row = {"id": "1", "compartment": "SS", "sha256": "d" * 64}
        self.meta = self.d / "reviewed_tissue.json"
        self.image = np.random.default_rng(42).normal(100, 8, (96, 96)).astype("float32")
        self.output = self.d / "tissue.png"

    def run_field(self):
        with (
            patch.object(fusion, "baseline_folder", return_value=self.d),
            patch.object(fusion, "raw_plane", return_value=self.image),
        ):
            return fusion.mask_field(self.row)

    def review(self, array, ext="png", **changes):
        p = self.d / ("reviewed_tissue." + ext)
        if ext == "png":
            self.assertTrue(cv2.imwrite(str(p), array))
        else:
            tifffile.imwrite(p, array)
        data = {
            "reviewed": True,
            "reviewer": "Reviewer",
            "reason": "Checked boundary",
            "dm3_sha256": self.row["sha256"],
            "mask_sha256": sha(p),
        }
        self.meta.write_text(json.dumps({**data, **changes}))
        return p

    def test_persistence_and_restore(self):
        auto = self.run_field()
        np.testing.assert_array_equal(cv2.imread(str(self.output), 0) > 0, tissue_mask(self.image))
        original = self.output.read_bytes()
        mask = np.ones(self.image.shape, "uint8")
        mask[:25] = 0
        p = self.review(mask)
        for _ in range(2):
            result = self.run_field()
            np.testing.assert_array_equal(cv2.imread(str(self.output), 0), 255 * mask)
            self.assertEqual(result.keys(), auto.keys())
            self.assertEqual(result["mask_sha256"], sha(p))
            self.assertEqual(result["metadata_sha256"], sha(self.meta))
            self.assertEqual(result["tissue_sha256"], sha(self.output))
        p.unlink()
        self.meta.unlink()
        self.run_field()
        self.assertEqual(original, self.output.read_bytes())

    def test_tiff_exclusion(self):
        self.review(np.zeros(self.image.shape, "uint8"), "tiff")
        self.assertEqual(self.run_field()["excluded_fraction"], 1.0)
        self.assertFalse(cv2.imread(str(self.output), 0).any())

    def test_reject_invalid_review_before_overwriting(self):
        self.run_field()
        original = self.output.read_bytes()
        mask = np.full(self.image.shape, 255, "uint8")
        for edits in [
            {"reviewed": False},
            {"reviewer": " "},
            {"reason": ""},
            {"mask_sha256": "wrong"},
            {"dm3_sha256": "wrong"},
        ]:
            self.review(mask, **edits)
            with self.assertRaises(ValueError):
                self.run_field()
        for array in (mask[:9], mask - 1, np.dstack((mask, mask, mask))):
            self.review(array)
            with self.assertRaises(ValueError):
                self.run_field()
        self.meta.unlink()
        with self.assertRaises(ValueError):
            self.run_field()
        self.review(mask, "tif")
        with self.assertRaises(ValueError):
            self.run_field()
        self.assertEqual(self.output.read_bytes(), original)
