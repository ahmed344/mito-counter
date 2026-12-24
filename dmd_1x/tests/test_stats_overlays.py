"""Check overlay colours, cache repair and stale source detection on a tiny field."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2 as cv
import numpy as np
import tifffile

from dmd_1x.visualizations import stats_overlays as overlays


class OverlayTest(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.viewer = root / "fields"
        self.output = root / "out"
        self.output.mkdir()
        self.enterContext(patch.object(overlays.ds, "FIELDS", root / "labels"))
        self.enterContext(patch.object(overlays.ds, "SIZE", 32))
        self.enterContext(patch.object(overlays, "SIDE", 32))
        self.enterContext(patch.object(overlays, "THUMB", 16))
        labels = np.zeros((32, 32), dtype=np.uint16)
        labels[1:12, 1:12] = 2
        labels[16:27, 16:27] = 7
        mask = root / "labels/0001/labels_4-2.tif"
        mask.parent.mkdir(parents=True)
        tifffile.imwrite(mask, labels)
        self.profiles = [{"id": 2, "primary": ""}, {"id": 7, "primary": "edge"}]
        self.views = {"primary": {"count": 1, "raw_count": 2}}
        data = dict(id=1, profiles=self.profiles, views=self.views, labels=overlays.field_view._runs(labels))
        (self.viewer / "images").mkdir(parents=True)
        (self.viewer / "images/1.js").write_text(f"fieldData({json.dumps(data)});\n")
        self.assertTrue(cv.imwrite(str(self.viewer / "images/1.png"), np.full((32, 32), 90, dtype=np.uint8)))

    def field(self, saved):
        return overlays._field({"id": 1}, self.viewer, self.output, self.profiles, self.views, saved)

    def test_preview_keeps_background_and_repairs_corrupt_image(self):
        saved = self.field({})
        image = cv.imread(str(self.output / "0001_overlay.png"))
        self.assertEqual(list(image[0, 0]), [90, 90, 90])
        self.assertEqual(tuple(image[1, 1]), overlays.COLOURS[0])
        self.assertEqual(tuple(image[16, 16]), overlays.COLOURS[1])
        with patch.object(overlays, "_render", side_effect=AssertionError("unexpected redraw")):
            self.assertEqual(self.field(saved), saved)
        (self.output / "0001.jpg").write_bytes(b"broken")
        self.assertEqual(self.field(saved), saved)
        self.assertEqual(cv.imread(str(self.output / "0001.jpg")).shape, (16, 16, 3))

    def test_mismatched_measurements_override_cache(self):
        saved = self.field({})
        self.profiles[0]["primary"] = "nonowner"
        with self.assertRaisesRegex(ValueError, "eligibility"):
            self.field(saved)

    def test_mismatched_mask_is_rejected(self):
        saved = self.field({})
        tifffile.imwrite(overlays.ds.FIELDS / "0001/labels_4-2.tif", np.zeros((32, 32), dtype=np.uint16))
        with self.assertRaisesRegex(ValueError, "mask mismatch"):
            self.field(saved)
