"""Offline field explorer checks with small synthetic inputs and optional Chromium."""

import base64
import csv
import json
import tempfile
import unittest
from pathlib import Path

import cv2 as cv
import numpy as np
import tifffile

from dmd_1x.visualizations.field_view import _runs, build_fields

try:
    from playwright.sync_api import sync_playwright
except ImportError:
    sync_playwright = None


def _csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


class FieldTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.site = root / "explorer"
        fields, summaries = [], []
        for i, comp in enumerate(["SS", "IMF", "IMF"], 1):
            folder = root / f"{i:04d}"
            folder.mkdir()
            fields.append(
                {"group": "TA_WT", "number": "1", "compartment": comp, "id": str(i), "nm": "2.18"}
            )
            labels = np.zeros((128, 128), dtype=np.uint16)
            if i == 1:
                labels[45:85, 46:74] = 511
                (folder / "tissue.json").write_text('{"flags":["ambiguous_border"]}')
            tifffile.imwrite(folder / "labels_4.tif", labels)
            tifffile.imwrite(folder / "native.tif", np.full(labels.shape, 127, dtype=np.uint8))
            cv.imwrite(str(folder / "tissue.png"), np.full(labels.shape, 255, dtype=np.uint8))
            for view in ("primary", "sensitivity"):
                count = int(i == 1 and view == "primary")
                summaries.append(
                    {
                        "field_id": i,
                        "view": view,
                        "area_um2": 5,
                        "density": count / 5,
                        "fraction": count * 0.01,
                        "raw_count": int(i == 1),
                        "count": count,
                    }
                )
        pairs = [{"a": "1", "b": "2", "affine": "1,0,-12,0,1,0"}]
        _csv(
            root / "measurements.csv",
            [
                {
                    "candidate": "4",
                    "nm": 2.18,
                    "Id": 511,
                    "field_id": 1,
                    "x_px": 59.5,
                    "y_px": 64.5,
                    "Area": 1120,
                    "Minimum_Feret_Diameter": 28,
                    "owner": 1,
                    "owner_support": 1,
                    "exclusion": "",
                    "sensitivity_exclusion": "mixed",
                },
            ],
        )
        _csv(root / "fields.csv", summaries)
        build_fields(fields, pairs, root, root, self.site, "4")

    def test_exact_native_and_profile_runs(self):
        assets = self.site / "images"
        self.assertTrue((cv.imread(str(assets / "1.png"), 0) == 127).all())
        payload = json.loads((assets / "1.js").read_text().removeprefix("fieldData(").strip()[:-2])
        runs = np.frombuffer(base64.b64decode(payload["labels"]), dtype="<u2").reshape(-1, 4)
        np.testing.assert_array_equal(runs[:, 0], np.arange(45, 85))
        np.testing.assert_array_equal(runs[:, 1:], [[46, 28, 511]] * 40)
        self.assertEqual(payload["direct"], [2])
        self.assertEqual(_runs(np.zeros((8, 8), np.uint16)), "")

    @unittest.skipIf(sync_playwright is None, "Install optional Playwright tooling for UI checks")
    def test_navigation_and_overlays(self):
        with sync_playwright() as pw:
            browser = pw.chromium.launch()
            page = browser.new_page(viewport={"width": 1280, "height": 780})
            page.set_default_timeout(5000)
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.goto((self.site / "index.html").as_uri() + "#1")
            page.wait_for_selector('body[data-loaded="1"]')
            self.assertEqual(page.inner_text("#counts"), "1 / 1")
            page.click("#canvas")
            self.assertIn("#511", page.inner_text("#detail"))
            page.click("#sensitivity")
            self.assertIn("SS–IMF overlap", page.inner_text("#detail"))
            self.assertEqual(page.inner_text("#counts"), "0 / 1")
            page.select_option("#filter", "kept")
            self.assertIn("No matching profiles", page.inner_text("#profiles"))
            page.click("#native")
            self.assertEqual(page.get_attribute("#native", "aria-pressed"), "true")
            page.uncheck("#ownership")
            self.assertEqual(page.get_attribute("#native", "aria-pressed"), "false")
            page.click("#links a")
            page.wait_for_selector('body[data-loaded="2"]')
            page.click("#next")
            page.wait_for_selector('body[data-loaded="3"]')
            self.assertEqual(page.inner_text("#counts"), "0 / 0")
            page.select_option("#scope", "flagged")
            page.wait_for_selector('body[data-loaded="1"]')
            self.assertTrue(page.is_disabled("#next"))
            page.set_viewport_size({"width": 390, "height": 805})
            self.assertTrue(page.evaluate("document.documentElement.scrollWidth <= innerWidth"))
            self.assertEqual(errors, [])
            browser.close()


if __name__ == "__main__":
    unittest.main()
