"""CPU-only synthetic tests for the repeat measurement and paired analysis."""

from __future__ import annotations

import csv
import json
import os
import unittest
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np
import tifffile
from skimage.measure import regionprops

from dmd_1x.pipeline import analysis as a
from dmd_1x.pipeline.coverage import geometry
from dmd_1x.visualizations.cohort import build_report


def read(path):
    with path.open(newline="") as src:
        return list(csv.DictReader(src))


def fixture(folder, field_id, labels, tissue):
    path = folder / f"{field_id:04d}"
    path.mkdir()
    tifffile.imwrite(path / "native.tif", (labels > 0).astype(np.uint8) * 125)
    tifffile.imwrite(path / "labels_4.tif", labels)
    sources = {str(p.label): {"source": 4, "votes": [4]} for p in regionprops(labels)}
    (path / "lineage_4.json").write_text(json.dumps({"objects": sources}))
    assert cv2.imwrite(str(path / "tissue.png"), tissue)
    with (path / "metrics_4.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, a.ORIGINAL)
        writer.writeheader()
        for p in regionprops(labels):
            writer.writerow(
                dict(
                    Id=p.label,
                    Centroid=str(p.centroid[::-1]),
                    Area=p.area,
                    Corrected_area=10,
                    Major_axis_length=p.axis_major_length,
                    Minor_axis_length=p.axis_minor_length,
                    Minimum_Feret_Diameter=6,
                    Elongation=2,
                    Circularity=0.7,
                    Solidity=0.8,
                    NND=999,
                    **{"3NND": 999, "5NND": 999},
                    Voronoi_Cell_Area=1,
                    Connected_parts=1,
                )
            )


class SpatialTest(unittest.TestCase):
    def test_registered_grid_matches_pointwise_rule(self):
        rng = np.random.default_rng(16)
        fields = [
            {"id": str(i), "group": "TA_WT", "number": "1", "compartment": c}
            for i, c in enumerate(("SS", "IMF", "IMF", "SS"), 1)
        ]
        masks = {i: rng.integers(0, 4, (120, 176), dtype=np.uint8) for i in range(1, 5)}
        for offset in (0, 0.125, 1.275, -3.1):
            pairs = [
                {"a": "1", "b": str(j), "affine": f"1,{0.002 * j},{offset * j},{-0.002 * j},1,2.1"}
                for j in (2, 3, 4)
            ]
            geom = geometry(fields, pairs)
            actual = a._mosaic(1, geom, masks)
            ref = a._mosaic(1, geom, masks, compiled=False)
            for left, right in zip(
                (*actual[:2], *actual[2].values()), (*ref[:2], *ref[2].values())
            ):
                np.testing.assert_array_equal(left, right)

    def test_cells_match_exhaustive_raster(self):
        rng = np.random.default_rng(42)
        mask = rng.random((49, 56)) > 0.2
        pts = rng.uniform([0, 0], [55, 48], size=(15, 2))
        xy = np.argwhere(mask)[:, ::-1]
        nearest = np.linalg.norm(xy[:, None] - pts, axis=2).argmin(axis=1)
        np.testing.assert_array_equal(
            a._voronoi(mask, pts), np.bincount(nearest, minlength=len(pts))
        )
        tied = np.array([[0, 2], [4, 2], [0, 2]])
        np.testing.assert_array_equal(a._voronoi(np.ones((5, 5), bool), tied), [7.5, 10, 7.5])

    def test_joins_boundaries_and_disconnected_regions(self):
        mask = np.ones((208, 208), bool)
        mask[:, 170:178] = False
        rows = [
            {"common_x_px": x, "common_y_px": 100, "field_id": i, "component": 1}
            for i, x in enumerate([90, 102, 168, 179], 1)
        ]
        samples = a._spatial(mask, np.array([0, 0]), rows, 0.01)
        self.assertAlmostEqual(rows[0]["nnd_um"], 0.12)
        self.assertAlmostEqual(rows[1]["nnd_um"], 0.12)
        self.assertIsNone(rows[2]["nnd_um"])
        self.assertIsNone(rows[3]["nnd_um"])
        self.assertNotEqual(rows[2]["window"], rows[3]["window"])
        self.assertAlmostEqual(sum(r["voronoi_um2"] for r in rows), mask.sum() * 0.0001)
        curve = list(a._curve(sum(samples.values())))
        self.assertEqual(curve[1]["ordered_pairs"], 2)
        self.assertEqual(curve[1]["annular_pairs"], 2)
        self.assertEqual(curve[1]["centres"], 2)
        self.assertIsNone(curve[-1]["ripley_l_um"])
        self.assertIsNone(curve[-1]["pair_correlation"])

    def test_triple_coverage_uses_all_covering_compartments(self):
        fields = [
            {"id": str(i), "group": "TA_WT", "number": "1", "compartment": c}
            for i, c in enumerate(("SS", "SS", "IMF"), 1)
        ]
        pairs = [{"a": "1", "b": str(i), "affine": "1,0,0,0,1,0"} for i in (2, 3)]
        masks = {i: np.full((32, 32), 3, np.uint8) for i in (1, 2, 3)}
        grid, _, counts = a._mosaic(1, geometry(fields, pairs), masks)
        np.testing.assert_array_equal(counts[1], [1024] * 4)
        self.assertEqual(counts[2].sum() + counts[3].sum(), 0)
        self.assertEqual(np.count_nonzero(grid == 5), 1024)


class CohortTest(unittest.TestCase):
    def test_complete_run_and_missing_output(self):
        with (
            TemporaryDirectory() as tmp,
            patch.object(a, "SHAPE", (96, 96)),
            patch.object(a, "FIELD_COUNT", 24),
        ):
            inputs, results = Path(tmp) / "processed", Path(tmp) / "results"
            inputs.mkdir()
            fields = []
            for i, (g, n, c) in enumerate(
                product(("EOM_WT", "TA_WT", "EOM_DMD", "TA_DMD"), "123", ("SS", "IMF")), 1
            ):
                fields.append(
                    {
                        "group": g,
                        "number": n,
                        "compartment": c,
                        "id": str(i),
                        "path": f"{i}.dm3",
                        "nm": "10",
                    }
                )
                labels = np.zeros(a.SHAPE, np.uint16)
                tissue = np.full(a.SHAPE, 255 if i != 3 else 0, np.uint8)
                if i == 1:
                    labels[55:65, 38:71] = 3  # inside SS, mixed
                    labels[0:10, 7:40] = 7  # touches actual border
                elif i == 2:
                    labels[15:25, 4:37] = 1  # missed in closer SS
                    labels[55:65, 55:88] = 2  # retained, outside mixed area
                fixture(inputs, i, labels, tissue)
            pairs = [{"a": "1", "b": "2", "affine": "1,0,-10,0,1,0"}]
            missing = inputs / "0024" / "metrics_4.csv"
            missing.rename(missing.with_suffix(".missing"))
            with self.assertRaises(FileNotFoundError):
                a.analyze(fields, pairs, inputs, results, "4")
            missing.with_suffix(".missing").rename(missing)
            report = a.analyze(fields, pairs, inputs, results, "4")
            self.assertEqual(report["raw_profiles"], 4)
            self.assertEqual(report["primary_profiles"], 2)
            self.assertEqual(report["exclusions"], {"owner_miss": 1, "edge": 1})
            self.assertEqual(report["no_unique_tissue"], [3])
            raw = read(results / "measurements.csv")
            self.assertEqual(len(raw), 4)
            self.assertEqual(raw[2]["owner"], "1")
            self.assertEqual(raw[2]["owner_hit"], "0")
            self.assertEqual(raw[0]["NND"], "999")
            rows = read(results / "measurements_cleaned.csv")
            self.assertEqual(len(rows), 5)
            self.assertTrue(all(not r["nnd_um"] for r in rows))
            fields_out = {(r["view"], int(r["field_id"])): r for r in read(results / "fields.csv")}
            self.assertEqual(fields_out["primary", 3]["density"], "")
            self.assertEqual(float(fields_out["primary", 4]["density"]), 0)
            for i in (1, 2):
                primary, sens = fields_out["primary", i], fields_out["sensitivity", i]
                self.assertEqual(int(primary["owned_tissue_px"]), 68 * 96)
                self.assertEqual(int(sens["owned_tissue_px"]), 40 * 96)
                self.assertAlmostEqual(float(primary["density"]), 1 / (68 * 96 * 0.0001))
                self.assertEqual(int(sens["lost_count"]), int(i == 1))
            animals = read(results / "animals.csv")
            self.assertEqual(len(animals), 60)
            pooled = next(
                r
                for r in animals
                if r["rat"] == "WT_S1" and r["muscle"] == "EOM" and r["view"] == "pooled"
            )
            self.assertEqual(int(pooled["count"]), 2)
            self.assertAlmostEqual(float(pooled["area_um2"]), 136 * 96 * 0.0001)
            # Foreground covers only pixels seen by the owner. Edge foreground
            # remains measurable even when the shape is incomplete.
            self.assertAlmostEqual(float(pooled["fraction"]), (300 + 330 + 330 + 90) / (136 * 96))
            paired = read(results / "paired.csv")
            self.assertEqual(len(paired), len(a.METRICS) * 5 * 6)
            dashboard = build_report(results, results / "visualizations" / "cohort", "4")
            self.assertIn('"fields":24', dashboard.read_text())
            self.assertNotIn("__COHORT_DATA__", dashboard.read_text())
            if os.environ.get("DMD_COHORT_BROWSER_TEST") == "1":
                from dmd_1x.visualizations.field_view import build_fields

                build_fields(fields, pairs, inputs, results, dashboard.parent / "fields", "4")
                self.check_browser(dashboard)
            with self.assertRaises(ValueError):
                build_report(results, dashboard.parent, "4-2")
            with (results / "measurements_cleaned.csv").open("a") as out:
                out.write((results / "measurements_cleaned.csv").read_text().splitlines()[1] + "\n")
            with self.assertRaisesRegex(ValueError, "disagrees with field"):
                build_report(results, dashboard.parent, "4")

    def check_browser(self, dashboard):
        from playwright.sync_api import sync_playwright

        with sync_playwright() as pw:
            browser = pw.chromium.launch(headless=True, args=["--disable-gpu"])
            page = browser.new_page(viewport={"width": 1440, "height": 1050})
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.goto(dashboard.resolve().as_uri())
            self.assertEqual(page.locator("#rats tbody tr").count(), 6)
            self.assertEqual(page.locator("#effects tbody tr").count(), 3)
            self.assertTrue(page.locator("#mixed").is_disabled())
            page.select_option("#compartment", "SS")
            self.assertFalse(page.locator("#mixed").is_disabled())
            self.assertIn("1.532", page.locator("#rats tbody tr").first.inner_text())
            page.click("#switchView")
            self.assertTrue(page.locator("#mixed").is_checked())
            self.assertIn("0.000", page.locator("#rats tbody tr").first.inner_text())
            page.select_option("#metric", "fraction")
            self.assertIn("Mitochondrial", page.locator("#measureTitle").inner_text())
            page.locator("#sampling a").first.click()
            self.assertEqual(page.locator("#fieldTable tbody tr").count(), 1)
            self.assertEqual(
                page.locator("#fieldTable a").first.get_attribute("href"), "fields/index.html#1"
            )
            page.click("#reset")
            page.select_option("#compartment", "pooled")
            self.assertEqual(page.locator("#fieldTable tbody tr").count(), 24)
            page.check("#misses")
            self.assertEqual(page.locator("#fieldTable tbody tr").count(), 1)
            self.assertEqual(
                page.locator("#fieldTable a").first.get_attribute("href"), "fields/index.html#2"
            )
            with page.expect_popup() as linked:
                page.locator("#fieldTable a").first.click()
            field = linked.value
            field.locator("#notice").wait_for(state="hidden", timeout=5000)
            self.assertEqual(field.locator("#field").input_value(), "2")
            self.assertEqual(field.locator("#profiles button").count(), 2)
            field.click("#sensitivity")
            self.assertEqual(field.locator("#sensitivity").get_attribute("aria-pressed"), "true")
            field.close()
            with page.expect_download() as trigger:
                page.click("#export")
            self.assertEqual(len(read(trigger.value.path())), 1)
            page.fill("#fieldId", "10")
            self.assertTrue(page.locator("#noFields").is_visible())
            page.click("button[data-section='animals']")
            self.assertTrue(page.locator("#export").is_enabled())
            for metric in a.METRICS:
                page.select_option("#metric", metric)
                self.assertNotIn("NaN", page.locator("#animals").inner_text())
                self.assertEqual(page.is_visible("#curvePanel"), "integral" in metric)
            self.assertEqual(page.locator("#plots svg").count(), 2)
            page.fill("#radius", "17")
            self.assertEqual(page.locator("#rValue").inner_text(), "1.7 µm")
            self.assertEqual(page.locator("#readout tbody tr").count(), 2)
            page.click("button[data-section='methods']")
            self.assertEqual(page.locator("#scaleSummary tbody tr").count(), 1)
            self.assertEqual(page.locator("#files a").count(), 8)
            self.assertEqual(
                page.locator("#files a").first.get_attribute("href"), "../../measurements.csv"
            )
            page.set_viewport_size({"width": 375, "height": 850})
            page.click("button[data-section='animals']")
            self.assertFalse(page.evaluate("document.body.scrollWidth > window.innerWidth"))
            self.assertEqual(errors, [])
            browser.close()

    def test_paired_contrast_preserves_rats(self):
        records = []
        for genotype, values in (("WT", [1.0, 2.0, 3.0]), ("DMD", [3.0, 4.0, 5.0])):
            for i, delta in enumerate(values, 1):
                for muscle in ("TA", "EOM"):
                    metrics = dict.fromkeys(a.METRICS)
                    metrics["density"] = 10 * i + (delta if muscle == "EOM" else 0)
                    records.append(
                        dict(
                            view="primary",
                            compartment="IMF",
                            genotype=genotype,
                            sample=f"S{i}",
                            rat=f"{genotype}_S{i}",
                            muscle=muscle,
                            **metrics,
                        )
                    )
        pairs, contrasts = a._paired(records)
        self.assertEqual(len([r for r in pairs if r["metric"] == "density"]), 6)
        result = next(
            r for r in contrasts if r["metric"] == "density" and r["contrast"] == "DMD-WT"
        )
        self.assertAlmostEqual(result["estimate"], 2.0)
        self.assertAlmostEqual(result["df"], 4.0)
        self.assertAlmostEqual(result["standard_error"], np.sqrt(2 / 3))
        self.assertLess(result["lower95"], 2.0)
        self.assertGreater(result["upper95"], 2.0)
        self.assertIsNone(a._interval([1.0])["upper95"])
        self.assertIsNone(a._interval([])["estimate"])


if __name__ == "__main__":
    unittest.main()
