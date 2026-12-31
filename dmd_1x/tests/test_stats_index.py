"""Verify the offline DMD fit gallery and links with synthetic observations."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from dmd_1x.pipeline.stats_data import GENOTYPES, MUSCLES, jobs
from dmd_1x.visualizations.stats_index import write_index

try:
    from playwright.sync_api import sync_playwright
except ImportError:
    sync_playwright = None


def _fixture(root):
    grid = jobs()
    group = [next(j for j in grid if j["metric"] == m) for m in ("Area_fraction", "Circularity", "Density")]
    results = root / "statistics_scaled"
    series, plots, rows = root / "visualizations" / results.name / "preview", {}, []
    for job in group[:2]:
        labels = GENOTYPES if job["axis"] == "genotype" else MUSCLES
        image_metric = job["level"] == "image_summary"
        folder = results / "fits" / job["id"]
        folder.mkdir(parents=True)
        trace = folder / "trace.nc"
        trace.touch()
        result = {
            **job, "trace_path": str(trace), "fit_status": "ok", "engine_fit_status": "ok",
            "ppc_fit_status": "ok", "n_obs_ko": 90, "n_obs_wt": 95, "n_animals_ko": 3,
            "n_animals_wt": 3, "n_images_wt": 95, "n_images_ko": 90, "ess_tail_min": 530,
            "ess_bulk_min": 453, "rhat_max": 1.002, "divergences": 0,
            "delta_mean": 0.02, "delta_mean_hdi_low": 0.005, "delta_mean_hdi_high": 0.03,
            "delta_mean_pd": 99, "delta_median": -0.003, "delta_median_hdi_low": -0.005,
            "delta_median_hdi_high": 0.001, "delta_median_pd": 92,
        }
        result["wt_label"], result["ko_label"] = labels.values()
        if image_metric:
            result.update(
                fit_status="warn", engine_fit_status="warn", engine_warning_message="R̂ <script>test</script>",
                ppc_fraction_over_one=5, ppc_fraction_total=2000,
            )
        rows.append(result)
        chart = series.parent / "individual" / job["id"]
        panel = series.parent / "grouped" / job["metric"]
        chart.mkdir(parents=True)
        panel.mkdir(parents=True)
        paths = [chart / "superviolin.png", chart / "superbeeswarm.png",
                 chart / "trace.png", panel / "superviolin.png", panel / "superbeeswarm.png"]
        for i, path in enumerate(paths):
            Image.new("RGB", (800, 450), color=(235, 250 - i * 10, 240)).save(path)
        plots[job["id"]] = paths
    table = results / "preview" / "table space" / "Table_1.csv"
    table.parent.mkdir(parents=True)
    table.write_text("id,metric\n")
    return write_index(group, rows[::-1], [table], plots, series, preview=True)


class StatisticsIndexTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.path = _fixture(self.root)

    def test_links_and_scaling(self):
        page = self.path.read_text()
        self.assertNotIn(str(self.root), page)
        self.assertIn("First batch", page)
        self.assertIn("../../../statistics_scaled/preview/table%20space/Table_1.csv", page)
        self.assertIn('href="../../../statistics_scaled/fits/', page)
        self.assertIn('href="../individual/', page)
        self.assertIn('href="../grouped/', page)
        self.assertIn("− WT", page)
        self.assertIn("-0.3</b> <small>pp</small>", page)
        self.assertIn("[-0.5, 0.1]", page)
        self.assertIn("92.0% <b>†</b>", page)
        self.assertIn("5 of 2,000", page)
        self.assertIn("Unavailable", page)
        self.assertNotIn("<script>test", page)
        self.assertNotIn('src="http', page)
        self.assertEqual(page.count('class="fit"'), 3)

    def test_reject_unknown_summaries(self):
        with self.assertRaisesRegex(ValueError, "unknown"):
            write_index([], [{"id": "not-in-run"}], [], {}, self.root, preview=False)

    def test_links_to_existing_overlays_in_preview_and_main(self):
        overlay = self.path.parent.parent / "overlay_qc" / "index.html"
        overlay.parent.mkdir()
        overlay.touch()
        self.assertNotIn("Inspect field overlays", self.path.read_text())
        for preview, folder, prefix in (
            (True, self.path.parent, "../"), (False, self.path.parent.parent, ""),
        ):
            report = write_index([], [], [], {}, folder, preview=preview)
            self.assertIn(f'href="{prefix}overlay_qc/index.html"', report.read_text())

    @unittest.skipIf(sync_playwright is None, "Install optional Playwright tooling for UI checks")
    def test_local_gallery_navigation_filters_and_downloads(self):
        with sync_playwright() as pw:
            browser = pw.chromium.launch(args=["--disable-gpu", "--renderer-process-limit=1"])
            page = browser.new_page(viewport={"width": 1366, "height": 780})
            page.set_default_timeout(5000)
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.goto(self.path.as_uri())
            self.assertEqual(page.locator(".fit:visible").count(), 3)
            self.assertEqual(page.locator("img[src]").count(), 0)
            page.fill("#query", "fraction")
            self.assertEqual(page.locator(".fit:visible").count(), 1)
            page.click(".fit:visible summary")
            page.wait_for_function("document.querySelector('img[src]')?.naturalWidth === 800")
            page.click(".fit:visible a:text-is('Grouped Beeswarm')")
            self.assertIn("/grouped/", page.locator("img[src]").get_attribute("src"))
            page.click(".fit:visible .checks a:text-is('Fit link')")
            page.reload()
            page.wait_for_selector(".fit[open] img[src]")
            page.click("#review")
            self.assertEqual(page.locator(".fit:visible").count(), 2)
            page.select_option("#check", "bounds")
            self.assertEqual(page.locator(".fit:visible").count(), 1)
            page.select_option("#view", "pooled")
            self.assertTrue(page.is_visible("#empty"))
            page.click("[type=reset]")
            page.wait_for_function("document.getElementById('count').textContent.startsWith('3 of')")
            page.select_option("#level", "instance")
            page.select_option("#axis", "muscle")
            self.assertEqual(page.locator(".fit:visible").count(), 1)
            page.click(".fit:visible summary")
            page.wait_for_selector(".fit[open]:visible img[src]")
            page.click("#files summary")
            with page.expect_download() as downloaded:
                page.click("#files a")
            self.assertEqual(downloaded.value.suggested_filename, "Table_1.csv")
            for width in (1366, 850, 500, 360):
                page.set_viewport_size({"width": width, "height": 780})
                self.assertLessEqual(page.evaluate("document.documentElement.scrollWidth"), width)
            self.assertEqual(errors, [])
            browser.close()
