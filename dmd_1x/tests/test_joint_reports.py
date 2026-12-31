"""Local checks for cross-model comparisons. No study data or fitting required."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd
from PIL import Image, PngImagePlugin

from dmd_1x.joint import inputs, posterior, report_html, reports, sampling
from dmd_1x.pipeline import stats_fit
from dmd_1x.pipeline.dataset import RESULTS, VIEW


class JointReports(unittest.TestCase):
    def test_scaled_runs_are_isolated_and_linked(self):
        self.assertEqual(stats_fit.ROOT, RESULTS / "statistics_scaled")
        self.assertEqual(stats_fit.PLOTS, VIEW / "statistics_scaled")
        self.assertEqual(sampling.ROOT, RESULTS / "joint_statistics_scaled")
        for job in sampling.grid():
            path = sampling.path_for(job, {})
            self.assertTrue(path.is_relative_to(sampling.ROOT / "fits" / job["variant"]))
        for preview in (False, True):
            root = sampling.ROOT / "preview" if preview else sampling.ROOT
            links = reports._Links()
            links.feed(report_html.render(root, [], {}, {}, [], preview))
            targets = {(root / path).resolve() for path in links.files}
            self.assertIn((stats_fit.PLOTS / "index.html").resolve(), targets)
            self.assertNotIn((VIEW / "statistics/index.html").resolve(), targets)

    def test_posterior_and_report_read_the_verified_m1_table(self):
        posterior.baseline.cache_clear()
        self.addCleanup(posterior.baseline.cache_clear)
        with TemporaryDirectory() as tmp, patch.object(stats_fit, "ROOT", Path(tmp) / "m1"):
            table = stats_fit.ROOT / "tables/extended_summary.csv"
            self.assertEqual(inputs.m1_table(), table)
            table.parent.mkdir(parents=True)
            table.write_text("id,delta\nselected,0.125\n")
            self.assertEqual(posterior.baseline()["selected"]["delta"], 0.125)
            with self.assertRaisesRegex(ValueError, "408 distinct"):
                reports._prepare(Path(tmp), pd.DataFrame(), preview=False)

    def test_paper_scope(self):
        labels = list(reports._panels())
        self.assertEqual(len(dict(labels)), 84)
        for number, size in enumerate((10, 20, 20, 10, 16, 8), 1):
            selection = [axis for (axis, *_), (table, _) in labels if table == number]
            self.assertEqual(selection, ["genotype" if number in (3, 5) else "muscle"] * size)

    def test_thresholds_use_unrounded_intervals(self):
        row = dict(id="x", variant="M2", delta=1, HDI_low=0, HDI_high=2, pd_percent=90, symbol="†")
        reports._check_estimate(row)
        reports._check_estimate(dict(row, HDI_low=1e-8, symbol="*"))
        with self.assertRaisesRegex(ValueError, "Incorrect annotation"):
            reports._check_estimate(dict(row, symbol="*"))
        with self.assertRaisesRegex(ValueError, "invalid posterior"):
            reports._check_estimate(dict(row, delta=float("nan")))

    def test_reversal_and_significance_are_independent(self):
        primary = dict(delta=-0.2, HDI_low=-0.4, HDI_high=-0.01, pd_percent=98, symbol="*",
                       delta_typical=-0.05, typical_symbol="ns", review=True)
        base = dict(primary, delta=0.1, HDI_low=0.01, HDI_high=0.3, pd_percent=99, review=False)
        weak = dict(primary, HDI_high=0.01, pd_percent=94, symbol="†")
        row = reports._compare(dict(table=3, panel="4K", axis="genotype"),
                               dict(M1=base, M2=primary, M3a=primary, M3b=weak))
        self.assertEqual(row["M1_to_M2_significance"], "retained")
        self.assertTrue(row["M1_to_M2_reversed"])
        self.assertEqual(row["M2_to_M3b_significance"], "lost")
        self.assertFalse(row["M2_to_M3b_reversed"])
        self.assertEqual(row["M1_to_M2_pd_change_points"], -1)
        data = {(s["scope"], s["variant"]): s for s in reports._summary([row])}
        summary = data["Tables 3 and 5", "M2"]
        self.assertEqual(summary["retained_reversed"], 1)
        self.assertEqual(summary["flagged_significant"], 1)
        self.assertEqual(summary["retained_in_typical_same_sign"], 0)
        self.assertEqual(data["Tables 1–6", "M3b"]["lost"], 1)

    def test_missing_and_stale_annotations_stop_publication(self):
        info = dict(axis="interaction", level="instance", metric="Area", view="primary", id="i", job_id="j")
        summary = dict(id="i", unit="µm²", delta=0.3)
        versions = {m: summary for m in reports.JOINT}
        meta = dict(axis=info["axis"], level=info["level"], metric=info["metric"], view=info["view"],
                    ids=["i"], job_ids=["j"], variant="M2", scope="grouped", kind="interaction")
        with TemporaryDirectory() as folder:
            root = Path(folder)
            with self.assertRaisesRegex(ValueError, "Missing or unexpected figures"):
                reports._map_figures(root, [(info, versions)], {})
            marker = PngImagePlugin.PngInfo()
            payload = dict(meta, summaries=[dict(summary, delta=0.31)])
            marker.add_text("Description", json.dumps(payload))
            Image.new("RGB", (4, 4)).save(root / "test.png", pnginfo=marker)
            with self.assertRaisesRegex(ValueError, "Annotation mismatch for delta"):
                reports._map_figures(root, [(info, versions)], {"test.png": meta})

    def test_csv_precision_and_links(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            records = [dict(id="i", delta=-1.9283719283710003e-7, HDI_low=-0.0000999,
                            HDI_high=0.125, pd_percent=50.02, symbol="ns", check_symbol=None)]
            self.assertEqual(reports._write_csv(root, "tables/example.csv", records), 1)
            frame = pd.read_csv(root / "tables/example.csv", float_precision="round_trip")
            self.assertEqual(frame.iloc[0].delta, records[0]["delta"])
        links = reports._Links()
        links.feed('<a href="#figures">Figures</a><section id="figures"><a href="x.png">plot</a></section>')
        self.assertEqual(links.anchors, links.targets)
        self.assertEqual(links.files, {"x.png"})
