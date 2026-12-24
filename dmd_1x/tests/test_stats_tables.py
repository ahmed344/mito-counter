"""Use the study grid with synthetic data. No sampling or acquisition is needed."""

import unittest
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd

from dmd_1x import paper_tables as paper
from dmd_1x.pipeline import stats_data, stats_tables, stats_reports


def frame(level, view):
    regions = paper.REGIONS if view == "primary" else ("All compartments",)
    metrics = stats_data.INSTANCE_METRICS if level == "instance" else stats_data.IMAGE_METRICS
    records = []
    for condition, muscle, region in product((paper.WT, paper.DMD), paper.MUSCLES, regions):
        for i, count in enumerate([0, 2, 4] if condition == paper.WT else [5, 6, 7]):
            record = dict.fromkeys(metrics, 0.2)
            record.update(
                Condition=condition, Muscle=muscle, Compartment=region,
                Block=i + 1, image=str(len(records)),
            )
            if level == "image_summary":
                record.update(Density=count, Area_fraction=count / 100, Profile_density=count / 10)
                record["Pair_Correlation_integral"] = [-0.5, 0, None][i]
            records.append(record)
            if level == "instance":
                records.append(record.copy())
    return pd.DataFrame(records)


def fit(job, **changes):
    row = dict(job, fit_status="ok", delta_median=-0.02, delta_median_hdi_low=-0.03,
               delta_median_hdi_high=-0.01, delta_median_pd=99.5,
               delta_mean=-0.01, delta_mean_hdi_low=-0.02, delta_mean_hdi_high=0,
               delta_mean_pd=96.5)
    row.update(changes)
    return row


class TableTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.jobs = stats_data.jobs()

    def setUp(self):
        self.out = Path(self.enterContext(TemporaryDirectory()))
        self.load = self.enterContext(patch.object(stats_data, "load_frame", side_effect=frame))

    def read(self, name):
        return pd.read_csv(self.out / (name + ".csv"), keep_default_na=False)

    def test_seed_check_preserves_original_symbol_and_scales_both_effects(self):
        job = next(j for j in self.jobs if j["metric"] == "Area_fraction")
        original = fit(job, engine_fit_status="warn", fit_status="warn")
        second = fit(job, delta_median=-0.018, delta_median_hdi_high=0.001,
                     delta_median_pd=94.1, warning_message="divergences")
        with patch.object(stats_reports, "checkpoint", return_value=second) as checkpoint, \
                patch.object(stats_reports, "reported", side_effect=lambda r: r):
            stats_reports.attach_checks([job], [original], {})
        self.assertEqual(checkpoint.call_args.args[0]["seed"], job["seed"] + 100000)
        stats_tables.export([job], [original], self.out, preview=True)
        row = self.read("extended_summary").iloc[0]
        self.assertEqual((row.symbol, row.check_symbol, row.symbol_changed), ("*", "†", True))
        self.assertEqual(row.delta, -2.)
        self.assertAlmostEqual(row.check_delta, -1.8)
        self.assertAlmostEqual(row.check_HDI_high, 0.1)

    def test_all_panels_and_rank_tables(self):
        rows = [fit(j) for j in reversed(self.jobs)]
        paths = stats_tables.export(self.jobs, rows, self.out, preview=False)
        self.assertEqual(self.load.call_count, 4)
        self.assertEqual(set(paths), set(self.out.iterdir()))
        extended = self.read("extended_summary").set_index("id")
        self.assertEqual(list(extended.index), [j["id"] for j in self.jobs])
        self.assertEqual(len(extended), 408)
        self.assertNotIn("Instance_count", set(extended.metric))
        tables = [self.read(f"Table_{n}") for n in range(1, 7)]
        self.assertEqual(list(map(len, tables)), [10, 20, 20, 10, 16, 8])
        self.assertEqual(tables[0].panel.iloc[0], "2E")
        self.assertEqual(tables[0].contrast.iloc[0], "TA - EOM")
        self.assertEqual(tables[2].contrast.iloc[0], "DMD - WT")
        self.assertEqual(tables[0].unit.iloc[0], "µm")
        self.assertEqual(tables[0].unit.iloc[5], "µm²")
        for table in tables:
            self.assertTrue((table.delta == -0.02).all())
            self.assertTrue((table.symbol == "*").all())
            self.assertTrue((extended.loc[table.id, "level"] == "image_summary").all())
        for suffix, size in [
            ("", 88), ("_muscle", 88), ("_no_compartment", 44), ("_muscle_no_compartment", 44)
        ]:
            ranks = self.read("statistics_image_summary" + suffix)
            self.assertEqual(len(ranks), size)
            self.assertTrue(ranks.id.is_unique)
            self.assertIn("Muscle_A" if "muscle" in suffix else "Condition_A", ranks)
        instance = extended.loc[extended.level == "instance"].iloc[0]
        self.assertEqual((instance.n_obs_A, instance.n_images_A, instance.n_animals_A), (6, 3, 3))

    def test_preview_units_ranks_and_missing_estimates(self):
        jobs = self.jobs[:20]
        rows = [fit(j) for j in jobs]
        for row in rows:
            if row["metric"] == paper.COUNT:
                row.update(fit_status="warn", warning_message="divergences", n_obs_wt=2,
                           delta_median_hdi_high=0, delta_median_pd=90)
            elif row["metric"] == paper.PAIR:
                row.update(delta_median_hdi_high=0.1, delta_median_pd=89)
            elif row["metric"] == paper.FERET:
                row.update(fit_status="error", error_message="failed")
        rows.pop(0)
        stats_tables.export(jobs, rows, self.out, preview=True)
        extended = self.read("extended_summary")
        self.assertEqual(len(extended), 20)
        self.assertEqual(extended.iloc[0].fit_status, "missing")
        self.assertEqual(extended.iloc[0].symbol, "")
        self.assertEqual(self.read("Table_5").shape[0], 4)
        self.assertEqual(set(self.read("Table_1").panel), {"2E", "2I"})
        self.assertFalse((self.out / "Table_2.csv").exists())
        feret = self.read("Table_1").iloc[0]
        self.assertEqual((feret.delta, feret.symbol, feret.error_message), ("", "", "failed"))
        pair = self.read("Table_1").iloc[1]
        self.assertEqual((pair.symbol, pair.n_obs_A), ("ns", 2))
        count = self.read("Table_5").iloc[-1]
        self.assertEqual((count.fit_status, count.symbol, count.nonpositive_excluded_A), ("warn", "†", 1))
        fraction = extended.loc[extended.metric == "Area_fraction"].iloc[-1]
        self.assertEqual((fraction.unit, float(fraction.delta)), ("percentage points", -2))
        self.assertEqual((float(fraction.HDI_low), float(fraction.delta_mean)), (-3, -1))
        ranks = self.read("statistics_image_summary")
        frac_rank = ranks.loc[ranks.id == fraction.id].iloc[0]
        self.assertEqual((frac_rank.N_A, frac_rank.Mean_A, frac_rank.unit), (3, 2, "%"))
        self.assertEqual(frac_rank.Mann_Whitney_U, 0)
        self.assertAlmostEqual(frac_rank.p_value, 0.1)

    def test_mismatched_results_stop_export(self):
        job = self.jobs[0]
        for rows in (
            [fit(job), fit(job)], [fit(job, id="unknown")], [fit(job, n_obs_wt=99)],
            [fit(job, wt_label="wrong")], [fit(job, delta_median_pd=200)],
            [fit(job, delta_median_hdi_high=-1)],
        ):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                stats_tables.export([job], rows, self.out, preview=True)
        self.assertFalse(list(self.out.iterdir()))
