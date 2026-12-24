"""DMD statistics input, metric semantics and original sampling grid."""

import json
import unittest
from collections import Counter
from itertools import product
from unittest.mock import patch

import numpy as np
import pandas as pd

from dmd_1x.pipeline import stats_data as stats


class StatisticsGridTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.jobs = stats.jobs()

    def test_complete_reproducible_grid(self):
        self.assertEqual(self.jobs, json.loads(json.dumps(stats.jobs(), allow_nan=False)))
        self.assertEqual(len({j["id"] for j in self.jobs}), 408)
        expected = set()
        for level, axis, view in product(stats.LEVELS, stats.AXES, stats.VIEWS):
            groups = stats.GENOTYPES if axis == "muscle" else stats.MUSCLES
            regions = ("SS", "IMF") if view == "primary" else ("pooled",)
            metrics = stats.INSTANCE_METRICS if level == "instance" else stats.IMAGE_METRICS
            for group, region, metric in product(groups.values(), regions, metrics):
                expected.add((level, axis, view, group, stats.COMPARTMENTS[region], metric))
        keys = ("level", "axis", "view", "muscle", "compartment", "metric")
        self.assertEqual({tuple(j[k] for k in keys) for j in self.jobs}, expected)
        for job in self.jobs:
            self.assertRegex(job["id"], r"^[a-z0-9_]+$")
            self.assertEqual(job["chains"], 4)
            self.assertNotEqual(job["metric"], "Instance_count")

    def test_first_batch_complete_plots_and_original_seeds(self):
        self.assertEqual(
            Counter(j["metric"] for j in self.jobs[:20]),
            {
                "Corrected_area": 2, "Circularity": 2, "Minimum_Feret_Diameter_mean": 2,
                "Pair_Correlation_integral": 2, "Density": 4, "Profile_density": 4, "Area_fraction": 4,
            },
        )
        self.assertEqual(
            {j["likelihood"] for j in self.jobs[:20]}, {"beta", "lognormal", "skew_student_t"}
        )
        # Instance_count occupied index 1 in the paper refit. It is an alias
        # of Density, but its original slot must not shift later seeds.
        original = {
            j["metric"]: j for j in self.jobs
            if j["axis"] == "genotype" and j["level"] == "image_summary"
            and j["muscle"] == stats.MUSCLES["EOM"] and j["compartment"] == stats.COMPARTMENTS["SS"]
        }
        self.assertEqual(original["Density"]["seed"], 20260609)
        self.assertEqual(original["Area_sum"]["seed"], 20260611)
        self.assertEqual(len({j["seed"] for j in original.values()}), len(original))
        for key in ("draws", "tune", "chains", "likelihood", "target_accept"):
            for metric in stats.NEW_METRICS:
                self.assertEqual(original["Density"][key], original[metric][key])


class StatisticsInputTest(unittest.TestCase):
    def setUp(self):
        common = dict(
            genotype="DMD", rat="DMD_S2", sample="S2", muscle="TA", field_id=206,
            compartment="SS", view="primary",
        )
        profile = {k: 0.1 for k in stats.PROFILE}
        profile.update(common, Id=16, elongation=1.0, major_um=0.9003, minor_um=0.9, nnd5_um=np.nan)
        self.profiles = pd.DataFrame([
            profile,
            dict(profile, Id=23, elongation=1.4, profile_area_um2=0.3),
            dict(profile, view="pooled", compartment="pooled", nnd5_um=1.3),
            dict(profile, view="sensitivity", Id=44),
        ])
        field = {k: 0.1 for k in stats.IMAGE}
        field.update(
            common, count=2, area_um2=20.0, mito_um2=1.0, density=0.1, fraction=0.05,
            elongation=1.2, profile_area_um2=0.2, ripley_l_integral_um2=-0.2, nnd5_um=np.nan,
        )
        self.fields = pd.DataFrame([
            field,
            dict(field, field_id=66, count=0, density=0, fraction=0, mito_um2=0),
            dict(field, field_id=67, count=0, density=0, fraction=0.05),
            dict(field, field_id=68, count=0, density=np.nan, fraction=np.nan, area_um2=0, mito_um2=0),
        ])
        data = {"measurements_cleaned.csv": self.profiles, "fields.csv": self.fields}
        self.enterContext(patch.object(pd, "read_csv", side_effect=lambda path, **kw: data[path.name]))

    def test_view_specific_measurements_and_censored_distances(self):
        frame = stats.load_frame("instance", "primary")
        self.assertEqual(frame["Id"].tolist(), [16, 23])
        self.assertEqual(frame["Block"].tolist(), [2, 2])
        self.assertEqual(frame["image"].tolist(), ["0206", "0206"])
        self.assertEqual(frame["Condition"][0], "Duchenne_Muscular_Dystrophy")
        self.assertEqual(frame["Muscle"][0], "Tibialis Anterior")
        self.assertEqual(frame["Compartment"][0], "Sub-sarcolemmal (SS)")
        self.assertTrue(frame["5NND"].isna().all())
        pooled = stats.load_frame("instance", "pooled")
        self.assertEqual(pooled["5NND"].tolist(), [1.3])
        self.assertEqual(pooled["Compartment"].tolist(), ["All compartments"])
        with self.assertRaises(ValueError):
            stats.load_frame("instance", "sensitivity")

    def test_recover_rounded_ratio_only_at_the_shift_boundary(self):
        frame = stats.load_frame("instance", "primary")
        self.assertAlmostEqual(frame["Elongation"][0], 0.9003 / 0.9)
        self.assertEqual(frame["Elongation"][1], 1.4)
        self.assertEqual(self.profiles["elongation"][0], 1)
        self.assertEqual(stats.load_frame("image_summary", "primary")["Elongation_mean"][0], 1.2)
        for major in (0.9, 0.8, 1.0):
            self.profiles.loc[0, "major_um"] = major
            with self.assertRaisesRegex(ValueError, "elongation"):
                stats.load_frame("instance", "primary")

    def test_current_units_four_sums_and_zero_handling(self):
        frame = stats.load_frame("image_summary", "primary").set_index("image")
        self.assertEqual(frame.loc["0206", "Density"], 2)
        self.assertTrue(frame["Density"].equals(frame["Instance_count"]))
        self.assertAlmostEqual(frame.loc["0206", "Profile_density"], 0.1)
        self.assertAlmostEqual(frame.loc["0206", "Area_fraction"], 0.05)
        self.assertAlmostEqual(frame.loc["0206", "Area_mean"], 0.2)
        self.assertAlmostEqual(frame.loc["0206", "Area_sum"], 0.4)
        self.assertAlmostEqual(frame.loc["0206", "Corrected_area_sum"], 0.2)
        self.assertAlmostEqual(frame.loc["0206", "Minimum_Feret_Diameter_sum"], 0.2)
        self.assertAlmostEqual(frame.loc["0206", "Minor_axis_length_sum"], 1.8)
        self.assertAlmostEqual(frame.loc["0206", "Ripley_L_integral"], -0.2)
        self.assertTrue(pd.isna(frame.loc["0206", "5NND_center_mean"]))
        self.assertTrue(pd.isna(frame.loc["0066", "Area_sum"]))
        self.assertEqual(frame.loc["0066", "Area_fraction"], 0)
        self.assertEqual(frame.loc["0067", "Profile_density"], 0)
        self.assertEqual(frame.loc["0067", "Area_fraction"], 0.05)
        self.assertTrue(pd.isna(frame.loc["0068", "Profile_density"]))
        self.assertTrue(pd.isna(frame.loc["0068", "Area_fraction"]))

    def test_reject_inconsistent_inputs(self):
        for table, column, value, message in [
            (self.profiles, "rat", "WT_S2", "rat identifiers"),
            (self.profiles, "Id", 23, "Duplicate profile"),
            (self.fields, "field_id", 66, "Duplicate field"),
            (self.fields, "count", 1, "counts"),
            (self.fields, "density", 2, "Profile_density"),
            (self.fields, "fraction", 0.4, "Area_fraction"),
        ]:
            before = table.loc[0, column]
            table.loc[0, column] = value
            with self.subTest(column=column), self.assertRaisesRegex(ValueError, message):
                stats.load_frame("image_summary", "primary")
            table.loc[0, column] = before
