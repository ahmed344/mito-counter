"""Pairing, response transformations and links to the corrected-cohort M1 fits."""
from __future__ import annotations

import json
import tempfile
import unittest
from collections import Counter
from itertools import product
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from dmd_1x.joint import inputs
from dmd_1x.pipeline import stats_data, stats_fit
from dmd_1x.pipeline.dataset import sha


class JointGridTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.baseline = stats_data.jobs()
        cls.tasks = inputs.jobs()

    def test_exact_grid_and_contrast_order(self):
        self.assertEqual(len(self.tasks), 102)
        self.assertEqual(len({j["seed"] for j in self.tasks}), 102)
        self.assertEqual(Counter(j["likelihood"] for j in self.tasks),
                         {"beta": 12, "skew_student_t": 6, "lognormal": 84})
        self.assertEqual(self.tasks, inputs._grid(reversed(self.baseline)))
        fits = {j["id"]: j for j in self.baseline}
        self.assertCountEqual([id_ for j in self.tasks for id_ in j["ids"]], list(fits))
        for task in self.tasks:
            ordered = [fits[key] for key in task["ids"]]
            self.assertEqual([j["axis"] for j in ordered], ["genotype"] * 2 + ["muscle"] * 2)
            self.assertEqual([j["muscle"] for j in ordered],
                             [*stats_data.MUSCLES.values(), *stats_data.GENOTYPES.values()])
            for key in ("metric", "level", "view", "likelihood", "draws", "tune", "target_accept", "chains"):
                self.assertEqual({j[key] for j in ordered}, {task[key]})

    def test_refuse_missing_duplicate_and_conflicting_grid(self):
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            inputs._grid(self.baseline[1:])
        with self.assertRaisesRegex(ValueError, "Duplicated"):
            inputs._grid(self.baseline + self.baseline[:1])
        for key in ("draws", "chains", "likelihood", "target_accept", "tune"):
            changed = [dict(self.baseline[0], **{key: 0}), *self.baseline[1:]]
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "Inconsistent"):
                inputs._grid(changed)

    def test_refuse_changed_manifest_inputs(self):
        source = {"hashes": {"fields.csv": "original"}}
        with tempfile.TemporaryDirectory() as tmp, patch.object(stats_fit, "ROOT", Path(tmp)):
            path = Path(tmp) / "manifest.json"
            path.write_text(json.dumps({"jobs": self.baseline, "source": source}))
            with patch.object(stats_fit, "fingerprint", return_value={"hashes": {"fields.csv": "changed"}}):
                with self.assertRaisesRegex(ValueError, "M1 measurements"):
                    inputs.verify()

    def test_trace_checksum_rejects_same_length_corruption(self):
        job, source = self.baseline[0], {}
        with tempfile.TemporaryDirectory() as tmp, patch.object(stats_fit, "ROOT", Path(tmp)):
            folder = stats_fit.folder(job, source)
            folder.mkdir(parents=True)
            trace = folder / "trace.nc"
            trace.write_bytes(b"original")
            record = dict(signature=stats_fit.signature(job, source), job=job,
                          result=dict(trace_path=str(trace), fit_status="ok"),
                          bytes=trace.stat().st_size, sha256=sha(trace))
            (folder / "complete.json").write_text(json.dumps(record))
            self.assertEqual(inputs._verify_trace(job, source), (record["result"], record["sha256"]))
            trace.write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError, "corrupt M1 trace"):
                inputs._verify_trace(job, source)


class JointObservationTest(unittest.TestCase):
    def setUp(self):
        groups = product(("WT", "DMD"), ("EOM", "TA"), (1, 2, 3))
        self.rows = [
            dict(Condition=stats_data.GENOTYPES[g], Muscle=stats_data.MUSCLES[m],
                 Compartment=stats_data.COMPARTMENTS["IMF"], Block=block, image=f"{i:04d}",
                 Id=1, Image_Region="center", Elongation=1.2, Elongation_mean=1.2,
                 Circularity=0.25, Profile_density=0.23, Area_fraction=0.34,
                 Ripley_L_integral=-2.0, NND=0.1)
            for i, (g, m, block) in enumerate(groups, start=1)
        ]
        self.enterContext(patch.object(inputs, "_frame", side_effect=lambda *args: pd.DataFrame(self.rows)))

    @staticmethod
    def frame(metric, likelihood="lognormal", *, level="image_summary", observed=False):
        job = dict(metric=metric, likelihood=likelihood, level=level, region="IMF", view="primary")
        return inputs.prepare(job, observed=observed)

    def test_pair_only_within_genotype(self):
        frame = self.frame("Profile_density")
        self.assertEqual(frame["cell"].tolist(), [0] * 3 + [1] * 3 + [2] * 3 + [3] * 3)
        self.assertEqual(frame["rat"].tolist(), [0, 1, 2] * 2 + [3, 4, 5] * 2)
        self.assertEqual(frame["image"].iloc[0], "0001")
        self.rows[-1]["Profile_density"] = np.nan
        with self.assertRaisesRegex(ValueError, "Both muscles"):
            self.frame("Profile_density")

    def test_positive_and_signed_filters(self):
        self.rows.extend([
            dict(self.rows[0], image="0098", Area_fraction=0, Ripley_L_integral=0),
            dict(self.rows[0], image="0099", Area_fraction=np.nan, Ripley_L_integral=np.nan),
            dict(self.rows[0], image="0100", Compartment=stats_data.COMPARTMENTS["SS"]),
        ])
        for observed in (False, True):
            np.testing.assert_array_equal(self.frame("Area_fraction", observed=observed)["y"], [0.34] * 12)
        signed = self.frame("Ripley_L_integral", "skew_student_t")
        self.assertCountEqual(signed["y"], [-2.0] * 12 + [0.0])

    def test_beta_and_elongation_display_values(self):
        for i, value in enumerate((0.0, 1.0, 1e-8)):
            self.rows[i]["Circularity"] = value
        model = self.frame("Circularity", "beta", level="instance")
        seen = self.frame("Circularity", "beta", level="instance", observed=True)
        np.testing.assert_array_equal(model["y"][:3], [1e-6, 1 - 1e-6, 1e-8])
        np.testing.assert_array_equal(seen["y"][:3], [0, 1, 1e-8])
        for metric, level in (("Elongation", "instance"), ("Elongation_mean", "image_summary")):
            np.testing.assert_allclose(self.frame(metric, level=level)["y"], 0.2)
            np.testing.assert_allclose(self.frame(metric, level=level, observed=True)["y"], 1.2)
            self.rows[0][metric] = 1.0
            with self.assertRaisesRegex(ValueError, "lower bound"):
                self.frame(metric, level=level)

    def test_profile_identity_and_spatial_eligibility(self):
        self.rows.extend([dict(self.rows[0], Id=2), dict(self.rows[0], Id=3, Image_Region="edge"),
                          dict(self.rows[0], Id=4, NND=np.nan)])
        frame = self.frame("NND", level="instance")
        self.assertEqual(frame.loc[frame["image"] == "0001", "Id"].tolist(), [1, 2])
        self.rows.append(dict(self.rows[0]))
        with self.assertRaisesRegex(ValueError, "Invalid observations"):
            self.frame("NND", level="instance")
