"""Small numerical checks that require neither study data nor saved chains."""

import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.special import gammainc, ndtr

from .design import CONDITIONS, MODELS, RATS, build, read_tables
from .posterior import derive, mixture_median, rat_summary
from .predictive import summarize
from .sample import check_gradient, load_chain


def fixture(folder):
    """Synthetic records with the same required strata and table dimensions."""
    rng = np.random.default_rng(42)
    ids = np.arange(1, 499)
    groups = np.arange(498) % 24
    rats = np.array(RATS)[groups // 4]
    muscle, comp = np.array(CONDITIONS)[groups % 4].T
    comp[-8:] = "SS"
    fields = pd.DataFrame(
        {
            "field_id": ids,
            "view": "primary",
            "rat": rats,
            "muscle": muscle,
            "compartment": comp,
            "component": ids,
            "genotype": [s.split("_")[0] for s in rats],
            "sample": [s.split("_")[1] for s in rats],
            "area_um2": rng.uniform(45.0, 80.0, 498),
        }
    )
    counts = np.full(498, 22)
    counts[65] = 0
    counts[-(11033 - counts.sum()) :] += 1
    fields["count"] = counts
    fields["density"] = counts / fields.area_um2
    profiles = fields.loc[fields.index.repeat(counts)].reset_index(drop=True)
    profiles["Id"] = profiles.groupby("field_id").cumcount() + 1
    profiles["major_um"] = 1.0
    profiles["minor_um"] = rng.uniform(0.25, 0.95, len(profiles))
    profiles["solidity"] = np.round(rng.uniform(0.85, 0.99, len(profiles)), 3)
    profiles["circularity"] = np.round(rng.uniform(0.3, 0.7, len(profiles)), 3)
    profiles["feret_um"] = rng.uniform(0.2, 0.7, len(profiles))
    profiles["voronoi_um2"] = rng.uniform(0.8, 3.0, len(profiles))
    profiles["nnd_um"] = rng.uniform(0.3, 1.0, len(profiles))
    profiles.loc[8180:, "nnd_um"] = np.nan
    fields["n_nnd_um"] = fields.field_id.map(profiles.groupby("field_id").nnd_um.count()).fillna(0)
    fields.to_csv(folder / "fields.csv", index=False)
    profiles.to_csv(folder / "measurements_cleaned.csv", index=False)


class PairedModels(unittest.TestCase):
    def test_weighted_lower_median_and_area_weighted_density(self):
        values = np.array([[3.0, 1.0, 2.0], [1.0, 2.0, 4.0]])
        weights = np.array([4, 3, 1])
        np.testing.assert_array_equal(rat_summary(values, weights, False), [2.0, 1.0])
        np.testing.assert_allclose(rat_summary(values, weights, True), [17 / 8, 14 / 8])

    def test_two_component_medians(self):
        p = np.array([0.25, 0.75])
        shift = np.array([-0.2, 0.5])
        for kind in (0, 1, 7):
            x = mixture_median(p, shift, 0.5, 1.0, kind)
            if kind == 7:
                result = (1 - p) * gammainc(4, 4 * x) + p * gammainc(1, np.exp(shift) * x)
            else:
                result = (1 - p) * ndtr(x / 0.5) + p * ndtr(x + shift)
            np.testing.assert_allclose(result, 0.5, atol=1e-10, rtol=0)

    def test_predictive_statistics(self):
        values = np.array([[1.0, 3.0, 4.0, 8.0]])
        check = summarize(values, [np.array([[0, 1], [2, 3]])])
        np.testing.assert_allclose(check[0], [4.0, np.sqrt(6.5), 3.5, 1.6, 6.8, 2.0, 1.5])

    def test_all_seven_designs_and_gradients(self):
        with TemporaryDirectory() as name:
            folder = Path(name)
            fixture(folder)
            fields, profiles = read_tables(folder)
            for metric, model in MODELS.items():
                with self.subTest(metric=metric):
                    layout = build(model, fields, profiles)
                    self.assertLess(check_gradient(layout), 2e-4)
                    self.assertEqual(66 in layout.field, not model.profile)
                    rats, sample = derive(np.tile(layout.q, (4, 3, 1)), layout)
                    self.assertEqual(rats.shape, (4, 3, 6, 4))
                    np.testing.assert_array_equal(sample[:, :, :4], rats[:, :, :3].mean(axis=2))
                    np.testing.assert_array_equal(sample[:, :, 4:], rats[:, :, 3:].mean(axis=2))
            fields.loc[0, "count"] += 1
            fields.to_csv(folder / "fields.csv", index=False)
            with self.assertRaisesRegex(ValueError, "profile counts"):
                read_tables(folder)

    def test_chain_from_different_measurements_rejected(self):
        with TemporaryDirectory() as name:
            folder = Path(name)
            fixture(folder)
            fields, profiles = read_tables(folder)
            metric = "Profile_density"
            layout = build(MODELS[metric], fields, profiles)
            altered = replace(layout, exposure=layout.exposure * 2)
            np.savez(folder / f"{metric}.npz", design_key=altered.key)
            with self.assertRaisesRegex(ValueError, "design changed"):
                load_chain(folder, metric, layout)


if __name__ == "__main__":
    unittest.main()
