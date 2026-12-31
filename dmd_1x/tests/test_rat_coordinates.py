"""Verify the M1 change of variables against the original complete models."""
import unittest

import numpy as np
from scipy.special import expit

from dmd_1x.hierarchical_bayes_metrics import c3_metrics
from dmd_1x.pipeline.rat_coordinates import scaled_model
from dmd_1x.pipeline.stats_data import jobs
from dmd_1x.pipeline.stats_fit import prepare


class TestRatCoordinates(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tasks = jobs()

    def build(self, level, family):
        job = next(j for j in self.tasks if j["level"] == level and j["view"] == "primary"
                   and j["likelihood"] == family)
        data = prepare(job)
        original = c3_metrics.build_model(data)
        return data, original, scaled_model(original, data)

    def test_signed_unchanged(self):
        _, original, revised = self.build("image_summary", "skew_student_t")
        self.assertIs(original, revised)

    def check_model(self, level, family):
        data, base, model = self.build(level, family)
        self.assertEqual(set(model.named_vars), set(base.named_vars))
        old_lp = base.compile_logp()
        new_lp = model.compile_logp()
        grad = model.compile_dlogp()
        tr = model.rvs_to_transforms[model["animal_mean"]]
        old = base.initial_point()
        new = model.initial_point()
        old_name = base.rvs_to_values[base["animal_mean"]].name
        new_name = model.rvs_to_values[model["animal_mean"]].name
        idx = data.genotype_idx_animal
        rng = np.random.default_rng(5150)
        for value in (0.00005, 0.01, 0.2):
            if family == "lognormal":
                old["genotype_mean_log__"] = rng.normal(0, .15, 2)
                old["animal_variance_log__"] = np.asarray(np.log(value))
                center = old["genotype_mean_log__"][idx]
                variance = np.log1p(value / np.exp(2 * center))
                if level == "instance":
                    variance = 1 / (1 / variance + tr.precision)
                    center = center + tr.precision * variance * (tr.anchor - center)
                scale = np.sqrt(variance)
            else:
                old["genotype_mean_logodds__"] = rng.normal(1.0, .25, 2)
                old["log_kappa_animal"] = np.asarray(-np.log(value))
                mean = expit(old["genotype_mean_logodds__"])[idx]
                a, b = mean / value + tr.left, (1 - mean) / value + tr.right
                center = np.log(a / b)
                scale = np.sqrt(1 / a + 1 / b)
            z = rng.normal(0, .6, len(idx))
            old[old_name] = center + scale * z
            new.update({k: v for k, v in old.items() if k != old_name})
            new[new_name] = z
            error = new_lp(new) - old_lp(old) - np.log(scale).sum()
            self.assertLess(abs(error), 1.e-6)
            # Include the parent parameters, since the scale depends on them.
            order = [x.name for x in model.value_vars]
            numerical = []
            for name in order:
                for index in np.ndindex(new[name].shape):
                    dx = np.zeros_like(new[name])
                    dx[index] = 1.e-5
                    p = new_lp({**new, name: new[name] + dx})
                    q = new_lp({**new, name: new[name] - dx})
                    numerical.append((p - q) / 2.e-5)
            np.testing.assert_allclose(grad(new), numerical, rtol=1.e-4, atol=5.e-5)

    def test_image_gamma(self):
        self.check_model("image_summary", "lognormal")

    def test_image_beta(self):
        self.check_model("image_summary", "beta")

    def test_profile_gamma(self):
        self.check_model("instance", "lognormal")

    def test_profile_beta(self):
        self.check_model("instance", "beta")
