"""Independent raw-observation checks for the compressed paired posterior."""
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import expit

from dmd_1x.joint import density, inputs, model


def _observations(family, profile):
    """Include singletons and repeated image sizes within the same muscle."""
    rng = np.random.default_rng(907)
    rows = []
    image = 0
    for cell in range(4):
        for sample in range(3):
            rat = 3 * (cell // 2) + sample
            for n in ((1, 2, 2, 4) if profile else (1, 1, 1, 1)):
                image += 1
                location = 0.3 * (cell - 1) - 0.14 * sample + rng.normal(0, 0.28)
                for z in rng.normal(location, 0.46, size=n):
                    y = np.exp(z) if family == "lognormal" else expit(z) if family == "beta" else z
                    rows.append(dict(y=y, cell=cell, rat=rat, image=f"{image:04d}"))
    return pd.DataFrame(rows)


def _prior(q, header):
    # Integrate each pair of population coefficients using a full Gaussian
    # covariance. This avoids the mean/residual decomposition in paired_prior.
    x = np.column_stack((np.ones(6), np.repeat([-0.5, 0.5], 3)))
    pair = q[:12].reshape(6, 2)
    lp = 0.0
    for i, u in enumerate((pair.mean(axis=1), pair[:, 1] - pair[:, 0])):
        mu, a_sd, d_sd, centre = header[3 + i, :4]
        log_sd = q[12 + i]
        cov = x @ np.diag([a_sd**2, d_sd**2]) @ x.T + np.eye(6) * np.exp(2 * log_sd)
        lp += stats.multivariate_normal.logpdf(u, x @ [mu, 0.0], cov)
        lp += stats.norm.logpdf(log_sd, centre, 0.8)
    return lp


def _reference(q, header, frame, family, profile):
    """Evaluate every observation in the original, uncompressed hierarchy."""
    lp = _prior(q, header)
    lp += stats.norm.logpdf(q[14:18], header[1, :4], 1.6 if family == "beta" else 1.0).sum()
    if profile:
        lp += stats.norm.logpdf(q[18:22], header[2, :4], 0.9).sum()
    y = frame.y.to_numpy()
    c = frame.cell.to_numpy()
    h = 2 * frame.rat.to_numpy() + c % 2
    scale = np.exp(q[14:18])

    if family == "lognormal":
        if not profile:
            mu = q[h] - scale[c] ** 2 / 2
            return lp + stats.lognorm.logpdf(y, s=scale[c], scale=np.exp(mu)).sum()
        # A Gaussian image intercept induces compound symmetry within an
        # image. Evaluate each such block directly, including the Jacobian.
        for idx in frame.groupby("image", sort=False).indices.values():
            j = idx[0]
            v, w = scale[c[j]] ** 2, np.exp(2 * q[18 + c[j]])
            cov = v * np.eye(len(idx)) + w
            mean = np.full(len(idx), q[h[j]] - (v + w) / 2)
            lp += stats.multivariate_normal.logpdf(np.log(y[idx]), mean, cov) - np.log(y[idx]).sum()
        return lp
    if family == "beta":
        if profile:
            image = pd.factorize(frame.image)[0]
            lp += stats.norm.logpdf(q[22:]).sum()
            eta = q[h] + q[22 + image]*np.exp(q[18+c])
        else:
            eta = q[h]
        p = expit(eta)
        return lp + stats.beta.logpdf(y, p * scale[c], (1 - p) * scale[c]).sum()

    extra = np.exp(q[18:22])
    lp += (stats.expon.logpdf(extra, scale=10) + np.log(extra)).sum()
    lp += stats.norm.logpdf(q[22:26], scale=3).sum()
    a = 1 + (extra + 2) * expit(q[22:26])
    b = 1 + (extra + 2) * expit(-q[22:26])
    return lp + stats.jf_skew_t.logpdf(y, a[c], b[c], loc=q[h], scale=scale[c]).sum()


class JointDensityTest(unittest.TestCase):
    cases = (
        ("lognormal", "Area_mean", False), ("lognormal", "Area", True),
        ("beta", "Circularity_mean", False), ("beta", "Circularity", True),
        ("skew_student_t", "Pair_Correlation_integral", False),
    )

    def _design(self, family, metric, profile, variant):
        frame = _observations(family, profile)
        job = dict(id=metric, metric=metric, likelihood=family,
                   level="instance" if profile else "image_summary")
        with patch.object(inputs, "prepare", return_value=frame.copy()):
            data, initial, info, _ = model.design(job, variant)
        self.assertEqual(len(frame), info["n_obs"])
        self.assertEqual(frame.image.nunique(), info["n_images"])
        self.assertEqual(data[0, 0], len(data))
        if family != "skew_student_t":
            self.assertLess(len(data) - density.START, len(frame))
        return data, initial, info, frame

    def test_log_density_differences_against_scipy_for_all_variants(self):
        ratios = {"M2": np.sqrt(8), "M3a": 1 / stats.norm.ppf(0.975), "M3b": 2 / stats.norm.ppf(0.975)}
        rng = np.random.default_rng(280)
        for family, metric, profile in self.cases:
            for variant, ratio in ratios.items():
                with self.subTest(metric=metric, variant=variant):
                    data, initial, info, frame = self._design(family, metric, profile, variant)
                    self.assertAlmostEqual(data[4, 2], ratio * info["reference_sd"], places=12)

                    # The target drops terms that are constant in all parameters.
                    def difference(q):
                        lp = density.score(q, data, np.empty_like(q))
                        return lp - _reference(q, data, frame, family, profile)

                    baseline = difference(initial)
                    for _ in range(2):
                        q = initial + rng.normal(0, 0.3, len(initial))
                        self.assertAlmostEqual(difference(q), baseline, places=8)

    def test_gradient_against_central_differences(self):
        rng = np.random.default_rng(119)
        for family, metric, profile in self.cases:
            with self.subTest(metric=metric):
                data, initial, _, frame = self._design(family, metric, profile, "M3a")
                q = initial + rng.normal(0, 0.24, len(initial))
                grad = np.empty_like(q)
                self.assertTrue(np.isfinite(density.score(q, data, grad)))

                # Check all coordinates, including each beta image intercept.
                epsilon = 1e-5
                numerical = np.empty_like(q)
                for i, step in enumerate(epsilon * np.eye(len(q))):
                    plus = _reference(q + step, data, frame, family, profile)
                    minus = _reference(q - step, data, frame, family, profile)
                    numerical[i] = (plus - minus) / (2 * epsilon)
                np.testing.assert_allclose(grad, numerical, rtol=3e-6, atol=2e-6)
