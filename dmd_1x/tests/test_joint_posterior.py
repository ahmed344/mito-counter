"""Verify reconstructed population effects and response summaries independently."""

import unittest
from unittest.mock import Mock

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import expit

from dmd_1x.joint import posterior as post


def _hierarchy():
    header = np.zeros((5, 8))
    header[3, :3] = [0.23, 0.79, 0.47]
    header[4, :3] = [-0.38, 0.54, 0.31]
    theta = np.zeros(26)
    theta[:12] = [0.1, 0.6, -0.5, 0.4, 0.3, -0.6, 0.2, 0.6, 0.8, 0.1, 0.7, -0.9]
    theta[12:14] = np.log([0.48, 0.63])
    return header, theta


class PopulationDrawsTest(unittest.TestCase):
    def test_exact_conditional_gaussian_moments(self):
        header, theta = _hierarchy()
        # Direct regression for 12 muscle-specific observations. The two
        # observations from each rat have a full 2 x 2 residual covariance.
        pair = np.array([[1, -0.5], [1, 0.5]])
        within = pair @ np.diag(np.exp(2 * theta[12:14])) @ pair.T
        residual_precision = np.kron(np.eye(6), np.linalg.inv(within))
        cells = np.array([[1, m, g, g*m] for g in (-0.5, 0.5) for m in (-0.5, 0.5)])
        design = cells[[0, 1] * 3 + [2, 3] * 3]
        prior_mean = np.r_[header[3:5, 0], 0, 0]
        prior_precision = np.diag(np.r_[header[3:5, 1], header[3:5, 2]] ** -2)
        cov = np.linalg.inv(prior_precision + design.T @ residual_precision @ design)
        mean = cov @ (prior_precision @ prior_mean + design.T @ residual_precision @ theta[:12])

        # Symmetric quadrature points give exact first and second moments for
        # an affine transform, avoiding an arbitrary Monte Carlo tolerance.
        points = np.vstack([np.eye(4), -np.eye(4)]) * 2
        normals = iter([points[:, :2], points[:, 2:]])
        rng = Mock()
        rng.normal.side_effect = lambda loc, scale: loc + scale * next(normals)
        draws = post.population_draws(np.tile(theta, (8, 1)), header, rng)
        np.testing.assert_allclose(draws.mean(0), cells @ mean, atol=1e-13)
        np.testing.assert_allclose(np.cov(draws.T, ddof=0), cells @ cov @ cells.T, atol=1e-13)

    def test_interaction_orientation_and_joint_draw_alignment(self):
        cells = np.array([[[10, 14, 11, 12], [8, 2, 5, 6]]], dtype=float)
        np.testing.assert_array_equal(post.contrasts(cells),
                                      [[[1, -2, 4, 1, -3], [-3, 4, -6, 1, 7]]])

    def test_integer_weights_match_expanded_lower_median(self):
        values = np.array([[9.0, 1.0, 0.0], [1.0, 9.0, 4.0]])
        for weights in (np.array([3, 2, 1]), np.array([1, 1, 5])):
            expanded = np.repeat(values, weights, axis=1)
            expected = np.quantile(expanded, 0.5, axis=1, method="inverted_cdf")
            np.testing.assert_array_equal(post.weighted(values, weights), expected)


def _fixture(family, profile, metric, n=250):
    header, theta = _hierarchy()
    header[0, 1:3] = [family, profile]
    theta[14:18] = np.log([0.22, 0.31, 0.42, 0.53])
    if family == post.BETA:
        theta[14:18] = np.log([5, 9, 20, 32])
    theta[18:22] = np.log([0.17, 0.31, 0.29, 0.40])
    if profile and family == post.BETA:
        theta = np.r_[theta[:22], np.linspace(-1.6, 1.4, 12)]
    elif family == post.SKEW:
        theta[18:22] = np.log([3, 5, 8, 10])
        theta[22:26] = [-0.6, 0.8, 0.2, -0.3]
    rows = []
    for cell in range(4):
        for r, count in enumerate([1, 4, 1] if profile else [1, 2, 3]):
            h = 2 * (3 * (cell // 2) + r) + cell % 2
            for j in range(count):
                rows.append(dict(h=h, i=3 * cell + r if profile else len(rows),
                                 cell=cell, y=0.25 + 0.12 * r + 0.06 * j))
    frame = pd.DataFrame(rows)
    return dict(metric=metric, seed=728), header, frame, np.tile(theta, (1, n, 1))


class ResponseScaleTest(unittest.TestCase):
    def test_typical_and_sampled_medians_against_scipy(self):
        for family, profile, metric in (
            (post.LOGNORMAL, False, "Area_fraction"), (post.LOGNORMAL, False, "Elongation_mean"),
            (post.BETA, False, "Circularity_mean"), (post.BETA, True, "Solidity"),
            (post.SKEW, False, "Pair_Correlation_integral"),
        ):
            with self.subTest(metric=metric):
                job, header, frame, q = _fixture(family, profile, metric)
                arrays, _, _, _ = post.calculate(job, header, frame, q)
                t = q[0, 0]
                for c in range(4):
                    group = frame.loc[frame.cell == c]
                    unit = t[group.h.to_numpy()]
                    if profile:
                        unit = unit + np.exp(t[18+c]) * t[22 + group.i.to_numpy()]
                    typical = arrays["link_cell"][0, :, c]
                    scale = np.exp(t[14+c])
                    units = 100 if metric == "Area_fraction" else 1

                    def distribution(location):
                        if family == post.LOGNORMAL:
                            return stats.lognorm(s=scale, loc=int(metric == "Elongation_mean"),
                                                 scale=np.exp(location - scale**2/2))
                        if family == post.BETA:
                            return stats.beta(scale * expit(location), scale * expit(-location))
                        nu = 2 + np.exp(t[18+c])
                        return stats.jf_skew_t(1 + nu * expit(t[22+c]), 1 + nu * expit(-t[22+c]),
                                               loc=location, scale=scale)

                    expected = np.quantile(distribution(unit).median(), 0.5, method="inverted_cdf")
                    np.testing.assert_allclose(arrays["median_cell"][0, :, c], units * expected, atol=1e-12)
                    np.testing.assert_allclose(arrays["typical_cell"][0, :, c],
                                               units * distribution(typical).median(), atol=1e-12)
                    np.testing.assert_allclose(arrays["mean_cell"][0, :, c],
                                               units * distribution(typical).mean(), atol=1e-12)

    def test_marginalized_lognormal_field_restoration(self):
        # The middle rat contributes 4/6 profiles. Its image therefore sets
        # the sampled median on every draw, regardless of image rank.
        job, header, frame, q = _fixture(post.LOGNORMAL, True, "Elongation", n=12000)
        arrays, _, _, _ = post.calculate(job, header, frame, q)
        t = q[0, 0]
        for c in range(4):
            image = frame.loc[frame.i == 3*c + 1]
            residual, field = np.exp(2 * t[[14+c, 18+c]])
            shift = (residual + field) / 2
            prior = t[image.h.iloc[0]] - shift
            variance = 1 / (1 / field + len(image) / residual)
            mean = variance * (prior / field + np.log(image.y).sum() / residual)
            values = np.log(arrays["median_cell"][0, :, c] - 1)
            self.assertLess(abs(values.mean() - mean), 6 * np.sqrt(variance / len(values)))
            self.assertLess(abs(values.var() - variance), 6 * variance * np.sqrt(2 / len(values)))
            np.testing.assert_allclose(arrays["typical_cell"][0, :, c],
                                       1 + np.exp(arrays["link_cell"][0, :, c] - shift))
