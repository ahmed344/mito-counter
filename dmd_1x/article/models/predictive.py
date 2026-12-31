"""Reproduce the 7,200 conditional posterior predictive replicates per outcome."""

import numpy as np
from scipy.special import expit

from .design import CONDITIONS

STATISTICS = ("mean", "sd", "median", "q10", "q90", "sd_field_medians", "mean_field_iqr")


def summarize(values, groups):
    stats = [values.mean(1), values.std(1), *np.quantile(values, [0.5, 0.1, 0.9], axis=1)]
    if groups:
        medians, iqrs = [], []
        for indices in groups:
            ordered = np.sort(values[:, indices], axis=-1)
            quartiles = []
            for probability in (0.25, 0.5, 0.75):
                pos = (indices.shape[1] - 1) * probability
                left, right = ordered[:, :, int(pos)], ordered[:, :, int(np.ceil(pos))]
                quartiles.append(left + (pos - int(pos)) * (right - left))
            medians.append(quartiles[1])
            iqrs.append(quartiles[2] - quartiles[0])
        stats.extend([np.concatenate(medians, axis=1).std(1), np.concatenate(iqrs, axis=1).mean(1)])
    return np.column_stack(stats)


def simulate(z, design, cell, fi, rng):
    model = design.model
    st, ng = design.d[0, 6:8].astype(int)
    eta = z[:, design.h[fi]] + np.exp(z[:, 28, None]) * z[:, st + design.b[fi]]
    if model.profile:
        eta += np.exp(z[:, 29, None]) * z[:, st + ng + fi]
    start = 29 + int(model.profile) + cell
    scale = np.exp(z[:, start, None])
    if model.kind == 5:
        area = design.exposure[fi]
        rate = rng.standard_gamma(scale, size=eta.shape) * np.exp(eta) / scale
        return rng.poisson(rate * area) / area
    if model.kind == 2:
        return np.exp(eta + scale * rng.standard_normal(eta.shape))
    weight = expit(z[:, start + 16, None])
    if model.kind == 7:
        pick = rng.random(eta.shape) < weight
    else:
        pick = rng.binomial(1, weight, size=eta.shape)
    sd = scale + pick * np.exp(z[:, start + 8, None])
    center = eta - pick * z[:, start + 24, None]
    if model.kind == 7:
        return np.exp(center) * rng.standard_gamma(sd ** (-2)) * sd**2
    sim = expit(center + sd * rng.standard_normal(eta.shape))
    return np.round(sim, 3) if model.kind == 1 else sim


def predict(metric, design, theta):
    model = design.model
    seed = 72159263 if model.kind == 7 else 47202131
    selected = np.rint(np.linspace(0, theta.shape[1] - 1, 1800)).astype(int)
    if len(np.unique(selected)) != 1800:
        raise ValueError("Need at least 1,800 retained draws for predictive checks")
    for cell in range(8):
        mask = design.cell[design.fi] == cell
        fields = design.fi[mask]
        groups = []
        if model.profile:
            counts = np.unique(fields, return_counts=True)[1]
            starts = counts.cumsum() - counts
            groups = [
                starts[counts == n, None] + np.arange(n) for n in np.unique(counts[counts >= 8])
            ]
            if not groups:
                raise ValueError("No fields with at least eight eligible profiles")
        observed = summarize(design.y[mask][None, :], groups)[0]
        replications = np.empty((4, 1800, len(observed)))
        for chain in range(4):
            rng = np.random.default_rng(
                np.random.SeedSequence([seed, model.prediction_index, cell, chain])
            )
            for start in range(0, 1800, 180):
                sl = slice(start, start + 180)
                simulations = simulate(theta[chain, selected[sl], :], design, cell, fields, rng)
                replications[chain, sl] = summarize(simulations, groups)
        if not np.isfinite(replications).all():
            raise ValueError("Non-finite posterior predictive results")
        muscle, compartment = CONDITIONS[cell % 4]
        for j, value in enumerate(observed):
            low, median, high = np.quantile(replications[:, :, j], [0.025, 0.5, 0.975])
            yield {
                "metric": metric,
                "cell": cell,
                "genotype": ("WT", "DMD")[cell // 4],
                "muscle": muscle,
                "compartment": compartment,
                "stat": STATISTICS[j],
                "extra": j >= 3,
                "observed": value,
                "adopted_flag": value < low or value > high,
                "adopted_p025": low,
                "adopted_median": median,
                "adopted_p975": high,
            }
