"""Fitted field, rat and genotype summaries for the article estimand."""

import numpy as np
from scipy.special import expit, gammainc, gammaincinv, ndtr


def mixture_median(p, shift, sd, sd2, kind):
    """Solve on the unit-mean gamma scale or zero-location normal scale."""
    if kind == 7:
        a, b = sd ** (-2), sd2 ** (-2)
        factor = np.exp(shift)
        x1 = gammaincinv(a, 0.5) / a
        x2 = gammaincinv(b, 0.5) / (b * factor)

        def cdf(x):
            return (1 - p) * gammainc(a, x * a) + p * gammainc(b, x * b * factor)
    else:
        x1, x2 = np.zeros_like(shift), -shift

        def cdf(x):
            return (1 - p) * ndtr(x / sd) + p * ndtr((x + shift) / sd2)

    lo, hi = np.minimum(x1, x2), np.maximum(x1, x2)
    for _ in range(39):
        midpoint = (lo + hi) * 0.5
        upper = cdf(midpoint) > 0.5
        lo, hi = np.where(upper, lo, midpoint), np.where(upper, midpoint, hi)
    # The rounded models used the last evaluated midpoint in the original code.
    result = midpoint if kind == 1 else (lo + hi) * 0.5
    if not np.allclose(cdf(result), 0.5, rtol=0, atol=2e-8):
        raise ValueError("Mixture quantile solver did not converge")
    return result


def fitted_fields(z, design):
    st, ng = design.d[0, 6:8].astype(int)
    eta = z[:, design.h] + np.exp(z[:, 28:29]) * z[:, st + design.b]
    if design.model.profile:
        eta += np.exp(z[:, 29:30]) * z[:, st + ng :]
    if not design.model.mixture:
        return np.exp(eta)
    sd = np.exp(z[:, 30:38])
    sd2 = sd + np.exp(z[:, 38:46])
    weights = expit(z[:, 46:54])
    shift = mixture_median(weights, z[:, 54:62], sd, sd2, design.model.kind)[:, design.cell]
    if design.model.kind == 7:
        return np.exp(eta) * shift
    return expit(eta + shift)


def rat_summary(values, weights, density):
    if density:
        return values @ weights / weights.sum()
    order = np.argsort(values, axis=1)
    cumulative = weights[order].cumsum(axis=1)
    index = np.argmax(2 * cumulative >= weights.sum(), axis=1)
    rows = np.arange(len(values))
    return values[rows, order[rows, index]]


def derive(theta, design):
    chains, draws, parameters = theta.shape
    samples = theta.reshape(-1, parameters)
    out = np.empty((len(samples), 24))
    density = not design.model.profile
    weights = design.exposure if density else design.n
    for start in range(0, len(samples), 500):
        sl = slice(start, start + 500)
        v = fitted_fields(samples[sl], design)
        for group in range(24):
            keep = design.h == group
            out[sl, group] = rat_summary(v[:, keep], weights[keep], density)
    if not np.isfinite(out).all() or np.min(out) <= 0:
        raise ValueError("Invalid response-scale fitted values")
    rats = out.reshape(chains, draws, 6, 4)
    sample = rats.reshape(chains, draws, 2, 3, 4).mean(axis=3).reshape(chains, draws, 8)
    return rats, sample
