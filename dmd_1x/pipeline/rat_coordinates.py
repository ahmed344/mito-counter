"""M1 sampling coordinates for the corrected DMD cohort.

The Gamma and Beta random variables, their parent distributions and all
observations stay in the original model. Only the sampler's unconstrained
coordinates change. Each scale is positive and the Jacobian includes it.
"""
from __future__ import annotations

import numpy as np
import pytensor.tensor as pt
from pymc.logprob.transforms import Transform
from pymc.model.transform.conditioning import change_value_transforms


def _image_values(data):
    """One value per image to choose a scale, never to replace observations."""
    if data.model_level == "image_summary":
        return data.y, data.animal_idx_obs
    counts = np.bincount(data.image_idx_obs)
    if len(counts) != len(data.animal_idx_image) or not counts.all():
        raise ValueError("Missing or empty image in the M1 profile hierarchy")
    means = np.bincount(data.image_idx_obs, weights=data.y) / counts
    return means, data.animal_idx_image


class GammaRat(Transform):
    """Rescale log rat means by a function of the Gamma squared CV."""
    name = "ratdev"
    ndim_supp = 0

    def __init__(self, data):
        self.anchor = None
        if data.model_level == "instance":
            # Profile models have a latent mean for each image. Blend the
            # prior coordinates with a fixed estimate of rat-level precision
            # to avoid tight coupling to group means in well observed rats.
            x, rat = _image_values(data)
            n = np.bincount(rat)
            mean = np.bincount(rat, weights=x) / n
            s2 = np.mean(np.square(x - mean[rat]))
            self.anchor = np.log(mean)
            self.precision = n / np.maximum(np.log1p(s2 / mean**2), 1.e-6)

    def center_scale(self, inputs):
        # PyTensor GammaRV takes shape and scale, not rate.
        shape, scale = inputs[-2:]
        center = pt.log(shape * scale)
        variance = pt.log1p(1 / shape)
        if self.anchor is not None:
            weight = 1 / (1 + self.precision * variance)
            center = weight * center + (1 - weight) * self.anchor
            variance = weight * variance
        return center, pt.sqrt(variance)

    def forward(self, value, *inputs):
        c, s = self.center_scale(inputs)
        return (pt.log(value) - c) / s

    def backward(self, value, *inputs):
        c, s = self.center_scale(inputs)
        return pt.exp(c + s * value)

    def log_jac_det(self, value, *inputs):
        c, s = self.center_scale(inputs)
        return c + s * value + pt.log(s)


class BetaRat(Transform):
    """Scale rat logits using the Beta shapes and fixed image summaries."""
    name = "betadev"
    ndim_supp = 0

    def __init__(self, data):
        x, rat = _image_values(data)
        if not ((x > 0) & (x < 1)).all():
            raise ValueError("Expected Beta observations strictly inside (0, 1)")
        k = np.mean(x) * (1 - np.mean(x)) / max(np.var(x), 1.e-12) - 1
        self.left = np.bincount(rat, weights=x) * max(0., k)
        self.right = np.bincount(rat, weights=1-x) * max(0., k)

    def center_scale(self, inputs):
        a = inputs[-2] + self.left
        b = inputs[-1] + self.right
        return pt.log(a / b), pt.sqrt(1 / a + 1 / b)

    def forward(self, value, *inputs):
        c, s = self.center_scale(inputs)
        return (pt.log(value) - pt.log1p(-value) - c) / s

    def backward(self, value, *inputs):
        c, s = self.center_scale(inputs)
        return pt.sigmoid(c + s * value)

    def log_jac_det(self, value, *inputs):
        c, s = self.center_scale(inputs)
        u = c + s * value
        return pt.log(s) - pt.softplus(u) - pt.softplus(-u)


def scaled_model(model, data):
    """Use only the tested M1 families. Signed models already use offsets."""
    if data.likelihood_name == "skew_student_t":
        return model
    transform = {"lognormal": GammaRat, "beta": BetaRat}[data.likelihood_name](data)
    return change_value_transforms(model, {"animal_mean": transform})
