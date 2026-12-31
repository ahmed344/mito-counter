"""Reconstruct the M1 rat coordinates and check response units in saved traces."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import arviz as az
import h5py
import numpy as np
import pandas as pd
from scipy.special import expit, logit

from dmd_1x.hierarchical_bayes_metrics import c3_metrics as engine
from . import stats_fit
from .rat_coordinates import BetaRat, GammaRat


def coordinates(data, posterior):
    """Reconstruct sampler values from posterior draws on the model scale."""
    rats = posterior["animal_mean"][:]
    mu = posterior["genotype_mean"][:, :][:, :, data.genotype_idx_animal]
    if data.likelihood_name == "skew_student_t":
        z = posterior["animal_offset"][:]
        restored = mu + posterior["animal_sigma"][:][..., None] * z
    elif data.likelihood_name == "beta":
        tr = BetaRat(data)
        k = posterior["kappa_animal"][:][..., None]
        a = np.maximum(mu * k, engine.SMALL_VALUE) + tr.left
        b = np.maximum((1 - mu) * k, engine.SMALL_VALUE) + tr.right
        center = np.log(a / b)
        scale = np.sqrt(1 / a + 1 / b)
        z = (logit(rats) - center) / scale
        restored = expit(center + scale * z)
    elif data.likelihood_name == "lognormal":
        tr = GammaRat(data)
        center = np.log(mu)
        variance = np.log1p(posterior["animal_variance"][:][..., None] / mu**2)
        if tr.anchor is not None:
            variance = 1 / (1 / variance + tr.precision)
            center += tr.precision * variance * (tr.anchor - center)
        z = (np.log(rats) - center) / np.sqrt(variance)
        restored = np.exp(center + np.sqrt(variance) * z)
    else:
        raise ValueError(data.likelihood_name)
    np.testing.assert_allclose(restored, rats, rtol=1.e-9, atol=1.e-12)
    return {"rat": rats, "coordinate": z}


def check(job, path):
    """Check all chains for mixing and sampled draws for the original estimands."""
    data = stats_fit.prepare(job)
    with h5py.File(path) as trace:
        posterior = trace["posterior"]
        stats = trace["sample_stats"]
        energy = stats["energy"][:]
        if energy.shape != (job["chains"], job["draws"]):
            raise ValueError(f"Incorrect trace size for {job['id']}")
        values = coordinates(data, posterior)
        # A systematic subset across each chain bounds the cost of recomputing
        # conditional medians for the largest profile and skew-t models.
        index = np.linspace(0, job["draws"] - 1, 21, dtype=int)
        subset = {k: posterior[k][:, index] for k in engine.prior_median_var_names(data)}
        if job["level"] == "image_summary":
            np.testing.assert_allclose(subset["image_mean"],
                                       values["rat"][:, index][:, :, data.animal_idx_image])
        med = engine.genotype_response_median_draws(data, subset)["delta_median"]
        np.testing.assert_allclose(med, posterior["delta_median_response"][:, index], atol=1.e-10)
        scale = 1 if data.family == "bounded" else data.positive_scale
        mean = np.diff(posterior["genotype_mean"][:], axis=2)[..., 0] * scale
        np.testing.assert_allclose(mean, posterior["delta_mean_response"][:], atol=1.e-10)
        result = dict(id=job["id"], bfmi_min=float(az.bfmi(energy).min()),
                      max_depth_hits=int(stats["reached_max_treedepth"][:].sum()),
                      divergences=int(stats["diverging"][:].sum()), checked_medians=med.size)
    for k, draws in values.items():
        if not np.isfinite(draws).all():
            raise ValueError(f"Invalid rat draws for {job['id']}")
        diag = az.summary({k: draws}, kind="diagnostics", round_to="none")
        if not np.isfinite(diag.values).all():
            raise ValueError(f"Missing rat diagnostics for {job['id']}")
        result[k + "_rhat"] = diag.r_hat.max()
        result[k + "_bulk"] = diag.ess_bulk.min()
        result[k + "_tail"] = diag.ess_tail.min()
        result[k + "_mixing_flag"] = bool((diag.r_hat > 1.01).any() or
                                          (diag[["ess_bulk", "ess_tail"]] < 400).any().any())
    return result


def verify(preview=False):
    root = stats_fit.ROOT
    target = root / "preview" if preview else root
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest["source"] != stats_fit.fingerprint():
        raise ValueError("The sampling inputs or implementation changed")
    jobs = manifest["jobs"][:20] if preview else manifest["jobs"]
    table = pd.read_csv(target / "tables/extended_summary.csv").set_index("id")
    if not table.index.is_unique or set(table.index) != {j["id"] for j in jobs}:
        raise ValueError("Inconsistent contrasts")
    results = []
    for job in jobs:
        row = stats_fit.checkpoint(job, manifest["source"], verify=True)
        if not row:
            raise ValueError(f"Invalid trace for {job['id']}")
        record = check(job, Path(row["trace_path"]))
        if record["divergences"] != table.loc[job["id"], "divergences"]:
            raise ValueError(f"Inconsistent divergence count for {job['id']}")
        results.append(record)
    report = pd.DataFrame(results)
    report.to_csv(target / "rat_diagnostics.csv", index=False)
    print(report[["max_depth_hits", "divergences", "rat_mixing_flag",
                  "coordinate_mixing_flag", "checked_medians"]].sum())
    print("Minimum BFMI", report.bfmi_min.min())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", action="store_true")
    verify(**vars(parser.parse_args()))
