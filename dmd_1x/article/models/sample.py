"""Numerical checks, four-chain sampling and verified replay."""

import hashlib
import json
import time
from pathlib import Path

import numpy as np


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check_gradient(design):
    """Check all shared coordinates and a spread of component and field effects."""
    from .likelihood import score

    q = design.q + np.random.default_rng(design.model.seed).normal(0, 0.1, len(design.q))
    gradient = np.empty_like(q)
    scratch = np.empty_like(q)
    logp = score(q, design.d, gradient)
    if not np.isfinite(logp) or not np.isfinite(gradient).all():
        raise ValueError("Non-finite log density or gradient")
    shared = int(design.d[0, 6])
    errors = []
    step = 1e-5
    for i in [*range(shared), *np.linspace(shared, len(q) - 1, 28, dtype=int)]:
        saved = q[i]
        q[i] = saved + step
        hi = score(q, design.d, scratch)
        q[i] = saved - step
        lo = score(q, design.d, scratch)
        q[i] = saved
        numerical = (hi - lo) / (2 * step)
        errors.append(abs(gradient[i] - numerical) / (1 + abs(numerical)))
    if not np.isfinite(errors).all() or max(errors) >= 2e-4:
        raise ValueError(f"Gradient check failed, maximum scaled error {np.max(errors)}")
    return float(max(errors))


def fit(design, destination):
    """Run only the final selected configuration of one outcome."""
    import nutpie
    from nutpie.compile_pymc import CompiledPyMCModel

    from dmd_1x.joint.density import expand_fn

    from .likelihood import logp_fn

    if nutpie.__version__ != "0.16.8":
        raise RuntimeError("The study's compiled sampler requires nutpie==0.16.8")
    n = len(design.q)
    model = design.model

    def initial(seed):
        width = np.full(n, 0.19)
        width[:24] = 0.23 * model.scale
        return design.q + width * np.random.default_rng(seed).standard_normal(n)

    compiled = CompiledPyMCModel(
        dims={},
        _n_dim=n,
        _coords={},
        _shapes={"theta": (n,)},
        compiled_logp_func=logp_fn,
        compiled_expand_func=expand_fn,
        initial_point_func=initial,
        shared_data={},
        user_data=design.d,
        n_expanded=n,
        shape_info=(["theta"], [slice(0, n)], [(n,)]),
        logp_func=None,
        expand_func=None,
    )
    options = {} if model.depth is None else {"maxdepth": model.depth}
    start = time.monotonic()
    result = nutpie.sample(
        compiled,
        chains=4,
        cores=4,
        tune=model.tune,
        draws=model.draws,
        target_accept=model.target,
        seed=model.seed,
        progress_bar=False,
        save_warmup=False,
        **options,
    )
    stats = result.sample_stats
    keys = ("energy", "logp", "diverging", "maxdepth_reached", "n_steps", "mean_tree_accept")
    pending = destination.with_suffix(".partial.npz")
    np.savez(
        pending,
        theta=result.posterior.theta.values,
        seed=model.seed,
        tune=model.tune,
        accept=model.target,
        design_key=design.key,
        elapsed=time.monotonic() - start,
        **{k: stats[k].values for k in keys},
    )
    pending.replace(destination)


def load_chain(folder, metric, design):
    """Check archived source files or locally fitted chains against the inputs."""
    from .likelihood import score

    model = design.model
    paths = [p for p in (folder / f"{metric}.npz", folder / model.archive) if p.is_file()]
    if len(paths) != 1:
        raise ValueError(f"Expected exactly one chain for {metric} in {folder}")
    path = paths[0]
    sha = digest(path)
    with np.load(path, allow_pickle=False) as archive:
        if "design_key" in archive:
            if str(archive["design_key"]) != design.key:
                raise ValueError(f"Measurement design changed for {metric}")
        else:
            known = json.loads(Path(__file__).with_name("archive.json").read_text())[metric]
            if known["sha256"] != sha or known["design"] != design.key:
                raise ValueError(f"Unrecognised archive or inconsistent measurements for {metric}")
        if (int(archive["seed"]), int(archive["tune"]), float(archive["accept"])) != (
            model.seed,
            model.tune,
            model.target,
        ):
            raise ValueError(f"Incorrect final sampling settings for {metric}")
        theta = archive["theta"]
        if theta.shape != (4, model.draws, len(design.q)) or not np.isfinite(theta).all():
            raise ValueError(f"Invalid parameter draws for {metric}")
        stats = {k: archive[k] for k in ("energy", "logp", "diverging", "maxdepth_reached")}
    if any(v.shape != theta.shape[:2] or not np.isfinite(v).all() for v in stats.values()):
        raise ValueError(f"Invalid sample statistics for {metric}")
    for chain in range(4):
        for i in (0, model.draws // 2, -1):
            logp = score(theta[chain, i], design.d, np.empty_like(design.q))
            if not np.isclose(logp, stats["logp"][chain, i], rtol=1e-10, atol=1e-8):
                raise ValueError(f"Posterior and measurement design disagree for {metric}")
    return theta, stats, path.name, sha


def mixing(values):
    import arviz as az

    ds = az.convert_to_dataset({"theta": values})
    rhat = az.rhat(ds, method="rank")["theta"].values
    bulk = az.ess(ds, method="bulk")["theta"].values
    tail = az.ess(ds, method="tail")["theta"].values
    if not all(np.isfinite(v).all() for v in (rhat, bulk, tail)):
        raise ValueError("Non-finite convergence diagnostic")
    return {
        "rhat_max": float(rhat.max()),
        "ess_bulk_min": float(bulk.min()),
        "ess_tail_min": float(tail.min()),
        "flags": int(np.sum((rhat > 1.01) | (bulk < 400) | (tail < 400))),
    }


def diagnostics(metric, design, theta, stats, path, sha, sample):
    import arviz as az

    from ..tables import contrast_plan

    model = design.model
    energy = float(np.min(az.bfmi(stats["energy"])))
    if not np.isfinite(energy):
        raise ValueError("Invalid BFMI")
    parameters = mixing(theta)
    cells = mixing(sample)
    plan = list(contrast_plan())
    contrasts = mixing(sample @ np.column_stack([row[-1] for row in plan]))
    divergent = int(stats["diverging"].sum())
    depth = int(stats["maxdepth_reached"].sum())
    return dict(
        metric=metric,
        family=model.family,
        file=path,
        sha256=sha,
        design=design.key,
        seed=model.seed,
        tune=model.tune,
        draws=model.draws,
        target=model.target,
        parameters=theta.shape[-1],
        divergences=divergent,
        maxdepth=depth,
        bfmi_min=energy,
        **parameters,
        **{"cell_" + k: v for k, v in cells.items()},
        **{"contrast_" + k: v for k, v in contrasts.items()},
        flag=bool(
            divergent
            or depth
            or energy < 0.30
            or parameters["flags"]
            or cells["flags"]
            or contrasts["flags"]
        ),
    )
