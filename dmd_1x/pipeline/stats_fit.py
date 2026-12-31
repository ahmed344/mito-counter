"""Independent, restartable DMD fits. Never read a result from the HDD study."""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import sys
import time
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

from .dataset import MEASUREMENTS, RESULTS, VIEW, save_json, sha
from .stats_data import GENOTYPES, MUSCLES, STUDY, load_frame

ROOT = RESULTS / "statistics_scaled"
PLOTS = VIEW / "statistics_scaled"


def fingerprint():
    """Identify the measured inputs and the implementation of the posterior."""
    files = [
        MEASUREMENTS / name for name in ("fields.csv", "measurements_cleaned.csv")
    ] + [
        STUDY / "hierarchical_bayes_metrics.py",
        STUDY.parent / "c3/hierarchical_bayes_metrics.py",
        STUDY / "pipeline/stats_data.py",
        STUDY / "pipeline/rat_coordinates.py",
        Path(__file__),
    ]
    return dict(
        hashes={str(p.relative_to(STUDY.parent)): sha(p) for p in files},
        packages={name: version(name) for name in ("pymc", "arviz", "pytensor", "numpy", "pandas", "scipy")},
        python=sys.version.split()[0],
    )


def signature(job, source):
    return hashlib.sha256(json.dumps([job, source], sort_keys=True).encode()).hexdigest()


def folder(job, source):
    return ROOT / "fits" / job["id"] / signature(job, source)[:16]


def checkpoint(job, source, verify=False):
    base = folder(job, source)
    trace, meta = base / "trace.nc", base / "complete.json"
    if not (trace.is_file() and meta.is_file()):
        return None
    try:
        record = json.loads(meta.read_text())
        if record["signature"] != signature(job, source) or record["job"] != job:
            return None
        if record["bytes"] != trace.stat().st_size or (verify and sha(trace) != record["sha256"]):
            return None
        row = record["result"]
        if row["trace_path"] == str(trace) and row["fit_status"] in ("ok", "warn"):
            return row
    except (OSError, KeyError, TypeError, ValueError):
        pass
    return None


@lru_cache(maxsize=4)
def frame(level, view):
    return load_frame(level, view)


def prepare(job):
    """Reuse the original animal, image, and profile hierarchies verbatim."""
    from dmd_1x import hierarchical_bayes_metrics as hb
    import numpy as np

    df = frame(job["level"], job["view"])
    labels = GENOTYPES
    if job["axis"] == "muscle":
        labels = MUSCLES
        df = df.rename(columns={"Condition": "Muscle", "Muscle": "Condition"})
    positive, bounded, real = hb.fit_likelihood_arguments(SimpleNamespace(**job), job["level"])
    args = dict(df=df, muscle=job["muscle"], compartment=job["compartment"], metric=job["metric"],
                positive_likelihood=positive, bounded_likelihood=bounded)
    if job["level"] == "instance":
        data = hb.prepare_instance_metric_data(**args)
    else:
        data = hb.prepare_image_summary_metric_data(**args, real_likelihood=real)
    if (data.wt_label, data.ko_label) != tuple(labels.values()):
        raise ValueError(f"Wrong direction for {job['id']}: {data.wt_label}, {data.ko_label}")
    if not np.isfinite(data.y).all() or data.likelihood_name != job["likelihood"]:
        raise ValueError(f"Invalid observations or likelihood for {job['id']}")
    return data


def clean(row):
    """Keep JSON strict, including undefined optional legacy Bayes factors."""
    result = {}
    for key, value in row.items():
        if hasattr(value, "item"):
            value = value.item()
        result[key] = None if isinstance(value, float) and not math.isfinite(value) else value
    return result


def fit(job, source):
    import arviz as az
    import numpy as np
    from dmd_1x import hierarchical_bayes_metrics as hb
    from .rat_coordinates import scaled_model

    base = folder(job, source)
    base.mkdir(parents=True, exist_ok=True)
    if checkpoint(job, source, verify=True):
        return "cached"
    if shutil.disk_usage(base).free < 15 * (1 << 30):
        raise OSError("Insufficient SSD space for parallel traces")
    started = time.monotonic()
    data = prepare(job)
    model = scaled_model(hb.c3_metrics.build_model(data), data)
    idata, seconds = hb.c3_metrics.sample_model(
        model, draws=job["draws"], tune=job["tune"], chains=job["chains"],
        cores=job["chains"], target_accept=job["target_accept"], random_seed=job["seed"],
    )
    row = hb.summarize_dmd_1x_model(data, idata, seconds, job["seed"], job["compartment"])
    idata = hb.c3_metrics.attach_posterior_predictive(model, idata, job["seed"] + 10000)
    idata = hb.c3_metrics.attach_response_scale_posterior(data=data, idata=idata)
    idata.attrs.update(compartment=job["compartment"], fit_stem=job["id"], signature=signature(job, source))
    if job["metric"] == "Area_fraction":
        predictions = idata.posterior_predictive["observed_metric"].values * data.positive_scale
        row["ppc_fraction_over_one"] = int(np.sum(predictions > 1))
        row["ppc_fraction_total"] = int(predictions.size)
    for name in ("delta_mean", "delta_median"):
        values = idata.posterior[name + "_response"].values
        if values.shape != (job["chains"], job["draws"]) or not np.isfinite(values).all():
            raise ValueError(f"Invalid samples for {name}")
        if not np.isclose(np.median(values), row[name], rtol=1e-8, atol=1e-12):
            raise ValueError(f"Trace and estimate differ for {name}")
    if not all(math.isfinite(row[key]) for key in ("rhat_max", "ess_bulk_min", "ess_tail_min")):
        raise ValueError("Missing diagnostics")
    if job["axis"] == "muscle":
        row.update(contrast_axis="muscle", stratified_genotype=job["muscle"])
    trace = base / "trace.nc"
    temp = base / "trace.pending.nc"
    az.to_netcdf(idata, temp)
    temp.replace(trace)
    row.update(job, sampling_draws=job["draws"], sampling_tune=job["tune"],
               sampling_target_accept=job["target_accept"], attempt=1, trace_path=str(trace),
               wall_seconds_total=time.monotonic() - started)
    save_json(base / "complete.json", dict(job=job, signature=signature(job, source), result=clean(row),
                                        bytes=trace.stat().st_size, sha256=sha(trace)))
    return row["fit_status"]


def run_job(job, source):
    """Keep sampler progress and subprocess output out of the parent log."""
    import traceback
    import gc
    base = folder(job, source)
    base.mkdir(parents=True, exist_ok=True)
    with (base / "sampling.log").open("a") as log:
        fds = (os.dup(1), os.dup(2))
        try:
            os.dup2(log.fileno(), 1)
            os.dup2(log.fileno(), 2)
            print(time.ctime(), job, flush=True)
            return fit(job, source)
        except Exception:
            traceback.print_exc()
            raise
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
            for dest, old in enumerate(fds, 1):
                os.dup2(old, dest)
                os.close(old)
            gc.collect()
