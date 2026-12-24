"""Inspect fit evidence, render reviewed plots and assemble the offline results."""
from __future__ import annotations

import hashlib
import json
import math
import multiprocessing
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from .dataset import save_json, sha
from .stats_data import STUDY, COMPARTMENTS
from .stats_fit import PLOTS, ROOT, checkpoint, frame, prepare
from .stats_run import log


def group_id(job):
    return "__".join(job[k] for k in ("level", "axis", "view", "metric")).lower()


def groups(tasks):
    result = defaultdict(list)
    for job in tasks:
        result[group_id(job)].append(job)
    for group in result.values():
        if len(group) != (4 if group[0]["view"] == "primary" else 2):
            raise ValueError(f"Incomplete group {group_id(group[0])}")
    return result


def filename(job):
    prefix = "hierarchical_bayes"
    suffix = "_image_summary" if job["level"] == "image_summary" else ""
    if job["axis"] == "muscle":
        prefix += "_muscle"
        if job["view"] == "pooled":
            prefix += "_no_compartment"
    elif job["view"] == "pooled":
        suffix = "_no_compartment" + suffix
    return prefix + "_statistics" + suffix + ".csv"


def write_inputs():
    folder = ROOT / "inputs"
    folder.mkdir(exist_ok=True, parents=True)
    for view in ("primary", "pooled"):
        profiles = frame("instance", view).drop(columns="Image_Region")
        fields = frame("image_summary", view)
        suffix = "_no_compartment" if view == "pooled" else ""
        profiles.to_csv(folder / f"measurements_cleaned{suffix}.csv", index=False)
        for label in (("SS", "IMF") if view == "primary" else ("pooled",)):
            sub = fields[fields.Compartment.eq(COMPARTMENTS[label])]
            tag = f"_{label.lower()}" if view == "primary" else suffix
            sub.to_csv(folder / f"measurements_cleaned{tag}_summary.csv", index=False)
    (folder / "README.md").write_text(
        "These tables use µm and µm². Area_fraction is a proportion. Density and "
        "Instance_count both denote count per field. Profile_density uses profiles/µm². "
        "The historical center labels refer to the current registered tissue windows. "
        "Do not apply a second crop or concatenate primary and pooled views. "
        "The fitted instance elongation for 0206/16 uses the stored axis ratio because "
        "rounding to 1.000 put it on the lower boundary of the original model.\n"
    )


def expected_difference(posterior, scale):
    """Difference of Jones–Faddy means for the two groups in observation units."""
    from scipy.stats import jf_skew_t

    # In the original signed model the group Normal random effects have
    # zero expectation. The skew-t error does not. Its location, two shape
    # parameters and scale are specific to each arm and posterior draw.
    means = jf_skew_t.mean(
        a=np.asarray(posterior["skew_student_t_a"]), b=np.asarray(posterior["skew_student_t_b"]),
        loc=np.asarray(posterior["genotype_mean"]), scale=np.asarray(posterior["image_sigma"]),
    )
    diff = (means[..., 1] - means[..., 0]) * scale
    if not np.isfinite(diff).all():
        raise ValueError("Nonfinite skew-t mean")
    return diff


def reported(row):
    """Apply the original diagnostic cutoffs before ArviZ rounds its summaries."""
    import arviz as az
    import h5py
    from dmd_1x.hierarchical_bayes_metrics import c3_metrics

    if row is None:
        return None
    names = c3_metrics.diagnostic_var_names(row["family"], row["likelihood"], row["level"])
    with h5py.File(row["trace_path"], "r") as f:
        posterior = f["posterior"]
        samples = {k: posterior[k][:] for k in names if k in posterior}
        effects = {k: posterior[k + "_response"][:] for k in ("delta_mean", "delta_median")}
        if row["likelihood"] == "skew_student_t":
            effects["delta_expected"] = expected_difference(posterior, row["positive_scale"])
    summary = az.summary(samples, kind="diagnostics", round_to="none")
    precise = dict(rhat_max=float(summary.r_hat.max()), ess_bulk_min=float(summary.ess_bulk.min()),
                   ess_tail_min=float(summary.ess_tail.min()))
    if not all(map(math.isfinite, precise.values())):
        raise ValueError(f"Missing convergence diagnostics for {row['id']}")
    result = dict(row, **precise)
    if "delta_expected" in effects:
        result.update(c3_metrics.summarize_scalar(effects["delta_expected"], "delta_expected"))
    status, warning = c3_metrics.diagnostic_status(result)
    for key, draws in effects.items():
        rhat, bulk, tail = az.rhat(draws), az.ess(draws), az.ess(draws, method="tail")
        if not all(map(math.isfinite, (rhat, bulk, tail))):
            raise ValueError(f"Missing contrast diagnostics for {row['id']} {key}")
        if rhat > 1.01 or min(bulk, tail) < 400:
            status = "warn"
            warning = c3_metrics.combine_warning_messages([warning, key + "_mixing"])
    result.update(engine_fit_status=status, engine_warning_message=warning,
                  fit_status="warn" if "warn" in (status, row["ppc_fit_status"]) else "ok",
                  warning_message=c3_metrics.combine_warning_messages([warning, row["ppc_warning_message"]]))
    return result


def audit(job, row):
    """Independently recover effects, sample sizes and warnings from the NetCDF file."""
    import h5py
    from dmd_1x import hierarchical_bayes_metrics as hb

    data = prepare(job)
    for key in ("n_obs_wt", "n_obs_ko", "n_images_wt", "n_images_ko", "n_animals_wt",
                "n_animals_ko", "wt_label", "ko_label"):
        if row[key] != getattr(data, key):
            raise ValueError(f"Mismatch in {job['id']} {key}")
    if min(data.n_animals_wt, data.n_animals_ko) != 3:
        raise ValueError(f"Review missing animal in {job['id']}")
    if data.family == "positive" and np.min(data.observed_y) <= 0:
        raise ValueError("Invalid positive model sample")
    with h5py.File(row["trace_path"], "r") as f:
        import arviz as az
        draws = (job["chains"], job["draws"])
        if f["posterior_predictive/observed_metric"].shape != (*draws, len(data.y)):
            raise ValueError(f"Predictive sample size mismatch for {job['id']}")
        if not np.allclose(f["observed_data/observed_metric"][:], data.y):
            raise ValueError(f"Data in trace disagree with source for {job['id']}")
        effects = {}
        for key in ("delta_mean", "delta_median", "delta_expected"):
            if key == "delta_expected":
                if job["likelihood"] != "skew_student_t":
                    continue
                samples = expected_difference(f["posterior"], data.positive_scale)
            else:
                samples = f["posterior/" + key + "_response"][:]
            if samples.shape != draws or not np.isfinite(samples).all():
                raise ValueError(f"Invalid posterior for {job['id']}")
            summary = hb.c3_metrics.summarize_scalar(samples, key)
            effects[key] = dict(rhat=float(az.rhat(samples)), bulk=float(az.ess(samples)),
                                tail=float(az.ess(samples, method="tail")),
                                chain_medians=np.median(samples, axis=1).tolist())
            for name, value in summary.items():
                if not name.endswith("_summary") and not math.isclose(value, row[name], abs_tol=1e-10):
                    raise ValueError(f"Effect mismatch in {job['id']} {name}")
        divergences = f["sample_stats/diverging"][:]
        if divergences.sum() != row["divergences"]:
            raise ValueError("Incorrect divergence count")
        status, _ = hb.c3_metrics.diagnostic_status(row)
        if any(c["rhat"] > 1.01 or min(c["bulk"], c["tail"]) < 400 for c in effects.values()):
            status = "warn"
        if status != row["engine_fit_status"] or (status == "warn" and row["fit_status"] != "warn"):
            raise ValueError("Missing convergence flag")
        return {
            "id": job["id"], "status": row["fit_status"], "warning": row["warning_message"],
            "contrasts": effects,
            "divergences_by_chain": divergences.sum(axis=1).astype(int).tolist(),
            "observations": len(data.y), "rhat": row["rhat_max"],
            "ess_bulk": row["ess_bulk_min"], "ess_tail": row["ess_tail_min"],
            "predictive_above_100_percent": row.get("ppc_fraction_over_one"),
        }


def render_version():
    paths = [STUDY / "visualizations/statistics.py", STUDY / "stats_utils.py",
             STUDY.parent / "c3/hierarchical_bayes_visualization.py", STUDY / "pipeline/stats_tables.py"]
    return [sha(p) for p in paths]


def render(unit, rows, version, grouped):
    from PIL import Image
    from dmd_1x.visualizations.statistics import render_fit, render_group

    job, row = unit[0], rows[0]
    output = PLOTS / ("grouped" if grouped else "individual") / (group_id(job) if grouped else job["id"])
    token = hashlib.sha256(json.dumps([rows, version], sort_keys=True).encode()).hexdigest()
    record = output / "figures.json"
    if record.is_file():
        saved = json.loads(record.read_text())
        if saved["token"] == token and all((output / p).is_file() and sha(output / p) == digest
                                          for p, digest in saved["images"].items()):
            return [output / p for p in saved["images"]]
    df = frame(job["level"], job["view"])
    if grouped:
        paths = render_group(unit, rows, df, output)
    else:
        paths = render_fit(job, row, prepare(job), df, output)
    images = {}
    for path in paths:
        with Image.open(path) as img:
            if min(img.size) < 200:
                raise ValueError(f"Unexpected size of {path}")
            img.verify()
        images[path.name] = sha(path)
    if not {"superviolin.png", "superbeeswarm.png"}.issubset(images):
        raise ValueError(f"Missing superplots for {job['id']}")
    save_json(record, dict(token=token, images=images))
    return paths


def draw(tasks, rows, n):
    version = render_version()
    by_id = {row["id"]: row for row in rows}
    jobs = [*groups(tasks).values(), *[[j] for j in tasks]]
    plots = defaultdict(list)
    # Bound simultaneous full-size PPC arrays. Avoid recycling a worker midway
    # through a queued set of plots on older Python 3.11 process pools.
    with ProcessPoolExecutor(min(n, 12), mp_context=multiprocessing.get_context("spawn")) as pool:
        pending = {
            pool.submit(render, unit, [by_id[j["id"]] for j in unit], version, len(unit) > 1): unit
            for unit in jobs
        }
        for i, future in enumerate(as_completed(pending), 1):
            unit = pending[future]
            paths = future.result()
            for j in unit:
                plots[j["id"]].extend(paths)
            if i % 10 == 0 or i == len(jobs):
                log("Figures", i, "/", len(jobs))
    return {k: sorted(paths) for k, paths in plots.items()}


def export_tables(tasks, rows, output, preview):
    from .stats_tables import export

    tables = export(tasks, rows, output, preview=preview)
    summaries = defaultdict(list)
    for row in rows:
        summaries[filename(row)].append(row)
    for name, records in summaries.items():
        path = output / name
        pd.DataFrame(records).sort_values(["muscle", "compartment", "metric"]).to_csv(path, index=False)
        tables.append(path)
    expected = {1: 2, 5: 4} if preview else dict(enumerate((10, 20, 20, 10, 16, 8), 1))
    for number, count in expected.items():
        table = pd.read_csv(output / f"Table_{number}.csv")
        if len(table) != count or table["delta"].isna().any():
            raise ValueError(f"Missing or incomplete Table {number}")
    summary = pd.read_csv(output / "extended_summary.csv").set_index("id")
    if not summary.index.is_unique or set(summary.index) != {job["id"] for job in tasks}:
        raise ValueError("Missing or duplicate comparison in the exported summary")
    for row in rows:
        entry = summary.loc[row["id"]]
        scale = 100 if row["metric"] == "Area_fraction" else 1
        mean = "delta_expected" if "delta_expected" in row else "delta_mean"
        for column, key in [("delta", "delta_median"), ("HDI_low", "delta_median_hdi_low"),
                            ("HDI_high", "delta_median_hdi_high"), ("delta_mean", mean)]:
            if not math.isclose(entry[column], row[key] * scale, abs_tol=1e-10):
                raise ValueError(f"Bad output units: {row['id']} {column}")
    return tables


def attach_checks(tasks, rows, source):
    """Include checks only when both the original and the repeat belong to this run."""
    for job, row in zip(tasks, rows, strict=True):
        if row["engine_fit_status"] != "warn":
            continue
        repeat = dict(job, seed=job["seed"] + 100000)
        replica = reported(checkpoint(repeat, source, verify=True))
        if not replica:
            continue
        def mark(result):
            if result["delta_median_hdi_low"] > 0 or result["delta_median_hdi_high"] < 0:
                return "*"
            return "†" if result["delta_median_pd"] >= 90 else "ns"

        row.update(check_seed=repeat["seed"], check_symbol=mark(replica),
                   symbol_changed=mark(row) != mark(replica),
                   check_warning_message=replica["warning_message"])
        for suffix in ("", "_hdi_low", "_hdi_high", "_pd"):
            key = "delta_median" + suffix
            row["check_" + key] = replica[key]


def publish(tasks, source, n, *, preview):
    from dmd_1x.visualizations.stats_index import write_index

    out = ROOT / "preview" if preview else ROOT
    web = PLOTS / "preview" if preview else PLOTS
    out.mkdir(exist_ok=True, parents=True)
    web.mkdir(exist_ok=True, parents=True)
    rows = [reported(checkpoint(j, source, verify=True)) for j in tasks]
    if None in rows:
        raise ValueError("Cannot publish incomplete or stale results")
    checks = [audit(j, row) for j, row in zip(tasks, rows, strict=True)]
    attach_checks(tasks, rows, source)
    # Validate both quantities printed on the figures. Retain the broader
    # study diagnostics independently, even if the effects themselves mix well.
    unstable = [c["id"] for c in checks if any(
        v["rhat"] > 1.01 or min(v["bulk"], v["tail"]) < 400 for v in c["contrasts"].values()
    )]
    if unstable:
        log("Effect diagnostics for review:", unstable)
    statuses = dict(Counter(row["fit_status"] for row in rows))
    log("Verified posterior draws and flags", statuses)
    tables = export_tables(tasks, rows, out / "tables", preview)
    plots = draw(tasks, rows, n)
    if not preview:
        # Keep the early manuscript export in sync after a report-only rebuild.
        fields = [(j, r) for j, r in zip(tasks, rows, strict=True) if j["level"] == "image_summary"]
        field_tasks, field_rows = zip(*fields, strict=True)
        field_tables = export_tables(field_tasks, field_rows, ROOT / "image_tables", False)
        write_index(field_tasks, field_rows, field_tables, plots, PLOTS / "fields", preview=False)
    index = write_index(tasks, rows, tables, plots, web, preview=preview)
    if not index.is_file() or len(plots) != len(tasks):
        raise ValueError("Missing results in index")
    paths = {p for files in plots.values() for p in files}
    counts = dict(fits=len(tasks), statuses=statuses, figures=len(paths), groups=len(groups(tasks)),
                  contrast_warnings=unstable, independent_checks=sum("check_seed" in r for r in rows),
                  changed_symbols=[r["id"] for r in rows if r.get("symbol_changed")])
    save_json(out / "validation.json", dict(**counts, fits_checked=checks, source=source,
                                            index=str(index), tables=[str(p) for p in tables]))
    log("Verified exports", counts, index)
    return rows
