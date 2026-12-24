"""Export the corrected DMD run in study panel order and as complete comparisons."""

from __future__ import annotations

from collections import defaultdict
from math import isfinite
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from dmd_1x import paper_tables as paper
from . import stats_data


def unit(metric):
    """Display unit for observations, including the two new image metrics."""
    if metric == "Area_fraction":
        return "%"
    if metric == "Density":
        return "profiles/image"
    if metric == "Profile_density":
        return "profiles/µm²"
    if metric == paper.CV or metric.startswith(("Elongation", "Solidity", "Circularity")):
        return "unitless"
    if metric.startswith(("Area", "Corrected_area", "Voronoi_Cell_Area", "Ripley_L")):
        return "µm²"
    return "µm"


def _samples(frame, job):
    """Keep observed zeros for ranks, and reconstruct the exact model denominator."""
    genotype = job["axis"] == "genotype"
    fixed, varying = ("Muscle", "Condition") if genotype else ("Condition", "Muscle")
    labels = (paper.WT, paper.DMD) if genotype else paper.MUSCLES
    subset = frame.loc[
        frame[fixed].eq(job["muscle"]) & frame["Compartment"].eq(job["compartment"])
    ]
    metric = job["metric"]
    positive = job["likelihood"] in {"lognormal", "gamma"}
    counts = {"positive_only": positive}
    observed = []
    for side, label in zip(("A", "B"), labels):
        group = subset.loc[subset[varying].eq(label)]
        valid = group.loc[np.isfinite(group[metric])]
        eligible = valid.loc[valid[metric] > 0] if positive else valid
        observed.append(valid[metric])
        counts.update({
            f"label_{side}": label,
            f"observed_{side}": len(valid),
            f"missing_{side}": len(group) - len(valid),
            f"nonpositive_excluded_{side}": len(valid) - len(eligible),
            f"n_obs_{side}": len(eligible),
            f"n_images_{side}": eligible["image"].nunique(),
            f"n_animals_{side}": eligible["Block"].nunique(),
        })
    return counts, observed


def _ranks(job, counts, observed, scale):
    """Use the original two-sided image-level Mann–Whitney test and group order."""
    if job["axis"] == "genotype":
        group, axis = "Muscle", "Condition"
    else:
        group, axis = "Genotype", "Muscle"
    a, b = observed
    complete = not a.empty and not b.empty
    u, p = mannwhitneyu(a, b, alternative="two-sided") if complete else (None, None)
    return {
        "Measurement": job["metric"], group: job["muscle"], "Compartment": job["compartment"],
        axis + "_A": counts["label_A"], axis + "_B": counts["label_B"],
        "N_A": len(a), "N_B": len(b),
        "Mean_A": a.mean() * scale, "Mean_B": b.mean() * scale,
        "Median_A": a.median() * scale, "Median_B": b.median() * scale,
        "Mann_Whitney_U": u, "p_value": p,
        "unit": unit(job["metric"]), "status": "ok" if complete else "missing group",
        "id": job["id"],
    }


def _check_fit(job, fit, counts):
    # The original fitter calls the two arms wt/ko even in a muscle comparison.
    expected = {**job, "model_level": job["level"], "likelihood_name": job["likelihood"]}
    for arm, side in (("wt", "A"), ("ko", "B")):
        expected[arm + "_label"] = counts["label_" + side]
        for key in ("n_obs", "n_images", "n_animals"):
            expected[f"{key}_{arm}"] = counts[f"{key}_{side}"]
    for key, value in expected.items():
        if key in fit and fit[key] is not None and fit[key] != value:
            raise ValueError(f"{job['id']}: expected {key}={value}, got {fit[key]}")


def _estimate(fit, name, scale):
    keys = [name + suffix for suffix in ("", "_hdi_low", "_hdi_high", "_pd")]
    values = [fit.get(k) for k in keys]
    if not all(v is not None and isfinite(v) for v in values):
        return None, None, None, None
    delta, low, high, probability = values
    if low > high or not 0 <= probability <= 100:
        raise ValueError(f"Invalid {name} interval or probability for {fit['id']}")
    return delta * scale, low * scale, high * scale, probability


def _summary(job, fit, counts, scale):
    _check_fit(job, fit, counts)
    status = fit.get("fit_status", "missing" if not fit else "unknown")
    posterior = {} if status in {"error", "missing"} else fit
    delta, low, high, probability = _estimate(posterior, "delta_median", scale)
    skew = job["likelihood"] == "skew_student_t"
    mean, mean_low, mean_high, mean_pd = _estimate(posterior, "delta_expected" if skew else "delta_mean", scale)
    location = _estimate(posterior if skew else {}, "delta_mean", scale)
    repeat = _estimate(posterior, "check_delta_median", scale)
    symbol = ""
    if delta is not None:
        symbol = "*" if low > 0 or high < 0 else "†" if probability >= 90 else "ns"
    effect_unit = "percentage points" if job["metric"] == "Area_fraction" else unit(job["metric"])
    return {
        "id": job["id"], "level": job["level"], "view": job["view"], "axis": job["axis"],
        "metric": job["metric"], "contrast": "DMD - WT" if job["axis"] == "genotype" else "TA - EOM",
        "group": job["muscle"], "region": job["compartment"],
        "unit": effect_unit,
        "delta": delta, "HDI_low": low, "HDI_high": high, "pd_percent": probability, "symbol": symbol,
        "fit_status": status, "estimate_status": "available" if delta is not None else "missing",
        "warning_message": fit.get("warning_message"), "error_message": fit.get("error_message"),
        "delta_mean": mean, "mean_HDI_low": mean_low, "mean_HDI_high": mean_high,
        "mean_pd_percent": mean_pd, "delta_location": location[0], "location_HDI_low": location[1],
        "location_HDI_high": location[2], "location_pd_percent": location[3], **counts,
        "check_seed": fit.get("check_seed"), "check_delta": repeat[0],
        "check_HDI_low": repeat[1], "check_HDI_high": repeat[2], "check_pd_percent": repeat[3],
        "check_symbol": fit.get("check_symbol"), "symbol_changed": fit.get("symbol_changed"),
        "check_warning_message": fit.get("check_warning_message"),
        **{k: job[k] for k in ("likelihood", "chains", "draws", "tune", "target_accept", "seed")},
        **{k: fit.get(k) for k in (
            "boundary_adjusted", "engine_fit_status", "ppc_fit_status", "divergences",
            "rhat_max", "ess_bulk_min", "ess_tail_min", "ppc_fraction_over_one",
            "ppc_fraction_total", "trace_path",
        )},
    }


def _paper_tables(summaries, preview):
    # Reuse the paper's panel list, but never its historical nm conversions.
    index = {
        (row["axis"], row["view"], row["group"], row["region"], row["metric"]): row
        for row in summaries if row["level"] == "image_summary"
    }
    for number, (source, groups, regions, panels) in enumerate(paper.TABLES, 1):
        axis, view = ("muscle", "pooled") if source == "pooled" else (source, "primary")
        rows = []
        for panel, metric in panels:
            for group in groups:
                for region in regions:
                    key = (axis, view, group, region, metric)
                    if key not in index:
                        if preview:
                            continue
                        raise ValueError(f"Missing comparison in the study grid for Table {number}: {key}")
                    row = index[key]
                    rows.append({"panel": panel, **{k: row[k] for k in (
                        "metric", "contrast", "group", "region", "unit", "delta", "HDI_low", "HDI_high",
                        "pd_percent", "symbol", "fit_status", "estimate_status", "warning_message",
                        "error_message", "n_obs_A", "n_obs_B", "n_animals_A", "n_animals_B",
                        "positive_only", "nonpositive_excluded_A", "nonpositive_excluded_B", "id",
                        "check_symbol", "symbol_changed",
                    )}})
        if rows:
            yield f"Table_{number}.csv", pd.DataFrame(rows)


def export(jobs, rows, output: Path, *, preview: bool) -> list[Path]:
    """Join posterior rows by fit ID. Preserve planned comparisons even if sampling failed."""
    by_id = {row["id"]: row for row in rows}
    ids = {job["id"] for job in jobs}
    keys = {tuple(j[k] for k in ("level", "view", "axis", "muscle", "compartment", "metric")) for j in jobs}
    if not jobs or len(ids) != len(jobs) or len(keys) != len(jobs):
        raise ValueError("Empty or duplicate comparison grid")
    if len(by_id) != len(rows) or by_id.keys() - ids:
        raise ValueError("Duplicate or unknown fit ID")

    frames, summaries, ranks = {}, [], defaultdict(list)
    for job in jobs:
        key = job["level"], job["view"]
        if key not in frames:
            frames[key] = stats_data.load_frame(*key)
        counts, observed = _samples(frames[key], job)
        scale = 100 if job["metric"] == "Area_fraction" else 1
        summaries.append(_summary(job, by_id.get(job["id"], {}), counts, scale))
        if job["level"] == "image_summary":
            ranks[job["axis"], job["view"]].append(_ranks(job, counts, observed, scale))

    tables = {"extended_summary.csv": pd.DataFrame(summaries)}
    tables.update(_paper_tables(summaries, preview))
    for (axis, view), records in ranks.items():
        suffix = "_muscle" if axis == "muscle" else ""
        if view == "pooled":
            suffix += "_no_compartment"
        fixed = "Genotype" if axis == "muscle" else "Muscle"
        tables[f"statistics_image_summary{suffix}.csv"] = pd.DataFrame(records).sort_values(
            ["Measurement", fixed, "Compartment"]
        )
    output.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(output / name, index=False)
    key_path = output / "README.md"
    key_path.write_text(
        "# Corrected DMD comparisons" + (" (preview)" if preview else "") + "\n\n"
        + ("Only panels covered by this batch appear here.\n\n" if preview else "")
        + """`extended_summary.csv` lists all planned fits in this batch. The numbered tables select
the image comparisons in manuscript panel order. Match rows across files by `id`.

- A is WT or EOM. B is DMD or TA. Effects are B minus A. `delta` is the posterior
  median of the difference in response medians. In the extended table, `delta_mean`
  uses group expectations. For skew-t spatial integrals, `delta_location` gives
  the legacy difference in location parameters. The detailed Bayesian files and
  traces preserve the original `delta_mean` name for that location contrast.
  Their original mean Bayes factors also refer to the location contrast.
  The detailed Bayesian files give the expected difference as `delta_expected`
  for those fits. It uses both groups' skew, scale and shape at each draw.
- The 95% highest-density interval excludes zero for `*`. Otherwise `†` indicates
  at least 90% probability of direction, and `ns` covers the remaining estimates.
  Blank effects or symbols mean the estimate is unavailable. Check `fit_status`
  and warnings before interpretation, even when a symbol appears.
- The `check_` columns show a second run with an independent seed for selected
  sampler warnings. Blank checks indicate no repeat. `symbol_changed` flags a
  change in the median annotation. The original seed always determines the
  reported estimate and symbol. Compare both intervals before interpreting it.
- `Density` counts profiles per image. `Profile_density` divides by unique fibre
  area. `Area_fraction` values use percent in the rank summaries and effects
  use percentage points in the extended table. The eight detailed Bayesian
  files, trace files and input CSVs retain proportions.
  The lognormal model permits predictions above 100%. The two ppc_fraction
  columns count predictions above this limit and all predictions.
- Observed counts include finite zeros. Positive-only fits exclude nonpositive
  values. The n_obs, n_images and n_animals columns describe eligible observations,
  images and rats in each arm. Instance observations are mitochondrial profiles.
  The legacy muscle model treats the two muscles from a rat as separate groups
  without a shared rat effect. These arm counts include the same rats.
- `statistics_image_summary*.csv` reproduce the two-sided Mann–Whitney tests on all
  observed fields. U refers to A. These exploratory p-values ignore clustering by
  rat and multiple testing. They do not determine the Bayesian symbols.
""",
        encoding="utf-8",
    )
    return [output / name for name in tables] + [key_path]
