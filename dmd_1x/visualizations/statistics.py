"""Rebuild DMD Bayesian figures from one repeat fit or a complete comparison group.

The worker supplies the measurements, fit row and trace. No study configuration,
archived estimates or default output paths participate in rendering.
"""

from contextlib import closing
from dataclasses import replace
from functools import cache
from pathlib import Path

import arviz as az
import matplotlib.pyplot as plt
from matplotlib.collections import PathCollection
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from dmd_1x import stats_utils as plots
from dmd_1x.paper_tables import DMD, MUSCLES, REGIONS, WT
from dmd_1x.pipeline.stats_tables import unit


_GENOTYPES = (WT, DMD)
_POOLED = "All compartments"
_SHORT = dict(zip((*_GENOTYPES, *MUSCLES, *REGIONS, _POOLED),
                  ("WT", "DMD", "EOM", "TA", "SS", "IMF", "Pooled"), strict=True))
_CONTRAST = {"muscle": "TA − EOM", "genotype": "DMD − WT"}
_LEVEL = {"instance": "Profiles", "image_summary": "Fields"}
_METRICS = {
    "Area": "Profile area",
    "Corrected_area": "Corrected area",
    "Minimum_Feret_Diameter": "Minimum Feret diameter",
    "Major_axis_length": "Major axis length",
    "Minor_axis_length": "Minor axis length",
    "Elongation": "Elongation",
    "Circularity": "Circularity",
    "Solidity": "Solidity",
    "NND": "Nearest neighbour distance",
    "3NND": "Third neighbour distance",
    "5NND": "Fifth neighbour distance",
    "Voronoi_Cell_Area": "Voronoi cell area",
    "Voronoi_Cell_Area_center_cv": "Voronoi area coefficient of variation",
    "Ripley_L_integral": "Ripley L deviation integral",
    "Pair_Correlation_integral": "Pair correlation deviation integral",
    "Density": "Profile count",
    "Profile_density": "Profile density",
    "Area_fraction": "Mitochondrial area fraction",
}


def _quantity(metric):
    units = unit(metric)
    if units == "unitless":
        units = ""
    for suffix, prefix in (("_mean", "Mean"), ("_sum", "Total")):
        if metric.endswith(suffix):
            name = _METRICS[metric.removesuffix(suffix).removesuffix("_center")]
            return f"{prefix} {name[0].lower()}{name[1:]}", units
    return _METRICS[metric], units


def _axis_label(metric):
    name, unit = _quantity(metric)
    return f"{name} ({unit})" if unit else name


def _factor(metric):
    return 100.0 if metric == "Area_fraction" else 1.0


def _warning(row):
    issues = []
    if row.get("engine_fit_status") == "warn":
        issues.append("sampler")
    if row.get("ppc_fit_status") == "warn":
        issues.append("predictive check")
    if not issues and row.get("fit_status") == "warn":
        issues.append("fit")
    notices = ["Review " + " and ".join(issues)] if issues else []
    if row.get("ppc_fraction_over_one"):
        notices.append("Predicted area exceeds 100%")
    if row.get("symbol_changed"):
        notices.append("Symbol varies by seed")
    return " · ".join(notices)


def _effect(row, key):
    factor = _factor(row["metric"])
    if key.endswith("_variance"):
        factor **= 2
    estimate, lo, hi = (float(row[key + suffix]) * factor for suffix in ("", "_hdi_low", "_hdi_high"))
    pd_pct = float(row[key + "_pd"])
    if not np.isfinite([estimate, lo, hi, pd_pct]).all() or lo > hi or not 0 <= pd_pct <= 100:
        raise ValueError(f"Invalid {key} summary for {row['metric']}")
    symbol = "*" if lo > 0 or hi < 0 else "†" if pd_pct >= 90 else "ns"
    return f"{estimate:.3g}  [{lo:.3g}, {hi:.3g}]  {pd_pct:.1f}%", symbol


def _series(job):
    label = _SHORT[job["muscle"]]
    return label if job["view"] == "pooled" else f"{label} | {_SHORT[job['compartment']]}"


def _samples(job, row, frame):
    """Keep the original grouping and apply the fitter's metric-specific subset."""
    metric = job["metric"]
    if (any(row[key] != job[key] for key in ("metric", "compartment", "muscle"))
            or row.get("id", job["id"]) != job["id"]
            or row["model_level"] != job["level"] or row["fit_status"] not in {"ok", "warn"}):
        raise ValueError(f"Invalid fit or mismatched summary for {job['id']}")
    muscle_axis = job["axis"] == "muscle"
    group, hue = ("Condition", "Muscle") if muscle_axis else ("Muscle", "Condition")
    labels = MUSCLES if muscle_axis else _GENOTYPES
    if (row["wt_label"], row["ko_label"]) != labels:
        raise ValueError(f"Unexpected direction for {job['id']}")
    chosen = (frame[group] == job["muscle"]) & (frame["Compartment"] == job["compartment"])
    cols = [hue, "Block", "image", metric]
    if job["level"] == "instance":
        cols.append("Id")
    part = frame.loc[chosen, cols].dropna().copy()
    if row["family"] == "positive":
        part = part.loc[part[metric] > 0].copy()
    sizes = part[hue].value_counts()
    for label, key in zip(labels, ("n_obs_wt", "n_obs_ko"), strict=True):
        if not sizes.get(label, 0) or sizes[label] != int(row[key]):
            raise ValueError(f"Plotted observations disagree with {job['id']} for {label}")
    part["Comparison"] = _series(job)
    part["Group"] = part[hue].map(_SHORT)
    part["Value"] = part[metric] * _factor(metric)
    return part[["Comparison", "Group", "Block", "Value"]]


def _annotate(ax, jobs, rows, hues):
    centers = plots.get_group_centers([_series(j) for j in jobs], hues)
    transform = ax.get_xaxis_transform()
    for job, row in zip(jobs, rows, strict=True):
        left, right = (centers[_series(job), hue] for hue in hues)
        midpoint = (left + right) / 2
        warning = _warning(row)
        ax.plot([left, left, right, right], [1, 1.025, 1.025, 1], transform=transform,
                clip_on=False, lw=1.1, color="#ac4f0e" if warning else "#475569")
        skew = row.get("likelihood") == "skew_student_t"
        annotations = [("delta_mean", "Location" if skew else "Mean", 1.095, "#702570"),
                       ("delta_median", "Median", 1.041, "#08306b")]
        if "delta_expected" in row:
            annotations.append(("delta_expected", "Mean", 1.149, "#265857"))
        for key, label, y, color in annotations:
            effect, symbol = _effect(row, key)
            suffix = f"  {symbol}" if key == "delta_median" else ""
            ax.text(midpoint, y, f"{label}   {effect}{suffix}", ha="center",
                    va="bottom", transform=transform, color=color, fontsize=10)
        if warning:
            ax.text(midpoint, 1.206 if "delta_expected" in row else 1.155, warning.replace(" · ", "\n"),
                    transform=transform, color="#ac4f0e",
                    ha="center", va="bottom", fontsize=9, weight="bold")


def _superplots(jobs, rows, sample, output):
    first = jobs[0]
    metric = first["metric"]
    axis = first["axis"]
    hues = [_SHORT[value] for value in (MUSCLES if axis == "muscle" else _GENOTYPES)]
    x_order = [_series(job) for job in jobs]
    level = _LEVEL[first["level"]]
    view = "Pooled SS and IMF" if first["view"] == "pooled" else "By compartment"
    effects = "Posterior median of each difference"
    if metric == "Area_fraction":
        effects += " in percentage points"
    positive = "  ·  Positive values only" if rows[0]["family"] == "positive" else ""
    output.mkdir(exist_ok=True, parents=True)
    paths = []
    for stem, render in (("superviolin", plots.render_super_violin_on_ax),
                         ("superbeeswarm", plots.render_super_beeswarm_on_ax)):
        fig, ax = plt.subplots(figsize=(max(8.5, 4.7 * len(jobs)), 7.4))
        try:
            fig.subplots_adjust(left=0.105 if len(jobs) <= 2 else 0.065, right=0.975,
                                bottom=0.195, top=0.74)
            render(ax=ax, data=sample, x="Comparison", y="Value", hue="Group", block="Block",
                   x_order_override=x_order, hue_order_override=hues)
            if not ax.get_visible() or len(ax.get_xticks()) != 2 * len(jobs):
                raise ValueError("Missing groups in annotated superplot")
            # Include every fitted observation without implying impossible values
            # in the smoothed tails of the violins.
            low, high = sample.Value.min(), sample.Value.max()
            pad = (high - low) * 0.14 or max(abs(low) * 0.05, 0.01)
            bottom, top = low - pad, high + pad
            if rows[0]["family"] != "real":
                bottom = max(bottom, 1 if metric.startswith("Elongation") else 0)
            if rows[0]["family"] == "bounded" or metric == "Area_fraction":
                top = min(top, _factor(metric))
            ax.set_ylim(bottom, top)
            if stem == "superbeeswarm":
                for artist in ax.collections:
                    if isinstance(artist, PathCollection) and artist.get_zorder() == 3:
                        artist.set_edgecolor("#475569")
                        artist.set_alpha(0.75 if level == "Fields" else 0.55)
            ax.set_xlim(-1, 2 * len(jobs) - 1)
            ax.set_xlabel("")
            ax.set_ylabel(_axis_label(metric), labelpad=10)
            _annotate(ax, jobs, rows, hues)
            fig.suptitle(f"{_quantity(metric)[0]}   ·   {_CONTRAST[axis]}", y=0.973,
                         fontsize=16, weight="bold", color="#16324b")
            fig.text(0.5, 0.92, f"{level}  ·  {view}{positive}", ha="center", color="#475569")
            fig.text(0.5, 0.095, f"{effects}  [95% HDI]  probability of direction (pd)", ha="center",
                     weight="bold", fontsize=9, color="#16324b")
            fig.text(0.5, 0.06, "Median difference    *  HDI excludes zero     †  Otherwise, pd ≥ 90%     ns  All other estimates",
                     ha="center", fontsize=9, color="#475569")
            fig.text(0.5, 0.025, "Diamonds show rat means. Black dots and bars show the unweighted mean of rat means ± SEM.",
                     ha="center", fontsize=9, color="#475569")
            path = output / f"{stem}.png"
            fig.savefig(path, dpi=300, pil_kwargs={"compress_level": 3})
            paths.append(path)
        finally:
            plt.close(fig)
    return paths


def render_group(jobs, rows, frame, output: Path) -> list[Path]:
    """Draw a complete primary or pooled plot with one bracket per fitted contrast."""
    if not jobs or len(rows) != len(jobs):
        raise ValueError("Each comparison must have one posterior summary")
    first = jobs[0]
    groups = _GENOTYPES if first["axis"] == "muscle" else MUSCLES
    regions = REGIONS if first["view"] == "primary" else (_POOLED,)
    expected = [(group, comp) for group in groups for comp in regions]
    pairs = {(j["muscle"], j["compartment"]): (j, r) for j, r in zip(jobs, rows, strict=True)}
    if (len(jobs) != len(expected) or set(pairs) != set(expected)
            or any(j[k] != first[k] for j in jobs for k in ("level", "view", "axis", "metric"))):
        raise ValueError("Incomplete or inconsistent comparison group")
    jobs, rows = zip(*(pairs[key] for key in expected), strict=True)
    sample = pd.concat([_samples(j, r, frame) for j, r in zip(jobs, rows, strict=True)], ignore_index=True)
    with threadpool_limits(limits=1):
        return _superplots(jobs, rows, sample, output)


def _title(row):
    label = _quantity(row["metric"])[0]
    group = _series(row) + (" | Pooled" if row["view"] == "pooled" else "")
    comparison = f"{group}   ·   {_CONTRAST[row['axis']]}   ·   {_LEVEL[row['level']]}"
    if warning := _warning(row):
        comparison += f"   ·   {warning}"
    return f"{label}   ·   {comparison}"


def _posterior_specs(row):
    names = {"delta_mean": "Difference in means", "delta_median": "Difference in medians",
             "delta_image_variance": "Difference in field variance"}
    if row["level"] == "instance":
        names["delta_mito_variance"] = "Difference in profile variance"
    if row.get("likelihood") == "skew_student_t":
        names["delta_mean"] = "Difference in skew-t locations"
        if "delta_expected" in row:
            names["delta_expected"] = "Difference in expected means"
    unit = _quantity(row["metric"])[1]
    if unit == "%":
        unit = "percentage points"
    for key, name in names.items():
        label = name
        if unit:
            effect_unit = f"({unit})²" if key.endswith("_variance") else unit
            label += f"  [{effect_unit}]"
        yield key + "_response", key + "_summary", key, label


def _save_diagnostic(fig, output_path):
    # Trace plots can be thirty inches high. Keep the raster memory bounded.
    dpi = 160 if output_path.stem in {"trace", "rank", "forest_rhat"} else 220
    try:
        if output_path.stem.startswith("delta_"):
            fig.subplots_adjust(top=0.73)
            for label in fig.axes[0].texts:
                label.set_bbox({"facecolor": "white", "edgecolor": "none", "alpha": 0.84, "pad": 0.5})
        if output_path.stem.startswith("ppc_"):
            # The automatic position can obscure observed peaks or individual rats.
            ax = fig.axes[0]
            legend = ax.get_legend()
            if output_path.stem.startswith("ppc_density"):
                handles = legend.legend_handles
                labels = [text.get_text() for text in legend.get_texts()]
            else:
                handles, labels = ax.get_legend_handles_labels()
                descriptions = {
                    "Posterior predictive mean 95% HDI": "Predicted rat mean (median and 95% HDI)",
                    "Posterior predictive quantile 95% HDI": "Predicted quantile (median and 95% HDI)",
                }
                labels = [descriptions.get(label, label) for label in labels]
            legend.remove()
            fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.035),
                       ncols=2, frameon=False)
        if output_path.stem in {"trace", "rank"}:
            for ax in fig.axes:
                title = ax.get_title()
                for name, short in _SHORT.items():
                    title = title.replace(name, short)
                ax.set_title(" ".join(title.splitlines()), fontsize=11)
        fig.savefig(output_path, dpi=dpi, bbox_inches="tight", pil_kwargs={"compress_level": 3})
    finally:
        plt.close(fig)


def _predictive_arrays(idata, prepared):
    # The worker has already converted these draws to display units once.
    values = idata.posterior_predictive["observed_metric"].values
    return prepared.observed_y, values.reshape(-1, values.shape[-1])


@cache
def _diagnostic_renderer():
    # A private copy keeps these display conventions local to the corrected run.
    from dmd_1x import hierarchical_bayes_metrics as hb

    chart = hb.load_module_from_path(
        "dmd_repeat_diagnostics", hb.C3_DIR / "hierarchical_bayes_visualization.py"
    )
    chart.fit_title = _title
    chart.metric_axis_label = _axis_label
    chart.posterior_plot_specs = _posterior_specs
    available = chart.biology_posterior_var_names
    chart.biology_posterior_var_names = lambda **kwargs: [*available(**kwargs), "delta_expected_response"]
    chart.save_figure = _save_diagnostic
    chart.ppc_arrays_on_response_scale = _predictive_arrays
    return chart


def _diagnostics(job, row, data, idata, output):
    chart = _diagnostic_renderer()
    display = pd.Series({**row, **job})
    if "delta_expected" in row:
        from dmd_1x.pipeline.stats_reports import expected_difference
        draws = expected_difference(idata.posterior, data.positive_scale)
        idata.posterior["delta_expected_response"] = (("chain", "draw"), draws)
    factor = _factor(job["metric"])
    paths = []
    for variable, summary, name, _ in _posterior_specs(display):
        if variable not in idata.posterior:
            raise ValueError(f"{job['id']} lacks posterior {variable}")
        if factor != 1:
            idata.posterior[variable] *= factor ** (2 if name.endswith("_variance") else 1)
        display[summary] = _effect(row, name)[0]
        paths.append(output / f"{name}.png")
    args = dict(idata=idata, row=display, output_dir=output, output_prefix="")
    charts = {
        "trace": chart.plot_trace_figure,
        "rank": chart.plot_rank_figure,
        "forest_rhat": chart.plot_forest_figure,
    }
    if row.get("engine_fit_status") == "warn":
        charts["energy"] = chart.plot_energy_figure
    for name, plot in charts.items():
        plot(**args)
        paths.append(output / f"{name}.png")
    chart.plot_biology_posteriors(**args)

    # The trace is opened read-only for this fit. Scale a single in-memory array
    # in place rather than repeatedly allocating a full draw × observation matrix.
    predictive = idata.posterior_predictive["observed_metric"].load().values
    if predictive.shape[-1] != len(data.observed_y):
        raise ValueError(f"Trace observation count disagrees with {job['id']}")
    if data.family in {"positive", "real"}:
        predictive *= data.positive_scale
        predictive += data.positive_offset
    predictive *= factor
    prepared = replace(
        data, observed_y=data.observed_y * factor,
        wt_label=_SHORT[data.wt_label], ko_label=_SHORT[data.ko_label],
        animal_labels=[
            _SHORT[label] + "__" + rat for label, rat in (a.split("__", 1) for a in data.animal_labels)
        ],
    )
    for name, plot in {
        "ppc_density": chart.plot_ppc_density,
        "ppc_density_by_condition": chart.plot_ppc_density_by_condition,
        "ppc_quantiles": chart.plot_ppc_quantiles,
        "ppc_animal_mean": chart.plot_ppc_animal_summary,
    }.items():
        plot(prepared=prepared, **args)
        paths.append(output / f"{name}.png")
    if any(not p.is_file() for p in paths):
        raise RuntimeError(f"Incomplete diagnostics for {job['id']}")
    return paths


def render_fit(job, row, data, frame, output: Path) -> list[Path]:
    """Render one complete trace, predictive checks, effects and two superplots."""
    sample = _samples(job, row, frame)
    if not np.allclose(np.sort(sample.Value), np.sort(data.observed_y) * _factor(job["metric"])):
        raise ValueError(f"Fitted and plotted observations differ for {job['id']}")
    output.mkdir(exist_ok=True, parents=True)
    existing = set(plt.get_fignums())
    with threadpool_limits(limits=1):
        try:
            with closing(az.from_netcdf(row["trace_path"])) as idata:
                paths = _diagnostics(job, row, data, idata, output)
            return paths + _superplots([job], [row], sample, output)
        finally:
            for number in set(plt.get_fignums()) - existing:
                plt.close(number)
