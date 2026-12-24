"""Adapt the corrected SSD measurements to the DMD study's eight model grids.

The original metric keys are used for matching the paper tables. Physical units
are always µm and µm² here, including the spatial integrals. Area_fraction is a
proportion. No archival input or output path from the study YAML is used.
"""

from __future__ import annotations

from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from dmd_1x.hierarchical_bayes_config import load_hierarchical_bayes_config
from .dataset import MEASUREMENTS

STUDY = Path(__file__).resolve().parents[1]
GENOTYPES = {"WT": "Wildtype", "DMD": "Duchenne_Muscular_Dystrophy"}
MUSCLES = {"EOM": "Extraocular Muscle", "TA": "Tibialis Anterior"}
COMPARTMENTS = {"SS": "Sub-sarcolemmal (SS)", "IMF": "Intermyofibrillar (IMF)", "pooled": "All compartments"}
PROFILE = {
    "profile_area_um2": "Area",
    "corrected_area_um2": "Corrected_area",
    "major_um": "Major_axis_length",
    "minor_um": "Minor_axis_length",
    "feret_um": "Minimum_Feret_Diameter",
    "elongation": "Elongation",
    "circularity": "Circularity",
    "solidity": "Solidity",
    "nnd_um": "NND",
    "nnd3_um": "3NND",
    "nnd5_um": "5NND",
    "voronoi_um2": "Voronoi_Cell_Area",
}
SUMS = ("Area", "Corrected_area", "Minimum_Feret_Diameter", "Minor_axis_length")
SPATIAL = {"NND", "3NND", "5NND", "Voronoi_Cell_Area"}
IMAGE = {
    **{k: v + ("_center_mean" if v in SPATIAL else "_mean") for k, v in PROFILE.items()},
    "count": "Density",  # The historical Density key is a count per image.
    "density": "Profile_density",
    "fraction": "Area_fraction",
    "voronoi_cv": "Voronoi_Cell_Area_center_cv",
    "ripley_l_integral_um2": "Ripley_L_integral",
    "pair_correlation_integral_um": "Pair_Correlation_integral",
}
NEW_METRICS = ("Profile_density", "Area_fraction")
INSTANCE_METRICS = tuple(PROFILE.values())
IMAGE_METRICS = (*IMAGE.values(), *(name + "_sum" for name in SUMS))
LEVELS = ("instance", "image_summary")
VIEWS = ("primary", "pooled")
AXES = ("genotype", "muscle")
FIRST_BATCH = {
    ("image_summary", "genotype", "primary"): {"Density", *NEW_METRICS},
    ("image_summary", "muscle", "pooled"): {"Minimum_Feret_Diameter_mean", "Pair_Correlation_integral"},
    ("instance", "muscle", "pooled"): {"Corrected_area", "Circularity"},
}


def _read(name, view):
    frame = pd.read_csv(MEASUREMENTS / name, float_precision="round_trip")
    frame = frame.loc[frame["view"].eq(view)].copy()
    expected = {"SS", "IMF"} if view == "primary" else {"pooled"}
    if frame.empty or not frame["compartment"].isin(expected).all():
        raise ValueError(f"Incorrect compartment for {view} in {name}")
    if not frame["rat"].eq(frame["genotype"] + "_" + frame["sample"]).all():
        raise ValueError(f"Inconsistent rat identifiers in {name}")
    return frame


def load_frame(level: str, view: str) -> pd.DataFrame:
    """Return one view at its native level. Apply response filters only per fit."""
    if level not in LEVELS or view not in VIEWS:
        raise ValueError(f"Unsupported DMD statistics input: {level}/{view}")
    profiles = _read("measurements_cleaned.csv", view).rename(columns=PROFILE)
    if profiles.duplicated(["field_id", "Id"]).any():
        raise ValueError(f"Duplicate profile in {view}")
    if level == "instance":
        rows = profiles
        # The study models elongation minus 1. The source rounds ratios to
        # three decimals, so an almost round profile (e.g. 0206/16) can
        # otherwise land exactly on that lower bound. Recover only ratios
        # supported by the saved axes and consistent with rounding to 1.000.
        boundary = rows["Elongation"].eq(1)
        ratio = rows.loc[boundary, "Major_axis_length"] / rows.loc[boundary, "Minor_axis_length"]
        if not (ratio.gt(1) & ratio.le(1.0005)).all():
            raise ValueError("Cannot recover a positive elongation offset from the saved axes")
        if boundary.any():
            rows.loc[boundary, "Elongation"] = ratio
        columns = ["Id", "Image_Region", *INSTANCE_METRICS]
        # Compatibility flag for the old fitter. The new spatial values already
        # use observable tissue windows and censored neighbours, not a crop.
        rows["Image_Region"] = "center"
    else:
        rows = _read("fields.csv", view).rename(columns=IMAGE)
        if rows["field_id"].duplicated().any():
            raise ValueError(f"Duplicate field in {view}")
        grouped = profiles.groupby("field_id")
        counts = grouped.size()
        if not counts.index.isin(rows["field_id"]).all() or not rows["Density"].eq(
            rows["field_id"].map(counts).fillna(0)
        ).all():
            raise ValueError(f"Profile counts and field summaries disagree in {view}")
        sums = grouped[list(SUMS)].sum(min_count=1).add_suffix("_sum")
        rows = rows.join(sums, on="field_id", validate="one_to_one")
        rows["Instance_count"] = rows["Density"]
        columns = [*IMAGE_METRICS, "Instance_count"]
        for value, numerator in [("Profile_density", "Density"), ("Area_fraction", "mito_um2")]:
            expected = rows[numerator] / rows["area_um2"].where(rows["area_um2"] > 0)
            if not np.allclose(rows[value], expected, equal_nan=True, rtol=1e-10, atol=1e-12):
                raise ValueError(f"{value} does not match the unique tissue area in {view}")
    rows["Condition"] = rows["genotype"].map(GENOTYPES)
    rows["Muscle"] = rows["muscle"].map(MUSCLES)
    rows["Compartment"] = rows["compartment"].map(COMPARTMENTS)
    rows["Block"] = rows["sample"].str.extract(r"^S([123])$", expand=False).astype(int)
    rows["image"] = rows["field_id"].astype(int).astype(str).str.zfill(4)
    labels = ["Condition", "Muscle", "Block", "image", "Compartment"]
    if rows[labels].isna().any().any():
        raise ValueError(f"Unknown group in {view}")
    return rows[labels + columns].reset_index(drop=True)


def _config(level, axis, view):
    name = "hierarchical_bayes"
    if axis == "muscle":
        name += "_muscle"
    if view == "pooled":
        name += "_no_compartment"
    if level == "image_summary":
        name += "_image_summary"
    bounded = ("Circularity", "Solidity")
    bounded_fields = tuple(metric + "_mean" for metric in bounded)
    real = ("Ripley_L_integral", "Pair_Correlation_integral")
    config = load_hierarchical_bayes_config(
        STUDY / (name + "_config.yaml"),
        positive_metrics=tuple(m for m in INSTANCE_METRICS if m not in bounded),
        bounded_metrics=bounded,
        image_summary_positive_metrics=tuple(
            m for m in (*IMAGE_METRICS, "Instance_count") if m not in bounded_fields + real
        ),
        image_summary_bounded_metrics=bounded_fields,
        image_summary_real_metrics=real,
    )
    if not config.enabled or level not in config.analyses_by_id:
        raise ValueError(f"Unexpected analysis configuration in {config.config_path}")
    return config


def jobs() -> list[dict]:
    """Enumerate the complete study, including entries disabled for selective reruns.

    Seeds correspond to the original full YAML order, including the omitted
    duplicate count slot. New responses use additional seeds after that order.
    """
    initial, remaining = [], []
    for level, axis, view in product(LEVELS, AXES, VIEWS):
        config = _config(level, axis, view)
        fits = [config.fits_by_id[key] for key in config.fit_order]
        tasks = [(f, f.metric) for f in fits]
        tasks.extend((f, metric) for f in fits if f.metric == "Density" for metric in NEW_METRICS)
        for index, (fit, metric) in enumerate(tasks):
            if metric == "Instance_count":
                continue
            group = MUSCLES if axis == "genotype" else GENOTYPES
            group_id = next(k for k, v in group.items() if v == fit.muscle)
            region = next(k for k, v in COMPARTMENTS.items() if v == fit.compartment)
            slug = "__".join([level, axis, view, group_id, region, metric]).lower()
            job = dict(
                id=slug, level=level, axis=axis, view=view, muscle=fit.muscle,
                compartment=fit.compartment, metric=metric, likelihood=fit.likelihood,
                draws=fit.draws, tune=fit.tune, chains=fit.chains,
                target_accept=fit.target_accept, seed=config.runtime.seed + index,
            )
            target = initial if metric in FIRST_BATCH.get((level, axis, view), ()) else remaining
            target.append(job)
    all_jobs = initial + remaining
    if len(initial) != 20 or len(all_jobs) != 408 or len({job["id"] for job in all_jobs}) != 408:
        raise ValueError("Incomplete or duplicated DMD Bayesian model grid")
    return all_jobs
