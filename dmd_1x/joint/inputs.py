"""Reconcile each joint fit with four existing corrected-cohort comparisons."""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from dmd_1x.pipeline import stats_data, stats_fit
from dmd_1x.pipeline.dataset import INPUTS, PROJECT, inventory_matches, inventory_path, sha
from dmd_1x.pipeline.stats_data import COMPARTMENTS, GENOTYPES, MUSCLES


def _grid(baseline):
    # Each tuple fixes one factor and contrasts the other. The order here is
    # also the order of the four reported simple effects in the joint model.
    order = [("genotype", MUSCLES[key]) for key in ("EOM", "TA")]
    order += [("muscle", GENOTYPES[key]) for key in ("WT", "DMD")]
    labels = {v: k for k, v in COMPARTMENTS.items()}
    groups = defaultdict(dict)
    for row in baseline:
        group = groups[row["level"], labels[row["compartment"]], row["metric"]]
        key = row["axis"], row["muscle"]
        if key in group:
            raise ValueError(f"Duplicated M1 comparison {row['id']}")
        group[key] = row

    tasks = []
    for index, ((level, region, metric), group) in enumerate(sorted(groups.items())):
        name = f"{level}__{region}__{metric}".lower()
        if group.keys() != set(order):
            raise ValueError(f"Incomplete M1 comparisons for {name}")
        common = ("view", "likelihood", "draws", "tune", "target_accept", "chains")
        settings = {key: group[order[0]][key] for key in common}
        if any(row[key] != value for row in group.values() for key, value in settings.items()):
            raise ValueError(f"Inconsistent M1 sampling settings for {name}")
        if settings["view"] != ("pooled" if region == "pooled" else "primary"):
            raise ValueError(f"Incorrect view for {name}")
        tasks.append(dict(id=name, level=level, metric=metric, region=region, **settings,
                          seed=20261224 + index, ids=[group[key]["id"] for key in order]))
    if len(tasks) != 102 or len({j["id"] for j in tasks}) != 102:
        raise ValueError("Expected 102 joint models across the 408 M1 fits")
    return tasks


def jobs() -> list[dict]:
    """Make one joint model per metric, level and region, retaining M1 settings."""
    return _grid(stats_data.jobs())


def offset(metric: str) -> float:
    """Lower bound subtracted in M1 before fitting a positive outcome."""
    return 1.0 if metric in {"Elongation", "Elongation_mean"} else 0.0


@lru_cache(maxsize=4)
def _frame(level, view):
    return stats_data.load_frame(level, view)


def prepare(job: dict, *, observed=False) -> pd.DataFrame:
    """Return one eligible row per field or profile in the indicated view.

    y has no M1 group-wise rescaling. Only the elongation offset and beta
    boundary adjustment are applied. Set observed=True for those same rows
    in the original units. Rat numbers identify genotype × sample.
    """
    metric, likelihood = job["metric"], job["likelihood"]
    frame = _frame(job["level"], job["view"])
    mask = frame["Compartment"].eq(COMPARTMENTS[job["region"]])
    keys = ["image"]
    if job["level"] == "instance":
        keys.append("Id")
        if metric in stats_data.SPATIAL:
            mask &= frame["Image_Region"].str.lower().eq("center")
    rows = frame.loc[mask, ["Condition", "Muscle", "Block", *keys, metric]].copy()
    rows["y"] = pd.to_numeric(rows.pop(metric), errors="coerce").astype(float)
    rows = rows.dropna()
    if likelihood == "lognormal":
        rows = rows.loc[rows["y"] > 0].copy()
        if (rows["y"] <= offset(metric)).any():
            raise ValueError(f"{metric} lies on or below its lower bound")
        if not observed:
            rows["y"] -= offset(metric)
    elif likelihood == "beta":
        # Match squeeze_open_interval_values, leaving interior values intact.
        if not observed:
            rows.loc[rows["y"] <= 0, "y"] = 1e-6
            rows.loc[rows["y"] >= 1, "y"] = 1 - 1e-6
    elif likelihood != "skew_student_t":
        raise ValueError(f"Unsupported M1 likelihood {likelihood}")

    genotype = rows["Condition"].map({GENOTYPES["WT"]: 0, GENOTYPES["DMD"]: 1})
    muscle = rows["Muscle"].map({MUSCLES["EOM"]: 0, MUSCLES["TA"]: 1})
    if (genotype.isna().any() or muscle.isna().any() or not rows["Block"].isin([1, 2, 3]).all()
            or not np.isfinite(rows["y"]).all() or rows.duplicated(keys).any()):
        raise ValueError(f"Invalid observations in {metric}")
    rows["cell"] = 2 * genotype + muscle
    rows["rat"] = 3 * genotype + rows["Block"] - 1
    if rows.groupby(["rat", "cell"]).ngroups != 12:
        raise ValueError(f"Both muscles from all six rats are required for {metric}")
    return (rows[["y", "cell", "rat", *keys]]
            .sort_values(["cell", "rat", *keys]).reset_index(drop=True))


def _validate_cohort(cohort, hashes):
    """Check genotype-specific S1–S3 assignments against the corrected inventory."""
    rats = sorted(f"{g}_S{i}" for g in GENOTYPES for i in range(1, 4))
    if (not cohort["ok"] or cohort["config"] != "4-2" or cohort["fields"] != 498
            or sorted(cohort["paired_rats"]) != rats or cohort["missing_pairs"]):
        raise ValueError("Unexpected M1 cohort or incomplete rat pairing")
    inventory = inventory_path(INPUTS)
    expected_hash = json.loads((INPUTS / "protocol.json").read_text())["inventory"]
    if not inventory_matches(hashes[str(inventory.relative_to(PROJECT))], expected_hash):
        raise ValueError("Corrected field inventory hash changed")
    expected = {}
    for row in pd.read_csv(inventory, sep="\t").itertuples():
        muscle, genotype = row.group.split("_")
        expected[f"{row.id:04d}"] = (GENOTYPES[genotype], MUSCLES[muscle], row.number, COMPARTMENTS[row.compartment])
    if len(expected) != 498:
        raise ValueError("Expected 498 distinct fields in the corrected inventory")

    def snapshot(name, frame):
        path = stats_fit.ROOT / "inputs" / name
        digest = sha(path)
        if digest != hashlib.sha256(frame.to_csv(index=False).encode()).hexdigest():
            raise ValueError(f"M1 input differs from current measurements in {name}")
        hashes[str(path.relative_to(PROJECT))] = digest

    for view in stats_data.VIEWS:
        fields, profiles = _frame("image_summary", view), _frame("instance", view)
        if (len(fields) != 498 or len(profiles) != 11033 or cohort["views"][view]["count"] != 11033
                or set(fields["image"]) != set(expected)):
            raise ValueError(f"Incorrect fields or profiles in {view}")
        for frame in (fields, profiles):
            labels = frame[["image", "Condition", "Muscle", "Block", "Compartment"]].drop_duplicates()
            for image, condition, muscle, block, region in labels.itertuples(index=False, name=None):
                group = expected[image]
                compartment = group[3] if view == "primary" else COMPARTMENTS["pooled"]
                if (condition, muscle, block, region) != (*group[:3], compartment):
                    raise ValueError(f"Inconsistent grouping for field {image} in {view}")
        suffix = "" if view == "primary" else "_no_compartment"
        snapshot(f"measurements_cleaned{suffix}.csv", profiles.drop(columns="Image_Region"))
        for region in (("SS", "IMF") if view == "primary" else ("pooled",)):
            tag = f"_{region.lower()}" if view == "primary" else suffix
            snapshot(f"measurements_cleaned{tag}_summary.csv",
                     fields.loc[fields["Compartment"].eq(COMPARTMENTS[region])])


def _verify_trace(job, source):
    """Use M1's read-only checkpoint checks, including the complete trace digest."""
    row = stats_fit.checkpoint(job, source, verify=True)
    if not row:
        raise ValueError(f"Missing, mismatched or corrupt M1 trace for {job['id']}")
    path = Path(row["trace_path"]).with_name("complete.json")
    return row, json.loads(path.read_text())["sha256"]


def _verify_fit(job, source, row, summary, groups):
    """Compare the joint observations, in M1 order, directly to each NetCDF trace."""
    import h5py

    ident = job["id"]
    expected = dict(job, model_level=job["level"], likelihood_name=job["likelihood"],
                    sampling_draws=job["draws"], sampling_tune=job["tune"],
                    sampling_target_accept=job["target_accept"])
    if any(row[key] != value for key, value in expected.items()):
        raise ValueError(f"M1 checkpoint settings mismatch for {ident}")
    keys = ("level", "view", "axis", "metric", "likelihood", "draws", "tune", "chains", "seed", "target_accept")
    if (any(summary[k] != job[k] for k in keys) or summary["group"] != job["muscle"]
            or summary["region"] != job["compartment"] or summary["trace_path"] != row["trace_path"]):
        raise ValueError(f"M1 summary settings mismatch for {ident}")
    genotype = job["axis"] == "genotype"
    labels = GENOTYPES.values() if genotype else MUSCLES.values()
    for group, label, arm, side in zip(groups, labels, ("wt", "ko"), ("A", "B")):
        counts = {"n_obs": len(group), "n_images": group["image"].nunique(), "n_animals": group["rat"].nunique()}
        if (row[f"{arm}_label"] != label or summary[f"label_{side}"] != label
                or any(row[f"{key}_{arm}"] != n or summary[f"{key}_{side}"] != n for key, n in counts.items())):
            raise ValueError(f"M1 group or denominator mismatch for {ident} arm {side}")

    # M1 sorts by the full name of the varying factor. Duchenne precedes
    # Wildtype alphabetically even though WT is the reference for contrasts.
    first, second = (1, 0) if genotype else (0, 1)
    values = np.concatenate([groups[i]["y"].to_numpy() for i in (first, second)])
    if job["likelihood"] == "skew_student_t":
        values -= row["positive_offset"]
    elif row["positive_offset"] != offset(job["metric"]):
        raise ValueError(f"M1 offset mismatch for {ident}")
    values /= row["positive_scale"]
    with h5py.File(row["trace_path"], "r") as f:
        shape = (job["chains"], job["draws"])
        if (f.attrs["signature"] != stats_fit.signature(job, source)
                or f.attrs["fit_stem"] != ident
                or f["posterior_predictive/observed_metric"].shape != (*shape, len(values))
                or not np.array_equal(f["observed_data/observed_metric"][:], values)):
            raise ValueError(f"M1 trace signature, observations or dimensions mismatch for {ident}")
        draws = f["posterior/delta_median_response"][:]
        if (draws.shape != shape or not np.isfinite(draws).all()
                or not np.isclose(np.median(draws), row["delta_median"], rtol=1e-8, atol=1e-12)):
            raise ValueError(f"Invalid M1 median draws for {ident}")
    scale = 100 if job["metric"] == "Area_fraction" else 1
    for field, key in [("delta", ""), ("HDI_low", "_hdi_low"), ("HDI_high", "_hdi_high"), ("pd_percent", "_pd")]:
        value = row["delta_median" + key] * (1 if key == "_pd" else scale)
        if not np.isclose(summary[field], value, atol=1e-12, rtol=1e-10):
            raise ValueError(f"M1 {field} mismatch for {ident}")


def m1_table() -> Path:
    """Use the same M1 summary for verification, reconstruction and reporting."""
    return stats_fit.ROOT / "tables/extended_summary.csv"


def verify() -> dict:
    """Verify all 408 M1 fits and inputs without modifying the M1 analysis."""
    path = stats_fit.ROOT / "manifest.json"
    table = m1_table()
    manifest = json.loads(path.read_text())
    source = stats_fit.fingerprint()
    baseline = stats_data.jobs()
    if source != manifest["source"] or baseline != manifest["jobs"]:
        raise ValueError("M1 measurements, software, environment or fit grid changed")
    hashes = dict(source["hashes"])
    for file in (path, table, INPUTS / "protocol.json", inventory_path(INPUTS)):
        hashes[str(file.relative_to(PROJECT))] = sha(file)
    _frame.cache_clear()
    _validate_cohort(manifest["cohort"], hashes)
    tasks = _grid(baseline)
    original = {j["id"]: j for j in baseline}
    summary = pd.read_csv(table, float_precision="round_trip").set_index("id", verify_integrity=True)
    if set(summary.index) != set(original):
        raise ValueError("M1 summary does not contain exactly the 408 planned comparisons")
    digests = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        checks = {key: pool.submit(_verify_trace, j, source) for key, j in original.items()}
        for task in tasks:
            groups = dict(iter(prepare(task).groupby("cell")))
            for ident, (a, b) in zip(task["ids"], ((0, 2), (1, 3), (0, 1), (2, 3))):
                row, digests[ident] = checks[ident].result()
                _verify_fit(original[ident], source, row, summary.loc[ident], [groups[a], groups[b]])
    if (stats_fit.fingerprint() != source
            or any(sha(PROJECT / file) != digest for file, digest in hashes.items())):
        raise ValueError("M1 inputs changed during verification")
    return dict(ok=True, source=source, hashes=hashes, manifest_sha256=hashes[str(path.relative_to(PROJECT))],
                summary_sha256=hashes[str(table.relative_to(PROJECT))], trace_sha256=digests,
                fields=498, profiles=11033, paired_rats=manifest["cohort"]["paired_rats"],
                fits=len(digests), joint_jobs=len(tasks))
