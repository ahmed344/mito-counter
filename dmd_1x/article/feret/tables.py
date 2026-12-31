"""Rebuild width summaries while preserving the original observations and exclusions."""

import json
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np

import minimum_feret
from dmd_1x.pipeline import analysis, validate_full
from dmd_1x.pipeline.dataset import read_table, save_json, sha, write_table
from dmd_1x.pipeline.validate_full import require


def summary(data, group):
    diff = data.legacy_minus_exact_nm
    return {
        "group": group,
        "profiles": len(data),
        "fields": data.field_id.nunique(),
        "rats": data.rat.nunique(),
        "legacy_mean_um": data.legacy_feret_um.mean(),
        "exact_mean_um": data.exact_feret_um.mean(),
        "legacy_median_um": data.legacy_feret_um.median(),
        "exact_median_um": data.exact_feret_um.median(),
        "mean_reduction_nm": diff.mean(),
        "median_reduction_nm": diff.median(),
        "p95_reduction_nm": diff.quantile(0.95),
        "max_reduction_nm": diff.max(),
        "mean_profile_reduction_pct": data.reduction_pct_of_legacy.mean(),
        "reduction_in_mean_pct": 100 * diff.sum() / (1000 * data.legacy_feret_um.sum()),
        "reduced_over_1_nm": int((diff > 1).sum()),
        "reduced_over_10_nm": int((diff > 10).sum()),
        "reduced_over_5_pct": int((data.reduction_pct_of_legacy > 5).sum()),
        "reduced_over_10_pct": int((data.reduction_pct_of_legacy > 10).sum()),
        "same_rounded_to_hundredth_px": int(data["equal_at_0.01px"].sum()),
    }


def summaries(primary, out):
    groups = primary.groupby(["genotype", "muscle", "compartment"], sort=False)
    rats = primary.groupby(["rat", "muscle", "compartment"])
    rows = [summary(primary, "All")]
    rows.extend(summary(data, " / ".join(key)) for key, data in groups)
    write_table(out / "profile_summary.csv", rows)
    write_table(
        out / "by_rat.csv", [summary(data, " / ".join(key)) for key, data in rats]
    )


def key(row):
    return int(row["field_id"]), int(row["Id"])


def replace_means(src, out, name, columns, values):
    rows = read_table(src / name)
    for row in rows:
        group = tuple(row[k] for k in columns)
        widths = values[group]
        require(len(widths) == int(row["count"]), f"{name} profile count {group}")
        row["feret_um"] = float(np.mean(widths)) if widths else ""
    write_table(out / name, rows)
    return rows


def update_contrasts(src, out, animals):
    for row in animals:
        for metric in analysis.METRICS:
            row[metric] = float(row[metric]) if row[metric] else None
    for name, updates in zip(
        ("paired.csv", "contrasts.csv"), analysis._paired(animals), strict=True
    ):
        rows = read_table(src / name)
        keys = [
            "view",
            "compartment",
            "metric",
            "rat" if name == "paired.csv" else "contrast",
        ]
        for i, (before, after) in enumerate(zip(rows, updates, strict=True)):
            require(
                all(before[k] == after[k] for k in keys), f"misaligned {name} row {i}"
            )
            if after["metric"] == "feret_um":
                rows[i] = after
        write_table(out / name, rows)


def check_changes(src, out):
    for name in (
        "measurements",
        "measurements_cleaned",
        "fields",
        "animals",
        "paired",
        "contrasts",
    ):
        path = f"{name}.csv"
        width = "Minimum_Feret_Diameter" if name == "measurements" else "feret_um"
        for before, after in zip(
            read_table(src / path), read_table(out / path), strict=True
        ):
            if before.get("metric") == width:
                continue
            require(before.keys() == after.keys(), f"columns of {path}")
            require(
                all(before[k] == after[k] for k in before if k != width),
                f"non-width data in {path}",
            )


def rebuild(study, dest, rejected):
    src, out = study / "results/measurements", dest / "measurements"
    for name in (
        "disconnected_qc.csv",
        "selection.json",
        "spatial.csv",
        "tissue_qc.csv",
    ):
        shutil.copyfile(src / name, out / name)

    measured = {key(r): r for r in read_table(dest / "comparison/all_instances.csv")}
    require(rejected.isdisjoint(measured), "reviewed exclusions")
    raw = read_table(src / "measurements.csv")
    for row in raw:
        values = measured[key(row)]
        require(row["exclusion"] == values["exclusion"], "profile eligibility")
        require(row["Connected_parts"] == "1", "disconnected label")
        row["Minimum_Feret_Diameter"] = values["exact_feret_px"]
    write_table(out / "measurements.csv", raw)

    by_field, by_rat = defaultdict(list), defaultdict(list)
    field_keys = ("view", "field_id")
    rat_keys = ("view", "compartment", "rat", "muscle")
    profiles = read_table(src / "measurements_cleaned.csv")
    for row in profiles:
        values = measured[key(row)]
        require(not values["exclusion"], "ineligible profile")
        require(
            float(row["feret_um"]) == float(values["legacy_feret_um"]),
            "prior profile width",
        )
        row["feret_um"] = values["exact_feret_um"]
        width = float(row["feret_um"])
        by_field[tuple(row[k] for k in field_keys)].append(width)
        by_rat[tuple(row[k] for k in rat_keys)].append(width)
    write_table(out / "measurements_cleaned.csv", profiles)
    replace_means(src, out, "fields.csv", field_keys, by_field)
    animals = replace_means(src, out, "animals.csv", rat_keys, by_rat)
    update_contrasts(src, out, animals)
    check_changes(src, out)

    checks = validate_full.validate(study / "results", "4-2", folder=out)
    original = json.loads((src / "validation.json").read_text())
    for name, result in json.loads(json.dumps(checks)).items():
        require(original[name] == result, f"validation changed for {name}")
    diagnostics = json.loads((src / "diagnostics.json").read_text())
    diagnostics["methods"]["feret_um"] = (
        "Minimum supporting-line distance over every convex hull edge orientation, "
        "using profile boundary pixel centres, field-specific calibration and unrounded diameters."
    )
    save_json(out / "diagnostics.json", diagnostics)
    original["exact_feret"] = {
        "maximum_absolute_reference_error_px": max(
            float(r["check_error_px"]) for r in measured.values()
        ),
        "independent_reference": "SciPy Qhull on extreme occupied pixel centres per row",
        "all_instances": len(measured),
        "primary": sum(not r["exclusion"] for r in measured.values()),
        "legacy_widths_reproduced": len(measured),
        "width_algorithm_sha256": sha(Path(minimum_feret.__file__)),
    }
    save_json(out / "validation.json", original)
    print(json.dumps(original["exact_feret"], indent=2))
