"""Read-only cross-checks for completed DMD measurement tables, without images or models."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from itertools import product
from statistics import fmean, stdev

import numpy as np
from scipy.stats import t

from .coverage import geometry
from .dataset import CONFIGS, RESULTS, inventory_path

VIEWS = ("primary", "sensitivity", "pooled")
RATS = {f"{g}_S{n}" for g in ("WT", "DMD") for n in (1, 2, 3)}
MEANS = (
    "profile_area_um2",
    "corrected_area_um2",
    "major_um",
    "minor_um",
    "feret_um",
    "elongation",
    "circularity",
    "solidity",
    "nnd_um",
    "nnd3_um",
    "nnd5_um",
    "voronoi_um2",
)
INTEGRALS = ("ripley_l_integral_um2", "pair_correlation_integral_um")
METRICS = ("density", "fraction", *MEANS, "voronoi_cv", *INTEGRALS)
TOTALS = (
    "raw_count",
    "count",
    "area_um2",
    "mito_um2",
    "lost_count",
    "lost_area_um2",
    "lost_mito_um2",
)


def require(ok, label):
    if not ok:
        raise ValueError(f"Failed validation: {label}")


def number(value):
    if value == "" or value is None:
        return None
    x = float(value)
    require(math.isfinite(x), f"nonfinite number {value}")
    return x


def check(row, **expected):
    for k, target in expected.items():
        value = row[k]
        if isinstance(target, str):
            ok = value == target
        else:
            actual = number(value)
            ok = actual == target or (
                actual is not None
                and target is not None
                and math.isclose(actual, target, abs_tol=1e-10)
            )
        if not ok:
            identity = {
                key: row[key] for key in ("field_id", "Id", "rat", "view", "metric") if key in row
            }
            raise ValueError(f"{identity}: {k}={value!r}, expected {target!r}")


def read(path):
    with path.open(newline="", encoding="utf-8") as src:
        return list(csv.DictReader(src, delimiter="\t" if path.suffix == ".tsv" else ","))


def indexed(rows, *columns):
    result = {tuple(r[k] for k in columns): r for r in rows}
    require(len(rows) == len(result), f"duplicate keys in {columns}")
    return result


def ownership(row, geom, size):
    """Reuse the fitted transforms, independently enumerate all covering centres."""
    i = int(row["field_id"])
    pos = np.array([float(row["x_px"]), float(row["y_px"]), 1.0])
    require(np.all((0 <= pos[:2]) & (pos[:2] < size)), "out-of-frame centroid")
    world = geom[i]["matrix"] @ pos
    centre = np.array([(size - 1) / 2, (size - 1) / 2, 1.0])
    candidates, labels = {}, set()
    for j in geom[i]["members"]:
        local = (geom[j]["inverse"] @ world)[:2] + 0.5 + 1e-8
        if np.all((0 <= local) & (local < size)):
            delta = geom[j]["matrix"] @ centre - world
            candidates[j] = delta @ delta
            labels.add(geom[j]["compartment"])
    require(i in candidates, f"field {i} does not cover its own centroid")
    owner = min(j for j, d in candidates.items() if d <= min(candidates.values()) + 1e-6)
    mixed = len(labels) == 2
    support = number(row["owner_support"])
    require(0 <= support <= 1 and (owner != i or support == 1), "owner support")
    check(
        row,
        common_x_px=world[0],
        common_y_px=world[1],
        owner=owner,
        mixed=mixed,
        owner_hit=support > 0,
    )

    # Exported axes are rounded to 0.01 px. Only exact threshold ties are ambiguous.
    major, minor = number(row["Major_axis_length"]), number(row["Minor_axis_length"])
    small = major < 30 or minor < 5
    if major == 30 or minor == 5:
        small = small or "axis_size" in row["exclusion"]
    require(row["edge"] in {"0", "1"} and row["in_tissue"] in {"0", "1"}, "QC flags")
    tests = {
        "outside_tissue": row["in_tissue"] == "0",
        "edge": row["edge"] == "1",
        "axis_size": small,
        "disconnected": int(row["Connected_parts"]) != 1,
        "nonowner": owner != i and support > 0,
        "owner_miss": owner != i and support == 0,
    }
    reasons = [reason for reason, active in tests.items() if active]
    sensitivity = reasons + (["mixed"] if mixed else [])
    check(row, exclusion="|".join(reasons), sensitivity_exclusion="|".join(sensitivity))
    return reasons, mixed, len(candidates)


def summary(row, profiles):
    area, mito = number(row["area_um2"]), number(row["mito_um2"])
    require(0 <= mito <= area and (area or not profiles), "invalid eligible area")
    check(
        row,
        count=len(profiles),
        density=len(profiles) / area if area else None,
        fraction=mito / area if area else None,
        spatial_count=sum(bool(p["window"]) for p in profiles),
    )
    for metric in MEANS:
        values = [number(p[metric]) for p in profiles if p[metric]]
        if metric.startswith("nnd"):
            check(row, **{"n_" + metric: len(values)})
        elif metric == "voronoi_um2":
            cv = stdev(values) / fmean(values) if len(values) > 1 and sum(values) else None
            check(row, voronoi_cv=cv)
        else:
            require(len(values) == len(profiles), f"missing {metric}")
        check(row, **{metric: fmean(values) if values else None})


def spatial(rows, animal):
    require(len(rows) == 20, "spatial curve length")
    l_area = g_area = previous = 0.0
    complete = True
    for i, row in enumerate(sorted(rows, key=lambda r: float(r["radius_um"])), 1):
        radius, exp = i / 10, number(row["exposure"])
        n, pairs, annulus = (int(row[k]) for k in ("centres", "ordered_pairs", "annular_pairs"))
        require(0 <= annulus <= pairs and exp >= 0 and bool(n) == bool(exp), "pair support")
        if exp:
            ripley = math.sqrt(pairs / (math.pi * exp))
            g = annulus / (math.pi * (2 * i - 1) * 0.01 * exp)
            l_area += 0.05 * (previous + ripley - radius)
            previous = ripley - radius
            g_area += 0.1 * (g - 1)
        else:
            require(pairs == 0, "pairs without exposure")
            ripley = g = None
            complete = False
        check(row, radius_um=radius, ripley_l_um=ripley, pair_correlation=g)
    check(
        animal,
        ripley_l_integral_um2=l_area if complete else None,
        pair_correlation_integral_um=g_area if complete else None,
    )


def comparisons(folder, animals):
    pairs = indexed(read(folder / "paired.csv"), "view", "compartment", "metric", "rat")
    effects = indexed(read(folder / "contrasts.csv"), "view", "compartment", "metric", "contrast")
    missing = Counter()
    for view, comp in {(v, c) for v, c, _, _ in animals}:
        for metric in METRICS:
            deltas = {"WT": [], "DMD": []}
            for rat in RATS:
                genotype, sample = rat.split("_")
                eom, ta = (number(animals[view, comp, rat, m][metric]) for m in ("EOM", "TA"))
                delta = eom - ta if None not in (eom, ta) else None
                check(
                    pairs.pop((view, comp, metric, rat)),
                    genotype=genotype,
                    sample=sample,
                    eom=eom,
                    ta=ta,
                    difference=delta,
                )
                if delta is None:
                    missing[metric] += 1
                else:
                    deltas[genotype].append(delta)
            for name in ("WT", "DMD", "DMD-WT"):
                groups = [deltas[k] for k in name.split("-")]
                estimate = se = df = lo = hi = None
                if all(groups):
                    estimate = fmean(groups[0]) - (fmean(groups[1]) if len(groups) == 2 else 0)
                if min(map(len, groups)) >= 2:
                    variances = [float(np.var(x, ddof=1)) / len(x) for x in groups]
                    se = math.sqrt(sum(variances))
                    if se > 0:
                        df = se**4 / sum(v**2 / (len(x) - 1) for v, x in zip(variances, groups))
                        margin = se * t.isf(0.025, df)
                        lo, hi = estimate - margin, estimate + margin
                check(
                    effects.pop((view, comp, metric, name)),
                    estimate=estimate,
                    n_wt=len(deltas["WT"]) if name != "DMD" else 0,
                    n_dmd=len(deltas["DMD"]) if name != "WT" else 0,
                    standard_error=se,
                    df=df,
                    lower95=lo,
                    upper95=hi,
                )
    require(not pairs and not effects, "unexpected pair or contrast")
    return missing


def validate(results, candidate, *, folder=None, size=4096, n_fields=498, n_pairs=168):
    """Validate the final cohort by default, or an explicitly selected stage."""
    snapshot = results / "inputs"
    if folder is None:
        folder = results / "measurements"
    inventory = read(inventory_path(snapshot))
    links = read(snapshot / "overlaps.tsv")
    geom = geometry(inventory, links)
    require(set(geom) == set(range(1, n_fields + 1)), "incomplete field IDs")
    require(len(links) == n_pairs and all(int(p.get("accept", 1)) for p in links), "registrations")
    meta = {}
    for field in inventory:
        muscle, genotype = field["group"].split("_")
        sample = "S" + field["number"]
        meta[field["id"]] = {
            "genotype": genotype,
            "sample": sample,
            "rat": f"{genotype}_{sample}",
            "muscle": muscle,
            "component": geom[int(field["id"])]["component"],
        }
    raw = indexed(read(folder / "measurements.csv"), "field_id", "Id")
    clean = indexed(read(folder / "measurements_cleaned.csv"), "field_id", "Id", "view")
    if folder in (results / "measurements", results / "intermediate/filtered"):
        from .expanded_review import PACK_SHA, excluded, load_review

        review = load_review(snapshot)
        diagnostics = json.loads((folder / "diagnostics.json").read_text())
        info = diagnostics["early_filter"]
        require(
            info["sha256"] == PACK_SHA and info["removed"] == review["removed"],
            "expanded review metadata",
        )
        require(
            excluded(review).isdisjoint((int(i), int(k)) for i, k in raw),
            "rejected label present in saved measurements",
        )
        if folder == results / "measurements":
            require(all(int(r["Connected_parts"]) == 1 for r in raw.values()), "disconnected label")
            require(
                diagnostics["regular"]["eligible"]
                == diagnostics["primary_profiles"]
                == sum(not row["exclusion"] for row in raw.values()),
                "component cleanup totals",
            )
    fields = indexed(read(folder / "fields.csv"), "field_id", "view")
    group = ("view", "compartment", "rat", "muscle")
    animals = indexed(read(folder / "animals.csv"), *group)
    curves = defaultdict(list)
    for row in read(folder / "spatial.csv"):
        curves[tuple(row[k] for k in group)].append(row)

    exclusions, coverage, detected = Counter(), Counter(), Counter()
    retained, per_rat, summaries = defaultdict(list), defaultdict(list), defaultdict(list)
    by_id = {f["id"]: f for f in inventory}
    for (i, label), row in raw.items():
        field = by_id[i]
        check(
            row,
            **meta[i],
            compartment=field["compartment"],
            candidate=candidate,
            nm=float(field["nm"]),
            path=field["path"],
        )
        reasons, mixed, depth = ownership(row, geom, size)
        exclusions.update(reasons)
        coverage[depth] += 1
        detected[i] += 1
        if reasons:
            continue
        for view in VIEWS:
            if view == "sensitivity" and mixed:
                continue
            p = clean.pop((i, label, view))
            comp = "pooled" if view == "pooled" else field["compartment"]
            check(
                p,
                **meta[i],
                mixed=mixed,
                compartment=comp,
                common_x_px=row["common_x_px"],
                common_y_px=row["common_y_px"],
                feret_um=float(row["Minimum_Feret_Diameter"]) * (float(row["nm"]) / 1000),
                profile_area_um2=float(row["Area"]) * (float(row["nm"]) / 1000) ** 2,
            )
            boundary = number(p["boundary_um"])
            require(
                bool(p["window"]) == (boundary is not None) == bool(p["voronoi_um2"]),
                "spatial window",
            )
            for key in ("nnd_um", "nnd3_um", "nnd5_um"):
                if p[key]:
                    require(boundary is not None and 0 <= number(p[key]) <= boundary, key)
            retained[i, view].append(p)
            per_rat[view, comp, p["rat"], p["muscle"]].append(p)
    require(not clean, "ineligible or unmatched cleaned profiles")

    zero, no_tissue, totals = defaultdict(list), defaultdict(list), defaultdict(Counter)
    for i, field in by_id.items():
        step = float(by_id[str(meta[i]["component"])]["nm"]) * 0.001
        primary = fields[i, "primary"]
        for view in VIEWS:
            row = fields.pop((i, view))
            comp = "pooled" if view == "pooled" else field["compartment"]
            check(
                row,
                **meta[i],
                compartment=comp,
                raw_count=detected[i],
                path=field["path"],
                area_um2=int(row["owned_tissue_px"]) * step**2,
                mito_um2=int(row["owned_mito_px"]) * step**2,
            )
            summary(row, retained[i, view])
            for key in ("area_um2", "mito_um2", "count"):
                lost = number(primary[key]) - number(row[key])
                require(lost >= 0 and (view == "sensitivity" or lost == 0), f"pooled change {i}")
                check(row, **{"lost_" + key: lost})
                totals[view][key] += number(row[key])
            if number(row["area_um2"]) == 0:
                no_tissue[view].append(int(i))
            elif int(row["count"]) == 0:
                zero[view].append(int(i))
            summaries[view, comp, row["rat"], row["muscle"]].append(row)
    require(not fields, "unexpected fields")
    expected = {
        (v, c, r, m)
        for v, c, r, m in product(VIEWS, ("SS", "IMF", "pooled"), RATS, ("TA", "EOM"))
        if (v == "pooled") == (c == "pooled")
    }
    require(
        animals.keys() == summaries.keys() == curves.keys() == expected,
        "rat, muscle or view coverage",
    )
    for key, animal in animals.items():
        rows = summaries[key]
        genotype, sample = key[2].split("_")
        check(
            animal,
            genotype=genotype,
            sample=sample,
            field_count=len(rows),
            **{name: math.fsum(number(f[name]) for f in rows) for name in TOTALS},
        )
        summary(animal, per_rat[key])
        spatial(curves[key], animal)
    missing = comparisons(folder, animals)
    return {
        "ok": True,
        "config": candidate,
        "fields": len(inventory),
        "registrations": len(links),
        "paired_rats": sorted(RATS),
        "raw_profiles": len(raw),
        "coverage_depth": coverage,
        "exclusion_flags": exclusions,
        "raw_zero_fields": sorted(int(i) for i in by_id if not detected[i]),
        "positive_area_zero_count": zero,
        "no_tissue": no_tissue,
        "missing_pairs": missing,
        "views": {v: {k: round(n, 5) for k, n in values.items()} for v, values in totals.items()},
    }


def main(argv=None):
    from .dataset import FILTERED_TABLES, MEASUREMENTS, TESTS
    from .early_filter import CONFIG

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", choices=CONFIGS, default="4-2")
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument("--baseline", action="store_true", help="Check the original unfiltered run")
    stage.add_argument("--filtered", action="store_true", help="Check the pre-cleanup 4-2 tables")
    args = parser.parse_args(argv)
    if args.filtered and args.config != CONFIG:
        parser.error("The reviewed filter applies only to 4-2")
    folder = FILTERED_TABLES if args.filtered else MEASUREMENTS
    if args.baseline or args.config != CONFIG:
        folder = TESTS / "measurements" / args.config
    try:
        report = validate(RESULTS, args.config, folder=folder)
    except (ValueError, KeyError, OSError, TypeError) as error:
        print(json.dumps({"ok": False, "error": str(error)}))
        raise SystemExit(1) from error
    print(json.dumps(report, allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    main()
