"""Build the DMD cohort report from completed measurements."""

from __future__ import annotations

import csv
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import quote

import cv2 as cv

from dmd_1x.pipeline.analysis import METRICS
from dmd_1x.pipeline.cleanup import OUTPUT, PROCESSED
from dmd_1x.pipeline.dataset import VIEW, inventory, sha
from dmd_1x.pipeline.early_filter import ACTIVE, CONFIG
from dmd_1x.pipeline.early_filter import OUTPUT as PARENT

from .field_view import build_fields
from .margin_sheet import build_sheets

_TEXT = {
    "rat",
    "sample",
    "muscle",
    "genotype",
    "compartment",
    "view",
    "metric",
    "method",
    "contrast",
    "path",
}


def _read(path):
    with path.open(newline="", encoding="utf-8") as handle:
        yield from csv.DictReader(handle)


def _numeric(row):
    return {k: (v if k in _TEXT else None if v == "" else float(v)) for k, v in row.items()}


def _equal(a, b):
    return a == b or (a is not None and b is not None and math.isclose(a, b, abs_tol=1e-10))


def _verify(results, data):
    """Reconcile counts and exposures with downloads before publishing the local HTML."""
    raw, misses, cleaned = Counter(), Counter(), Counter()
    support = defaultdict(Counter)
    for r in _read(results / "measurements.csv"):
        key = int(r["field_id"])
        if r["candidate"] != data["candidate"]:
            raise ValueError(f"Different configuration for field {key}")
        raw[key] += 1
        if r.get("scale_votes"):
            group = support[r["scale_votes"]]
            group["raw"] += 1
            group["kept"] += int(not r["exclusion"])
            group["misses"] += int("owner_miss" in r["exclusion"])
        if "owner_miss" in r["exclusion"]:
            misses[key] += 1
    for r in _read(results / "measurements_cleaned.csv"):
        cleaned[r["view"], int(r["field_id"])] += 1
    diag = data["diagnostics"]
    if support:
        if sum(g["kept"] for g in support.values()) != diag["primary_profiles"]:
            raise ValueError("Scale counts disagree with primary cleaned profiles")
        data["support"] = dict(sorted(support.items()))
    if sum(raw.values()) != diag["raw_profiles"]:
        raise ValueError("Raw profile totals disagree with diagnostics")
    if len(data["fields"]) != diag["fields"] * 3:
        raise ValueError("Missing or duplicate field views")
    acquisitions = {
        f["field_id"]: f["compartment"] for f in data["fields"] if f["view"] == "primary"
    }
    if len(acquisitions) != diag["fields"]:
        raise ValueError("Missing primary fields")
    groups = defaultdict(list)
    checked = set()
    for field in data["fields"]:
        i = field["field_id"]
        key = field["view"], i
        if key in checked or raw[i] != field["raw_count"] or cleaned.pop(key, 0) != field["count"]:
            raise ValueError(f"Profile export disagrees with field {key}")
        checked.add(key)
        field.update(acquisition=acquisitions[i], owner_misses=misses[i])
        groups[field["view"], field["compartment"], field["rat"], field["muscle"]].append(field)
    if cleaned or len(groups) != 60 or len(data["animals"]) != 60:
        raise ValueError("Incomplete paired cohort")
    observed = {}
    for animal in data["animals"]:
        key = animal["view"], animal["compartment"], animal["rat"], animal["muscle"]
        records = groups.pop(key)
        for k in ("area_um2", "mito_um2", "count", "lost_area_um2", "lost_mito_um2", "lost_count"):
            if not _equal(animal[k], sum(f[k] for f in records)):
                raise ValueError(f"Incorrect {k} for {key}")
        area = animal["area_um2"]
        for metric, numerator in (("density", "count"), ("fraction", "mito_um2")):
            if not _equal(animal[metric], animal[numerator] / area if area else None):
                raise ValueError(f"Incorrect {metric} for {key}")
        observed[key] = animal
    if len(data["paired"]) != len(METRICS) * 30 or len(data["contrasts"]) != len(METRICS) * 15:
        raise ValueError("Missing paired or contrast rows")
    for p in data["paired"]:
        key = p["view"], p["compartment"], p["rat"]
        eom, ta = (observed[(*key, muscle)][p["metric"]] for muscle in ("EOM", "TA"))
        diff = eom - ta if None not in (eom, ta) else None
        if not all(
            _equal(p[k], value) for k, value in (("eom", eom), ("ta", ta), ("difference", diff))
        ):
            raise ValueError(f"Paired values disagree with animal measurements for {key}")


def build_report(results, destination, candidate):
    """Generate index.html with embedded summaries; keep download and image links relative."""
    results, destination = Path(results), Path(destination)
    original = (results / "diagnostics.json").read_text(encoding="utf-8")
    diagnostics = json.loads(original)
    if candidate != diagnostics["candidate"]:
        raise ValueError("Wrong configuration for cohort results")
    data = {
        "candidate": candidate,
        "diagnostics": diagnostics,
        "diagnosticsFile": original,
        "source": quote(os.path.relpath(results, destination)),
    }
    for name in ("fields", "animals", "paired", "contrasts", "spatial"):
        data[name] = [_numeric(row) for row in _read(results / f"{name}.csv")]
    if (results / "tissue_qc.csv").is_file() and (destination / "qc/index.html").is_file():
        masks = list(_read(results / "tissue_qc.csv"))
        if len(masks) != diagnostics["fields"] or {int(r["field_id"]) for r in masks} != {
            int(f["field_id"]) for f in data["fields"]
        }:
            raise ValueError("Missing or duplicate fibre mask QC records")
        data["qc"] = {
            "flagged": sum(m["needs_review"] == "True" for m in masks),
            "reviewed": sum(m["reviewed"] == "True" for m in masks),
        }
    _verify(results, data)
    if (results / "disconnected_qc.csv").exists():
        records = list(_read(results / "disconnected_qc.csv"))
        if len(records) != diagnostics["exclusions"].get("disconnected", 0):
            raise ValueError("Inconsistent disconnected profile counts")
        data["fragments"] = [
            [int(r["field_id"]), int(r["Id"]), int(r["extra_px"]), float(r["largest_fraction"])]
            for r in records
            if r["exclusion"] == "disconnected"
        ]
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    destination.mkdir(parents=True, exist_ok=True)
    target = destination / "index.html"
    temporary = target.with_suffix(".tmp")
    temporary.write_text(template.replace("__COHORT_DATA__", payload), encoding="utf-8")
    temporary.replace(target)
    return target


def run():
    """Verify source images and lineage, then render the current cohort and fields."""
    cv.setNumThreads(1)
    rows, pairs = inventory()
    destination = VIEW / "cohort"
    diag = json.loads((OUTPUT / "diagnostics.json").read_text())
    parent = json.loads((PARENT / "diagnostics.json").read_text())
    policy = diag["regular"]
    expected = parent["primary_profiles"] + policy["mainAdded"] + policy["extraAdded"]
    if (
        diag["candidate"] != CONFIG
        or diag["early_filter"] != parent["early_filter"]
        or policy["eligible"] != diag["primary_profiles"]
        or policy["eligible"] != expected
    ):
        raise ValueError("Split summary disagrees with the filtered cohort or measured counts")

    # Native images and fibre QC come from the parent run. Only instance masks change.
    for row in rows:
        name = f"{int(row['id']):04d}"
        old, new = ACTIVE / name, PROCESSED / name
        for asset in ("input.json", "tissue.png", "tissue.json"):
            if sha(old / asset) != sha(new / asset):
                raise ValueError(f"Different source or tissue for field {name}: {asset}")
        source = json.loads((old / "screened.json").read_text())
        if source["files"]["native.tif"] != sha(old / "native.tif"):
            raise ValueError(f"Changed native image for field {name}")
        lineage = json.loads((new / "lineage_4-2.json").read_text())
        if lineage["mask_sha256"] != sha(new / "labels_4-2.tif") or lineage[
            "parent_mask_sha256"
        ] != sha(old / "labels_4-2.tif"):
            raise ValueError(f"Instance masks disagree with lineage in field {name}")
    print("Rendering fields from the new component masks", flush=True)
    build_fields(rows, pairs, PROCESSED, OUTPUT, destination / "fields", CONFIG, native_root=ACTIVE)
    build_sheets(rows, ACTIVE, destination / "qc", CONFIG)
    return build_report(OUTPUT, destination, CONFIG)


if __name__ == "__main__":
    print(run())
