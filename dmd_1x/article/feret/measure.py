"""Remeasure minimum Feret diameters from the saved 4-2 labels and original tables."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import tifffile
from scipy.ndimage import find_objects
from scipy.spatial import ConvexHull

from dmd_1x.pipeline.analysis import FIELD_COUNT, SHAPE
from dmd_1x.pipeline.dataset import read_table, sha, write_table
from dmd_1x.pipeline.expanded_review import PACK_SHA, excluded
from dmd_1x.pipeline.validate_full import require
from minimum_feret import compute_minimum_feret_diameter

from .tables import rebuild, summaries


def reference_width(mask):
    """Independent supporting-line calculation from occupied row endpoints."""
    y = np.flatnonzero(mask.any(axis=1))
    first = mask[y].argmax(axis=1)
    last = mask.shape[1] - 1 - mask[y, ::-1].argmax(axis=1)
    points = np.vstack(
        [np.column_stack([first, y]), np.column_stack([last, y])]
    ).astype(float)
    if len(y) <= 1 or np.linalg.matrix_rank(points - points[0]) < 2:
        return 0.0
    hull = ConvexHull(points)
    distances = -(
        points[hull.vertices] @ hull.equations[:, :2].T + hull.equations[:, 2]
    )
    return float(distances.max(axis=0).min())


def field(fid, *, study, out):
    """Check original units, masks and widths before writing one corrected copy."""
    folder = study / "Processed/fields" / f"{fid:04d}"
    meta = json.loads((folder / "input.json").read_text())
    require(int(meta["id"]) == fid, f"field ID {fid}")
    data = (folder / "labels_4-2.tif").read_bytes()
    labels = tifffile.imread(io.BytesIO(data))
    require(labels.shape == SHAPE, f"field {fid} label dimensions")
    slots = find_objects(labels)
    path = folder / "metrics_4-2.csv"
    metrics = read_table(path)
    ids = {int(row["Id"]) for row in metrics}
    require(len(ids) == len(metrics), f"field {fid} duplicate profile")
    require(
        ids == {i for i, box in enumerate(slots, 1) if box}, f"field {fid} label IDs"
    )
    values = []
    for row in metrics:
        idx = int(row["Id"])
        key = f"field {fid}, profile {idx}"
        mask = (labels[slots[idx - 1]] == idx).astype(np.uint8)
        area = int(mask.sum())
        require(float(row["Area"]) == area, f"{key} area")
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        require(len(contours) == 1, f"{key} connectivity")
        contour = contours[0]
        legacy = min(cv2.minAreaRect(contour)[1]) if len(contour) >= 3 else 0.0
        require(f"{legacy:.2f}" == row["Minimum_Feret_Diameter"], f"{key} legacy width")
        width = compute_minimum_feret_diameter(mask)
        error = abs(width - reference_width(mask))
        require(error < 1e-8 and width <= legacy + 0.002, f"{key} caliper width")
        row["Minimum_Feret_Diameter"] = width
        values.append((fid, idx, float(meta["nm"]), area, legacy, width, error))
    dest = out / "per_field" / f"{fid:04d}"
    dest.mkdir()
    write_table(dest / path.name, metrics)
    return values, (fid, hashlib.sha256(data).hexdigest(), sha(path), len(values))


def compare(study, out, workers):
    values, manifest = [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        measure = partial(field, study=study, out=out)
        for rows, record in pool.map(measure, range(1, FIELD_COUNT + 1)):
            values.extend(rows)
            manifest.append(record)
            if len(manifest) % 50 == 0:
                print(f"Measured {len(manifest)} fields", flush=True)

    dest = out / "comparison"
    pd.DataFrame(
        manifest,
        columns=["field_id", "label_sha256", "legacy_metrics_sha256", "n_instances"],
    ).to_csv(dest / "mask_manifest.csv", index=False)
    widths = pd.DataFrame(
        values,
        columns=[
            "field_id",
            "Id",
            "nm_per_pixel",
            "mask_area_px",
            "box_full_px",
            "exact_feret_px",
            "check_error_px",
        ],
    )
    src = study / "results/measurements"
    raw = pd.read_csv(
        src / "measurements.csv", float_precision="round_trip", low_memory=False
    )
    keys = ["field_id", "Id"]
    data = raw.merge(widths, on=keys, how="left", validate="one_to_one")
    require(
        len(widths) == len(data) == 16308 and data.exact_feret_px.notna().all(),
        "profile IDs",
    )
    require((data.nm == data.nm_per_pixel).all(), "field calibrations")
    require((data.Area == data.mask_area_px).all(), "mask areas")
    require(
        (data.Minimum_Feret_Diameter == data.box_full_px.round(2)).all(),
        "historical widths",
    )
    data["legacy_feret_um"] = data.Minimum_Feret_Diameter * (data.nm * 0.001)
    data["exact_feret_um"] = data.exact_feret_px * (data.nm * 0.001)
    data["legacy_minus_exact_nm"] = (data.legacy_feret_um - data.exact_feret_um) * 1000
    data["box_full_minus_exact_nm"] = (data.box_full_px - data.exact_feret_px) * data.nm
    data["reduction_pct_of_legacy"] = (
        100
        * (data.legacy_feret_um - data.exact_feret_um)
        / data.legacy_feret_um.replace(0, np.nan)
    )
    data["equal_at_0.01px"] = data.exact_feret_px.round(2).eq(
        data.Minimum_Feret_Diameter
    )
    groups = ["genotype", "rat", "muscle", "compartment", "component"]
    columns = [
        *keys,
        *groups,
        "nm_per_pixel",
        "mask_area_px",
        "Minimum_Feret_Diameter",
        "box_full_px",
        "exact_feret_px",
        "legacy_feret_um",
        "exact_feret_um",
        "legacy_minus_exact_nm",
        "box_full_minus_exact_nm",
        "reduction_pct_of_legacy",
        "equal_at_0.01px",
        "check_error_px",
        "exclusion",
    ]
    measured = data[columns].rename(
        columns={"Minimum_Feret_Diameter": "legacy_feret_px"}
    )
    primary = measured.loc[measured.exclusion.isna()].drop(columns="exclusion")
    clean = pd.read_csv(src / "measurements_cleaned.csv", float_precision="round_trip")
    original = clean.loc[clean.view == "primary"]
    joined = original.merge(primary, on=keys + groups, validate="one_to_one")
    require(len(primary) == len(original) == len(joined) == 11033, "primary profiles")
    require(
        (joined.feret_um == joined.legacy_feret_um).all(), "original calibrated widths"
    )
    require((joined.exact_feret_um > 0).all(), "positive widths")
    measured.to_csv(dest / "all_instances.csv", index=False)
    primary.to_csv(dest / "profiles.csv", index=False)
    summaries(primary, dest)


def check_inputs(study):
    """Bind the reviewer decisions to the selected study, even outside the default mount."""
    inputs = study / "results/inputs"
    pack = inputs / "expanded_4-2.json"
    require(sha(pack) == PACK_SHA, "review file")
    review = json.loads(pack.read_text())
    protocol = inputs / "protocol.json"
    require(sha(protocol) == review["protocol"], "segmentation protocol")
    require(sha(inputs / "repeat.tsv") == review["inventory"], "inventory")
    require(
        sha(inputs / "overlaps.tsv") == json.loads(protocol.read_text())["overlaps"],
        "geometry",
    )
    return excluded(review)


def verify(out, reference):
    """Check all newly generated files against the frozen correction, byte for byte."""
    files = [p.relative_to(out) for p in out.rglob("*") if p.is_file()]
    for path in sorted(files):
        require(
            sha(out / path) == sha(reference / path), f"reference mismatch in {path}"
        )
    print(f"Matched {len(files)} files against the supplied reference.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=Path("data/DMD_1X"))
    parser.add_argument(
        "--out", type=Path, required=True, help="New directory outside the study"
    )
    parser.add_argument("--workers", type=int, default=8, help="Parallel CPU workers")
    parser.add_argument(
        "--reference", type=Path, help="Optional exact_feret directory to verify"
    )
    args = parser.parse_args(argv)
    study, out = args.study.resolve(), args.out.resolve()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if out.exists() or args.out.is_symlink() or out.is_relative_to(study):
        parser.error("--out must be a new directory outside the study")
    if args.reference and (
        not args.reference.is_dir() or out.is_relative_to(args.reference.resolve())
    ):
        parser.error("Provide a reference directory separate from --out")
    rejected = check_inputs(study)
    out.mkdir(parents=True, exist_ok=False)
    for name in ("comparison", "per_field", "measurements"):
        (out / name).mkdir()
    cv2.setNumThreads(1)
    compare(study, out, args.workers)
    rebuild(study, out, rejected)
    if args.reference:
        verify(out, args.reference)
    print(f"Verified the corrected measurements in {out}")


if __name__ == "__main__":
    main()
