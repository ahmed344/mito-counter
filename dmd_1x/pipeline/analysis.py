"""Measurement and paired analysis for the study acquisition, after scale selection.

All source tables are kept. Eligibility concerns *profiles*. Foreground fraction
concerns *pixels*, including partial mitochondria on borders. Neither an omitted
profile nor an absent field is interpreted as missing muscle area.
"""

from __future__ import annotations

import csv
import json
import multiprocessing
import os
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
from pathlib import Path

import cv2
import numpy as np
import tifffile
from scipy import stats
from scipy.spatial import cKDTree
from skimage.measure import regionprops

from minimum_feret import compute_minimum_feret_diameter

from .coverage import (
    _BOUNDARY_EPS,
    _DISTANCE_EPS,
    coverage_at,
    geometry,
    owner_at,
    to_common,
)

SHAPE = (4096, 4096)
FIELD_COUNT = 498
RADII = np.arange(1, 21) / 10  # fixed, in µm, comparable across all windows
GROUPS = ("genotype", "rat", "sample", "muscle")
PROFILE_METRICS = (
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
METRICS = (
    "density",
    "fraction",
    *PROFILE_METRICS,
    "voronoi_cv",
    "ripley_l_integral_um2",
    "pair_correlation_integral_um",
)
ORIGINAL = (
    "Id",
    "Centroid",
    "Area",
    "Corrected_area",
    "Major_axis_length",
    "Minor_axis_length",
    "Minimum_Feret_Diameter",
    "Elongation",
    "Circularity",
    "Solidity",
    "NND",
    "3NND",
    "5NND",
    "Voronoi_Cell_Area",
    "Connected_parts",
)
RAW_KEYS = (
    *GROUPS,
    "field_id",
    "component",
    "compartment",
    "path",
    "candidate",
    "nm",
    *ORIGINAL,
    "outline_scale",
    "scale_votes",
    "n_scales",
    "x_px",
    "y_px",
    "common_x_px",
    "common_y_px",
    "owner",
    "mixed",
    "edge",
    "in_tissue",
    "owner_hit",
    "owner_support",
    "exclusion",
    "sensitivity_exclusion",
)
CLEAN_KEYS = (
    *GROUPS,
    "field_id",
    "component",
    "Id",
    "view",
    "compartment",
    "mixed",
    "outline_scale",
    "scale_votes",
    "n_scales",
    "common_x_px",
    "common_y_px",
    *PROFILE_METRICS,
    "boundary_um",
    "window",
)


def _identity(field):
    muscle, genotype = field["group"].split("_")
    sample = "S" + str(int(field["number"]))
    return {"genotype": genotype, "rat": f"{genotype}_{sample}", "sample": sample, "muscle": muscle}


def _validate(fields, processed, candidate):
    ids = {int(f["id"]) for f in fields}
    if len(fields) != FIELD_COUNT or ids != set(range(1, FIELD_COUNT + 1)):
        raise ValueError(f"Expected all {FIELD_COUNT} distinct fields")
    groups = {(f["group"], f["number"], f["compartment"]) for f in fields}
    if groups != set(
        product(("EOM_WT", "TA_WT", "EOM_DMD", "TA_DMD"), ("1", "2", "3"), ("SS", "IMF"))
    ):
        raise ValueError("Expected both muscles and both compartments in each of six rats")
    missing = [
        str(path)
        for i in sorted(ids)
        for name in ("tissue.png", f"labels_{candidate}.tif", f"metrics_{candidate}.csv")
        if not (path := processed / f"{i:04d}" / name).is_file()
    ]
    if missing:
        raise FileNotFoundError(f"{len(missing)} missing field outputs, starting with {missing[0]}")


def _read(field, processed, candidate):
    folder = processed / f"{int(field['id']):04d}"
    tissue = cv2.imread(str(folder / "tissue.png"), cv2.IMREAD_UNCHANGED)
    labels = tifffile.imread(folder / f"labels_{candidate}.tif")
    if (
        tissue is None
        or tissue.shape != SHAPE
        or tissue.dtype != np.uint8
        or np.any((tissue != 0) & (tissue != 255))
    ):
        raise ValueError(f"Invalid tissue mask in {folder}")
    if labels.shape != SHAPE or labels.dtype.kind not in "ui" or np.min(labels) < 0:
        raise ValueError(f"Invalid instance mask in {folder}")
    with (folder / f"metrics_{candidate}.csv").open(newline="", encoding="utf-8") as src:
        reader = csv.DictReader(src)
        if tuple(reader.fieldnames or ()) != ORIGINAL:
            raise ValueError(f"Missing or unexpected metrics header in {folder}")
        rows = list(reader)
    metrics = {int(r["Id"]): r for r in rows}
    if len(rows) != len(metrics):
        raise ValueError(f"Duplicate instance IDs in {folder}")
    props = {p.label: p for p in regionprops(labels)}
    if props.keys() != metrics.keys():
        raise ValueError(f"Metrics IDs differ from integer mask in {folder}")
    for label, p in props.items():
        if float(metrics[label]["Area"]) != p.area:
            raise ValueError(f"Area disagrees with instance {label} in {folder}")
        # Cached field CSVs may contain the legacy minimum-area box width.
        # Always derive this measure from the mask, including on cache reuse.
        metrics[label]["Minimum_Feret_Diameter"] = compute_minimum_feret_diameter(p.image)
    return tissue > 0, labels, props, metrics


def _local_pixels(points, inverse):
    """Sample nearest native pixels, with an explicit footprint check for mask projection."""
    xy = np.floor(points @ inverse[:2, :2].T + inverse[:2, 2] + 0.5).astype(np.int32)
    return xy[:, 1], xy[:, 0]


def _support(prop, field_id, owner, geom, masks):
    """Fraction of the projected visible source profile covered by owner foreground.

    Diagnostic only. Some support can come from an adjacent object. It never
    rescues a detection from the farther field or changes profile eligibility.
    """
    pts = to_common(field_id, geom, prop.coords[:, ::-1])
    y, x = _local_pixels(pts, geom[owner]["inverse"])
    h, w = masks[owner].shape
    ok = (x >= 0) & (y >= 0) & (x < w) & (y < h)
    return float(np.mean(masks[owner][y[ok], x[ok]] >= 2)) if np.any(ok) else 0.0


def _profiles(field, props, metrics, geom, masks, candidate):
    """Read shape from intact instances. Recompute centroids without CSV rounding."""
    i = int(field["id"])
    shape = masks[i].shape
    points = np.array([p.centroid[::-1] for p in props.values()]).reshape(-1, 2)
    owners, mixed = owner_at(i, geom, shape, points)
    world = to_common(i, geom, points)
    for p, (x, y), (cx, cy), owner, cross in zip(props.values(), points, world, owners, mixed):
        owner = int(owner)
        if owner == -1:
            raise ValueError(f"Uncovered centroid in source field {i}")
        row = metrics[p.label]
        foreground = bool(masks[i][int(y + 0.5), int(x + 0.5)] & 1)
        # A bounding-box extremum coincides exactly with an actual labelled pixel.
        top, left, bottom, right = p.bbox
        edge = top == 0 or left == 0 or bottom == shape[0] or right == shape[1]
        support = 1.0 if owner == i else _support(p, i, owner, geom, masks)
        reasons = []
        if not foreground:
            reasons.append("outside_tissue")
        if edge:
            reasons.append("edge")
        if p.axis_major_length <= 30 or p.axis_minor_length <= 5:
            reasons.append("axis_size")
        if int(row["Connected_parts"]) != 1:
            reasons.append("disconnected")
        if owner != i:
            reasons.append("nonowner" if support else "owner_miss")
        yield dict(
            **_identity(field),
            field_id=i,
            component=geom[i]["component"],
            compartment=field["compartment"],
            path=field["path"],
            candidate=candidate,
            nm=float(field["nm"]),
            **row,
            x_px=x,
            y_px=y,
            common_x_px=cx,
            common_y_px=cy,
            owner=owner,
            mixed=int(cross),
            edge=int(edge),
            in_tissue=int(foreground),
            owner_hit=int(support > 0),
            owner_support=support,
            exclusion="|".join(reasons),
            sensitivity_exclusion="|".join(reasons + (["mixed"] if cross else [])),
        )


def _clean(row, view, compartment):
    factor = row["nm"] * 0.001
    out = {k: row[k] for k in CLEAN_KEYS if k in row}
    out.update(
        view=view,
        compartment=compartment,
        profile_area_um2=float(row["Area"]) * factor**2,
        corrected_area_um2=float(row["Corrected_area"]) * factor**2,
        major_um=float(row["Major_axis_length"]) * factor,
        minor_um=float(row["Minor_axis_length"]) * factor,
        feret_um=float(row["Minimum_Feret_Diameter"]) * factor,
        elongation=float(row["Elongation"]),
        circularity=float(row["Circularity"]),
        solidity=float(row["Solidity"]),
    )
    return out


def _paint_grid(grid, origin, inverses, centres, types, planes, totals):
    """Fused scalar equivalent of coverage_at and nearest native pixel sampling.

    Coordinates are float64, with the same candidate order and boundary tolerances
    as the centroid calculations. No fast-math reassociation is allowed.
    """
    count, height, width = planes.shape
    for row in range(grid.shape[0]):
        y = row + origin[1]
        for col in range(grid.shape[1]):
            x = col + origin[0]
            best = np.inf
            owner = -1
            seen = 0
            px = py = 0
            for j in range(count):
                inv = inverses[j]
                u = inv[0, 0] * x + inv[0, 1] * y + inv[0, 2]
                if u < -0.5 - _BOUNDARY_EPS or u >= width - 0.5 - _BOUNDARY_EPS:
                    continue
                v = inv[1, 0] * x + inv[1, 1] * y + inv[1, 2]
                if v < -0.5 - _BOUNDARY_EPS or v >= height - 0.5 - _BOUNDARY_EPS:
                    continue
                seen |= types[j]
                distance = (x - centres[j, 0]) ** 2 + (y - centres[j, 1]) ** 2
                if distance < best - _DISTANCE_EPS:
                    best, owner = distance, j
                    px = max(0, min(width - 1, int(np.floor(u + 0.5))))
                    py = max(0, min(height - 1, int(np.floor(v + 0.5))))
            if owner < 0:
                continue
            value = planes[owner, py, px]
            if value & 1:
                same = value == 3
                grid[row, col] = types[owner] + 4 * (seen == 3)
                totals[owner, 0] += 1
                totals[owner, 1] += same
                if seen == 3:
                    totals[owner, 2] += 1
                    totals[owner, 3] += same


try:
    from numba import njit
except ImportError:
    _compiled_grid = None
else:
    _compiled_grid = njit(nogil=True, fastmath=False)(_paint_grid)


def _mosaic(root, geom, masks, *, compiled=True):
    """Rasterize each covered reference pixel once using its nearest field.

    Native masks encode tissue in bit 0 and foreground in bit 1. Output tissue
    codes are 1 for SS, 2 for IMF, with bit 2 indicating cross-compartment
    coverage. No interpolation of intensities or averaging of detections.
    """
    members = geom[root]["members"]
    h, w = masks[root].shape
    corners = np.array([[0, 0], [w, 0], [0, h], [w, h]]) - 0.5
    bounds = np.vstack([to_common(i, geom, corners) for i in members])
    origin = np.floor(bounds.min(axis=0)).astype(int)
    width, height = np.ceil(bounds.max(axis=0)).astype(int) - origin + 1
    grid = np.zeros((height, width), dtype=np.uint8)
    counts = {i: np.zeros(4, dtype=np.int64) for i in members}
    if len(members) == 1:
        mask = masks[root]
        code = 1 if geom[root]["compartment"] == "SS" else 2
        counts[root][:2] = np.count_nonzero(mask & 1), np.count_nonzero(mask == 3)
        return (mask & 1) * code, np.zeros(2, dtype=int), counts
    if compiled and _compiled_grid is not None:
        inverse = np.stack([geom[i]["inverse"] for i in members])
        centres = np.array([to_common(i, geom, [(w - 1) / 2, (h - 1) / 2]) for i in members])
        types = np.array([1 if geom[i]["compartment"] == "SS" else 2 for i in members])
        totals = np.zeros((len(members), 4), dtype=np.int64)
        _compiled_grid(
            grid, origin, inverse, centres, types, np.stack([masks[i] for i in members]), totals
        )
        if np.count_nonzero(grid) != totals[:, 0].sum():
            raise RuntimeError("Owned tissue does not partition the component")
        return grid, origin, dict(zip(members, totals))
    for top in range(0, height, 768):
        for left in range(0, width, 768):
            tile = grid[top : top + 768, left : left + 768]
            y, x = np.indices(tile.shape)
            pts = np.stack((x + left + origin[0], y + top + origin[1]), axis=-1)
            owner, mixed = coverage_at(root, geom, (h, w), pts)
            for i in members:
                take = owner == i
                if not take.any():
                    continue
                v, u = _local_pixels(pts[take], geom[i]["inverse"])
                # Roundoff within the footprint tolerance at a half-pixel edge.
                values = masks[i][np.clip(v, 0, h - 1), np.clip(u, 0, w - 1)]
                valid, mito, shared = values & 1, values == 3, mixed[take]
                counts[i] += np.array(
                    [valid.sum(), mito.sum(), (valid & shared).sum(), (mito & shared).sum()],
                    dtype=np.int64,
                )
                code = 1 if geom[i]["compartment"] == "SS" else 2
                tile[take] = valid * (code + 4 * shared)
    if np.count_nonzero(grid) != sum(n[0] for n in counts.values()):
        raise RuntimeError("Owned tissue does not partition the component")
    return grid, origin, counts


def _voronoi(window, points):
    """Exact discrete areas within one connected tissue window.

    On each row a site's Euclidean Voronoi cell is an interval. Intersect
    bisector half-planes, then sum only tissue between those two bounds.
    Tied pixels go to the earlier site. Coincident sites share their cell.
    """
    sites, back, multiplicity = np.unique(points, axis=0, return_inverse=True, return_counts=True)
    h, w = window.shape
    if len(sites) == 1:
        return np.full(len(points), np.count_nonzero(window) / len(points))
    rows = np.arange(h)
    integral = cv2.integral(window.astype(np.uint8), sdepth=cv2.CV_32S)
    areas = np.zeros(len(sites))
    for k, site in enumerate(sites):
        lo, hi = np.zeros(h), np.full(h, float(w))
        for j, other in enumerate(sites):
            if k == j:
                continue
            # A pixel belongs here when delta · (pixel - midpoint) <= 0.
            a, b = other - site
            x, y = (other + site) / 2
            if a == 0:
                v = b * (rows - y)
                hi[v >= 0 if j < k else v > 0] = 0
            else:
                cut = x - (b / a) * (rows - y)
                if a > 0:
                    np.minimum(hi, np.ceil(cut) if j < k else np.floor(cut) + 1, out=hi)
                else:
                    np.maximum(lo, np.floor(cut) + 1 if j < k else np.ceil(cut), out=lo)
        r = rows[lo < hi]
        left, right = lo[r].astype(int), hi[r].astype(int)
        areas[k] = (
            integral[r + 1, right] - integral[r, right] - integral[r + 1, left] + integral[r, left]
        ).sum()
    if areas.sum() != np.count_nonzero(window):
        raise RuntimeError("Voronoi cells do not partition the valid tissue window")
    return (areas / multiplicity)[back]


def _spatial(mask, origin, rows, step):
    """Re-estimate distances and reduced-sample pair counts on the valid tissue.

    A k-th neighbour outside the largest completely observed disk is censored.
    Per radius only centres with a fully observed disk contribute ordered pairs.
    The denominator aggregates n_interior * (n_window - 1) / area across windows.
    """
    samples = defaultdict(lambda: np.zeros((len(RADII), 4)))
    if not rows or not mask.any():
        return samples
    pts = np.array([[r["common_x_px"], r["common_y_px"]] for r in rows]) - origin
    xy = np.floor(pts + 0.5).astype(int)
    _, regions, bounds, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=4)
    ids = regions[xy[:, 1], xy[:, 0]]
    # Centroids exactly on seams can round outside the reference-grid mask.
    # Preserve their eligibility for counts and shape; leave spatial metrics blank.
    for region in np.unique(ids[ids > 0]):
        index = np.flatnonzero(ids == region)
        x, y, w, h, area = bounds[region]
        window = regions[y : y + h, x : x + w] == region
        points = pts[index] - [x, y]
        positions = xy[index] - [x, y]
        dt = cv2.distanceTransform(
            np.pad(window.astype(np.uint8), 1), cv2.DIST_L2, cv2.DIST_MASK_PRECISE
        )
        # Conservatively bound distance from the continuous centroid to an
        # invalid pixel square, including holes and all outer image edges.
        clear = dt[1 + positions[:, 1], 1 + positions[:, 0]].astype(float)
        clear -= np.sqrt(0.5) + np.linalg.norm(points - positions, axis=1)
        clear = np.maximum(0.0, clear) * step
        del dt
        cell = _voronoi(window, points) * step**2
        tree = cKDTree(points * step)
        distances = tree.query(points * step, k=[2, 4, 6])[0]
        for j, idx in enumerate(index):
            row = rows[idx]
            row["window"] = f"{row['component']}.{region}"
            row["boundary_um"] = clear[j]
            row["voronoi_um2"] = cell[j]
            for key, d in zip(("nnd_um", "nnd3_um", "nnd5_um"), distances[j]):
                row[key] = d if d <= clear[j] else None
            if len(index) < 2:
                continue
            d = np.linalg.norm(points - points[j], axis=1) * step
            cumulative = np.searchsorted(np.sort(d), RADII, side="right") - 1
            annular = np.diff(cumulative, prepend=0)
            inside = RADII <= clear[j]
            totals = samples[row["field_id"]]
            totals[inside, 0] += 1
            totals[inside, 1] += cumulative[inside]
            totals[inside, 2] += annular[inside]
            totals[inside, 3] += (len(index) - 1) / (float(area) * step**2)
    return samples


def _curve(samples):
    previous = 0.0
    for radius, (n, pairs, annulus, exposure) in zip(RADII, samples):
        yield {
            "radius_um": radius,
            "centres": int(n),
            "ordered_pairs": int(pairs),
            "annular_pairs": int(annulus),
            "exposure": exposure,
            "ripley_l_um": np.sqrt(pairs / (np.pi * exposure)) if exposure else None,
            "pair_correlation": annulus / (np.pi * (radius**2 - previous**2) * exposure)
            if exposure
            else None,
        }
        previous = radius


def _summary(rows, area, mito, curve):
    summary = {
        "count": len(rows),
        "area_um2": area,
        "mito_um2": mito,
        "density": len(rows) / area if area else None,
        "fraction": mito / area if area else None,
        "spatial_count": sum("window" in r for r in rows),
    }
    for metric in PROFILE_METRICS:
        values = [r[metric] for r in rows if r.get(metric) is not None]
        summary[metric] = float(np.mean(values)) if values else None
        if metric.startswith("nnd"):
            summary["n_" + metric] = len(values)
        if metric == "voronoi_um2":
            summary["voronoi_cv"] = (
                np.std(values, ddof=1) / np.mean(values)
                if len(values) > 1 and np.mean(values) > 0
                else None
            )
    summary.update(ripley_l_integral_um2=None, pair_correlation_integral_um=None)
    # Integrate only on a common supported radius range for all groups.
    if all(r["exposure"] > 0 for r in curve):
        deviations = [0.0] + [r["ripley_l_um"] - r["radius_um"] for r in curve]
        widths = np.diff(RADII, prepend=0.0)
        summary["ripley_l_integral_um2"] = np.dot(
            widths, (np.array(deviations[:-1]) + deviations[1:]) / 2
        )
        summary["pair_correlation_integral_um"] = np.dot(
            widths, [r["pair_correlation"] - 1 for r in curve]
        )
    return summary


def _component(root, fields, geom, processed, candidate, screened_ids=frozenset()):
    members = geom[root]["members"]
    step = float(fields[root]["nm"]) / 1000
    if (
        not np.isfinite(step)
        or step <= 0
        or any(not np.isclose(float(fields[i]["nm"]) / 1000, step) for i in members)
    ):
        raise ValueError(f"Invalid or inconsistent calibration for component {root}")
    masks, source = {}, {}
    for i in members:
        tissue, labels, props, metrics = _read(fields[i], processed, candidate)
        masks[i] = tissue.astype(np.uint8) + 2 * (labels > 0).astype(np.uint8)
        source[i] = (props, metrics)
    raw = []
    screened_pixels = []
    for i in members:
        ledger = processed / f"{i:04d}" / f"lineage_{candidate}.json"
        origins = json.loads(ledger.read_text())["objects"]
        props_for_field, field_metrics = source.pop(i)
        for item in _profiles(fields[i], props_for_field, field_metrics, geom, masks, candidate):
            obj = origins.pop(str(item["Id"]))
            item.update(
                outline_scale=obj["source"],
                n_scales=len(obj["votes"]),
                scale_votes="|".join(map(str, obj["votes"])),
            )
            if (i, int(item["Id"])) in screened_ids:
                if item["exclusion"]:
                    raise ValueError("Screen must be a subset of primary profiles")
                item["exclusion"] = "fp_screen"
                item["sensitivity_exclusion"] = "fp_screen|mixed" if item["mixed"] else "fp_screen"
                screened_pixels.append((i, props_for_field[int(item["Id"])].coords))
            raw.append(item)
        if origins:
            raise ValueError(f"Unmatched provenance records in {ledger}")
    # Remove screened foreground after checking owner support and before
    # measuring unique tissue area. Leave the tissue mask unchanged.
    for i, coords in screened_pixels:
        masks[i][coords[:, 0], coords[:, 1]] &= 1
    grid, origin, counts = _mosaic(root, geom, masks)
    tissue_counts = {i: int(np.count_nonzero(masks[i] & 1)) for i in members}
    del masks, tissue, labels, props, metrics, props_for_field, field_metrics, screened_pixels
    cleaned, summaries = [], []
    raw_count = Counter(r["field_id"] for r in raw)
    kept = Counter(r["field_id"] for r in raw if not r["exclusion"])
    classes = sorted({fields[i]["compartment"] for i in members})
    for view in ("primary", "sensitivity", "pooled"):
        # Without a second compartment the exact same observation window and
        # centroids apply to all views. Reuse rather than rerasterise the cells.
        if len(classes) == 1 and view != "primary":
            compartment = "pooled" if view == "pooled" else classes[0]
            for table in (cleaned, summaries):
                table.extend(
                    [
                        dict(r, view=view, compartment=compartment)
                        for r in table
                        if r["view"] == "primary"
                    ]
                )
            continue
        for compartment in ["pooled"] if view == "pooled" else classes:
            selected = [
                i for i in members if view == "pooled" or fields[i]["compartment"] == compartment
            ]
            eligible = [
                _clean(r, view, compartment)
                for r in raw
                if r["field_id"] in selected
                and not r["exclusion"]
                and (view != "sensitivity" or not r["mixed"])
            ]
            if view == "pooled":
                window = grid != 0
            else:
                code = 1 if compartment == "SS" else 2
                window = grid == code if view == "sensitivity" else (grid & 3) == code
            samples = _spatial(window, origin, eligible, step)
            cleaned.extend(eligible)
            for i in selected:
                field = fields[i]
                profiles = [r for r in eligible if r["field_id"] == i]
                area, mito, lost_area, lost_mito = map(int, counts[i])
                if view != "sensitivity":
                    lost_area = lost_mito = 0
                curve = list(_curve(samples[i]))
                summaries.append(
                    dict(
                        **_identity(field),
                        view=view,
                        compartment=compartment,
                        field_id=i,
                        component=root,
                        path=field["path"],
                        raw_count=raw_count[i],
                        native_tissue_px=tissue_counts[i],
                        owned_tissue_px=area - lost_area,
                        owned_mito_px=mito - lost_mito,
                        lost_area_um2=lost_area * step**2,
                        lost_mito_um2=lost_mito * step**2,
                        lost_count=kept[i] - len(profiles),
                        fit_error_px=geom[i]["fit_error_px"],
                        _samples=samples[i],
                        **_summary(
                            profiles,
                            (area - lost_area) * step**2,
                            (mito - lost_mito) * step**2,
                            curve,
                        ),
                    )
                )
    return raw, cleaned, summaries


def _animals(fields, cleaned):
    keys = (*GROUPS, "view", "compartment")
    groups, profiles = defaultdict(list), defaultdict(list)
    for row in fields:
        groups[tuple(row[k] for k in keys)].append(row)
    for row in cleaned:
        profiles[tuple(row[k] for k in keys)].append(row)
    animals, curves = [], []
    for group, records in sorted(groups.items()):
        meta = dict(zip(keys, group))
        totals = {
            k: sum(row[k] for row in records)
            for k in (
                "area_um2",
                "mito_um2",
                "lost_area_um2",
                "lost_mito_um2",
                "lost_count",
                "raw_count",
            )
        }
        samples = np.sum([row.pop("_samples") for row in records], axis=0)
        curve = list(_curve(samples))
        curves.extend(dict(**meta, **c) for c in curve)
        summary = _summary(profiles[group], totals.pop("area_um2"), totals.pop("mito_um2"), curve)
        animals.append(dict(**meta, field_count=len(records), **totals, **summary))
    for rat, muscle in {(r["rat"], r["muscle"]) for r in animals}:
        by_view = {
            (r["view"], r["compartment"]): r
            for r in animals
            if r["rat"] == rat and r["muscle"] == muscle
        }
        for metric, lost in (
            ("area_um2", "lost_area_um2"),
            ("count", "lost_count"),
            ("mito_um2", "lost_mito_um2"),
        ):
            total = by_view["pooled", "pooled"][metric]
            for comp in ("SS", "IMF"):
                p, s = by_view["primary", comp], by_view["sensitivity", comp]
                if not np.isclose(p[metric], s[metric] + s[lost]):
                    raise RuntimeError(f"Sensitivity totals differ for {rat} {muscle} {metric}")
            if not np.isclose(total, sum(by_view["primary", c][metric] for c in ("SS", "IMF"))):
                raise RuntimeError(f"Pooled totals differ for {rat} {muscle} {metric}")
    return animals, curves


def _interval(first, second=None):
    """Two-sided 95% Student interval for paired differences, or Welch for interaction."""
    arrays = [first] if second is None else [first, second]
    result = {
        "estimate": None,
        "lower95": None,
        "upper95": None,
        "df": None,
        "standard_error": None,
    }
    if any(not x for x in arrays):
        return result
    delta = np.mean(first) - (np.mean(second) if second is not None else 0.0)
    result["estimate"] = float(delta)
    if any(len(x) < 2 for x in arrays):
        return result
    parts = [np.var(x, ddof=1) / len(x) for x in arrays]
    variance = sum(parts)
    if variance <= 0:
        result["standard_error"] = 0.0
        return result  # no estimated variation, avoid claiming a precise interval
    dof = variance**2 / sum(v**2 / (len(x) - 1) for v, x in zip(parts, arrays))
    se = float(np.sqrt(variance))
    margin = stats.t.ppf(0.975, dof) * se
    result.update(lower95=delta - margin, upper95=delta + margin, df=dof, standard_error=se)
    return result


def _paired(animals):
    blocks = defaultdict(dict)
    for r in animals:
        key = (r["view"], r["compartment"], r["rat"])
        if r["muscle"] in blocks[key]:
            raise ValueError(f"Duplicate muscle summary for {key}")
        blocks[key][r["muscle"]] = r
    pairs, groups, contrasts = [], defaultdict(lambda: {"WT": [], "DMD": []}), []
    for (view, comp, rat), records in sorted(blocks.items()):
        if set(records) != {"TA", "EOM"}:
            raise ValueError(f"Unpaired muscles for {rat} in {view} {comp}")
        genotype, sample = records["EOM"]["genotype"], records["EOM"]["sample"]
        for metric in METRICS:
            eom, ta = records["EOM"][metric], records["TA"][metric]
            paired = groups[view, comp, metric][genotype]
            difference = None
            if eom is not None and ta is not None:
                difference = eom - ta
                paired.append(difference)
            pairs.append(
                {
                    "genotype": genotype,
                    "rat": rat,
                    "sample": sample,
                    "view": view,
                    "compartment": comp,
                    "metric": metric,
                    "eom": eom,
                    "ta": ta,
                    "difference": difference,
                }
            )
    for (view, comp, metric), group in groups.items():
        wt, dmd = group["WT"], group["DMD"]
        for contrast, method, result in (
            ("WT", "paired_t", _interval(wt)),
            ("DMD", "paired_t", _interval(dmd)),
            ("DMD-WT", "welch_on_paired_differences", _interval(dmd, wt)),
        ):
            contrasts.append(
                dict(
                    view=view,
                    compartment=comp,
                    metric=metric,
                    contrast=contrast,
                    method=method,
                    n_wt=len(wt) if contrast != "DMD" else 0,
                    n_dmd=len(dmd) if contrast != "WT" else 0,
                    **result,
                )
            )
    return pairs, contrasts


def _save(path, rows, header=None):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=header or tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _components(roots, by_id, geom, processed, candidate, screened_ids=frozenset()):
    """Run independent registered regions in parallel, return in acquisition order."""
    workers = int(os.environ.get("DMD_COMPONENT_WORKERS", min(10, os.cpu_count() or 1)))
    if SHAPE != (4096, 4096) or workers <= 1:
        for root in roots:
            yield _component(root, by_id, geom, processed, candidate, screened_ids)
        return
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=cv2.setNumThreads,
        initargs=(1,),
    ) as pool:
        tasks = {}
        for root in sorted(roots, key=lambda r: -len(geom[r]["members"])):
            ids = geom[root]["members"]
            future = pool.submit(
                _component,
                root,
                {i: by_id[i] for i in ids},
                {i: geom[i] for i in ids},
                processed,
                candidate,
                screened_ids,
            )
            tasks[future] = root
        complete = {}
        for n, f in enumerate(as_completed(tasks), 1):
            complete[tasks[f]] = f.result()
            if n % 10 == 0 or n == len(roots):
                print(f"Measured {n}/{len(roots)} registered regions", flush=True)
    for root in roots:
        yield complete.pop(root)


def analyze(
    fields, pairs, processed: Path, results: Path, candidate: str, *, screened_ids=frozenset()
):
    """Process a complete run at the selected scales. Never read or write RAW images."""
    if candidate not in {"4", "4-1", "4-2", "4-8", "4-1-2-8"}:
        raise ValueError(f"Unexpected scale configuration {candidate!r}")
    if screened_ids:
        from .dataset import RESULTS

        if any(
            results.resolve().is_relative_to((RESULTS / name).resolve())
            for name in ("measurements", "intermediate", "tests/measurements")
        ):
            raise ValueError("Write experimental exclusions to a separate directory")
    _validate(fields, processed, candidate)
    geom = geometry(fields, pairs)
    by_id = {int(f["id"]): f for f in fields}
    roots = sorted({entry["component"] for entry in geom.values()})
    raw, cleaned, summaries = [], [], []
    for source, eligible, records in _components(
        roots, by_id, geom, processed, candidate, screened_ids
    ):
        raw.extend(source)
        cleaned.extend(eligible)
        summaries.extend(records)
    animals, curves = _animals(summaries, cleaned)
    paired, contrasts = _paired(animals)
    if len(animals) != 60 or len(summaries) != 3 * FIELD_COUNT:
        raise RuntimeError("Incomplete paired dataset or missing field views")
    main = [r for r in summaries if r["view"] == "primary"]
    diagnostics = {
        "candidate": candidate,
        "fields": len(main),
        "components": len(roots),
        "rats": sorted({r["rat"] for r in main}),
        "raw_profiles": len(raw),
        "primary_profiles": sum(r["count"] for r in main),
        "raw_zero_fields": [r["field_id"] for r in main if not r["raw_count"]],
        "no_unique_tissue": [r["field_id"] for r in main if not r["area_um2"]],
        "primary_without_spatial_window": sum(r["count"] - r["spatial_count"] for r in main),
        "exclusions": dict(
            Counter(reason for r in raw for reason in r["exclusion"].split("|") if reason)
        ),
        "methods": {
            "coverage": "Nearest covering field centre on the earliest field's native lattice. "
            "A tie goes to the lowest field ID. Foreground uses the owner's tissue mask.",
            "shape": "Intact instances. Exclude native border contact, major axis <=30 px, "
            "minor axis <=5 px, disconnected, outside tissue or non-owning centroids.",
            "owner_support": "Fraction of the projected visible mask on owner foreground, "
            "independent of owner QC. Zero support flags a possible missed detection.",
            "fraction": "Mitochondrial foreground within unique whole-fibre tissue, including "
            "partial profiles. This is separate from eligibility for shape and counting.",
            "spatial": "Native 4-connected tissue, discrete clipped Voronoi cells, neighbours "
            "censored at unobserved edges. Reduced-sample Ripley L and annular pair "
            "correlation at 0.1 to 2 µm. Integrals require coverage of all 20 radii.",
            "contrasts": "EOM minus TA within rat. Interaction is DMD minus WT paired differences. "
            "Exploratory 95% t intervals, no multiplicity correction. Blank interval "
            "for fewer than two observations per group or no estimated variance.",
        },
    }
    if screened_ids:
        if diagnostics["exclusions"].get("fp_screen", 0) != len(screened_ids):
            raise ValueError("Unknown screened profiles")
        diagnostics["methods"]["fp_screen"] = (
            "Exploratory screen. Remove the specified owner profiles and their owned foreground. "
            "Original overlap support and tissue areas are unchanged."
        )
    results.mkdir(parents=True, exist_ok=True)
    _save(results / "measurements.csv", raw, RAW_KEYS)
    _save(results / "measurements_cleaned.csv", cleaned, CLEAN_KEYS)
    for name, rows in (
        ("fields", summaries),
        ("animals", animals),
        ("spatial", curves),
        ("paired", paired),
        ("contrasts", contrasts),
    ):
        _save(results / f"{name}.csv", rows)
    (results / "diagnostics.json").write_text(
        json.dumps(diagnostics, indent=2, allow_nan=False) + "\n"
    )
    return diagnostics
