"""Build the offline field explorer from completed DMD measurements."""

from __future__ import annotations

import base64
import csv
import json
import shutil
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2 as cv
import numpy as np
import tifffile

from dmd_1x.pipeline.coverage import coverage, geometry, to_common


def _runs(image):
    """Encode exact horizontal nonzero runs as little-endian uint16 y,x,width,value."""
    h, w = image.shape
    if max(h, w) >= 65536 or image.dtype.kind not in "ui" or image.max() >= 65536:
        raise ValueError("Invalid run dimensions or labels")
    changes = np.empty((h, w + 1), dtype=bool)
    changes[:, 0] = changes[:, -1] = True
    np.not_equal(image[:, :-1], image[:, 1:], out=changes[:, 1:w])
    y, x = np.nonzero(changes)
    first = np.flatnonzero(x < w)
    values = image[y[first], x[first]]
    start = first[values != 0]
    packed = np.column_stack(
        (y[start], x[start], x[start + 1] - x[start], image[y[start], x[start]])
    ).astype("<u2")
    return base64.b64encode(packed.tobytes()).decode("ascii")


def _tables(results, candidate):
    profiles = defaultdict(list)
    summaries = defaultdict(dict)
    with (results / "measurements.csv").open(newline="", encoding="utf-8") as file:
        for r in csv.DictReader(file):
            if r["candidate"] != candidate:
                raise ValueError("Measurements and selected configuration differ")
            nm = float(r["nm"])
            profiles[int(r["field_id"])].append(
                {
                    "id": int(r["Id"]),
                    "x": float(r["x_px"]),
                    "y": float(r["y_px"]),
                    "area": float(r["Area"]) * (nm / 1000) ** 2,
                    "feret": float(r["Minimum_Feret_Diameter"]) * nm / 1000,
                    "owner": int(r["owner"]),
                    "support": float(r["owner_support"]),
                    "primary": r["exclusion"],
                    "sensitivity": r["sensitivity_exclusion"],
                }
            )
    with (results / "fields.csv").open(newline="", encoding="utf-8") as file:
        for r in csv.DictReader(file):
            if r["view"] in ("primary", "sensitivity"):
                field, view = int(r["field_id"]), r["view"]
                if view in summaries[field]:
                    raise ValueError(f"Duplicate summary for field {field} in {view}")
                summaries[field][view] = {
                    k: float(r[k]) if r[k] else None
                    for k in ("area_um2", "density", "fraction", "count", "raw_count")
                }
    return profiles, summaries


def _json(data):
    return json.dumps(data, separators=(",", ":"), allow_nan=False)


def build_fields(fields, pairs, processed, results, destination, candidate, *, native_root=None):
    """Save portable PNGs, local script payloads and an index.html#<field_id> page."""
    processed, results, destination = map(Path, (processed, results, destination))
    native_root = processed if native_root is None else Path(native_root)
    geom = geometry(fields, pairs)
    profiles, summaries = _tables(results, candidate)
    if set(summaries) != set(geom) or not set(profiles).issubset(geom):
        raise ValueError("Field summaries and measurements do not match the inventory")
    assets = destination / "images"
    assets.mkdir(parents=True, exist_ok=True)

    def build(field):
        i = int(field["id"])
        folder = processed / f"{i:04d}"
        image = tifffile.imread(native_root / folder.name / "native.tif")
        labels = tifffile.imread(folder / f"labels_{candidate}.tif")
        tissue = cv.imread(str(folder / "tissue.png"), cv.IMREAD_UNCHANGED)
        if (
            image.ndim != 2
            or image.dtype != np.uint8
            or labels.shape != image.shape
            or tissue is None
            or tissue.shape != image.shape
        ):
            raise ValueError(f"Inconsistent source imagery for field {i}")
        rows = profiles[i]
        counts = np.bincount(labels.ravel())
        ids = np.flatnonzero(counts[1:]) + 1
        if sorted(p["id"] for p in rows) != ids.tolist():
            raise ValueError(f"Mask and profile IDs differ for field {i}")
        for view in ("primary", "sensitivity"):
            s = summaries[i][view]
            if s["raw_count"] != len(rows) or s["count"] != sum(not p[view] for p in rows):
                raise ValueError(f"Inconsistent counts in {view} for field {i}")
        lineage = folder / f"lineage_{candidate}.json"
        if lineage.exists():
            sources = json.loads(lineage.read_text())["objects"]
            for p in rows:
                src = sources[str(p["id"])]
                p.update(source=src["source"], votes=src["votes"])
                if "parent" in src:
                    p.update(parent=src["parent"], rank=src["rank"], parts=src["parts"])
        qc = folder / "tissue.json"
        flags = json.loads(qc.read_text())["flags"] if qc.exists() else []
        owned, mixed = coverage(i, geom, image.shape)
        planes = (tissue == 0).astype(np.uint8)
        planes[~owned] |= 2
        planes[mixed] |= 4
        h, w = image.shape
        # Source footprint outlines in the current field, drawn at pixel edges.
        footprint = np.array([[0, 0], [w, 0], [w, h], [0, h]]) - 0.5
        boundaries = []
        inv = geom[i]["inverse"]
        for j in geom[i]["members"]:
            if j != i:
                points = to_common(j, geom, footprint) @ inv[:2, :2].T + inv[:2, 2] + 0.5
                boundaries.append(points.round(4).tolist())
        data = {
            "id": i,
            "labels": _runs(labels),
            "planes": _runs(planes),
            "profiles": rows,
            "views": summaries[i],
            "flags": flags,
            "outlines": boundaries,
            "direct": geom[i]["direct"],
            "nm": float(field["nm"]),
        }
        if not cv.imwrite(str(assets / f"{i}.png"), image, [cv.IMWRITE_PNG_COMPRESSION, 0]):
            raise OSError(f"Could not write native image {i}")
        (assets / f"{i}.js").write_text(f"fieldData({_json(data)});\n", encoding="utf-8")
        muscle, genotype = field["group"].split("_")
        return {
            "id": i,
            "name": f"{muscle} · {genotype} S{field['number']} · {field['compartment']}",
            "flagged": bool(flags),
            "mixed": bool(mixed.any()),
            "missed": any("owner_miss" in p["primary"] for p in rows),
        }

    with ThreadPoolExecutor(max_workers=3) as pool:
        index = list(pool.map(build, sorted(fields, key=lambda row: int(row["id"]))))
    metadata = {"fields": index, "candidate": candidate}
    diagnostics = results / "diagnostics.json"
    if diagnostics.is_file():
        info = json.loads(diagnostics.read_text(encoding="utf-8"))
        for key in ("early_filter", "regular"):
            if key in info:
                metadata[key] = info[key]
    (destination / "fields.js").write_text(f"const DATA={_json(metadata)};\n", encoding="utf-8")
    shutil.copyfile(Path(__file__).with_suffix(".html"), destination / "index.html")
