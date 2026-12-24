"""Independently audit the saved 4× + 2× outputs against the original segmentation."""

import csv
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import tifffile

from dmd_1x.pipeline.dataset import SIZE

SCALES = ("2", "4", "4-2")
EXPECTED = {f"labels_{s}.tif" for s in SCALES} | {f"metrics_{s}.csv" for s in SCALES}


def _check_table(path, areas):
    with path.open(newline="") as stream:
        rows = csv.DictReader(stream)
        if not {"Id", "Area"}.issubset(rows.fieldnames or []):
            raise ValueError(f"Missing metric columns in {path}")
        seen = set()
        for row in rows:
            i = int(row["Id"])
            if i in seen or areas.get(i) != float(row["Area"]):
                raise ValueError(f"Duplicate or incorrect area for label {i} in {path}")
            seen.add(i)
        if seen != areas.keys():
            raise ValueError(f"Missing labels in {path}: {areas.keys() - seen}")


def _check_scale(src, dst, scale, remove, retained=None):
    name = f"labels_{scale}.tif"
    original = tifffile.imread(src / name)
    saved = tifffile.imread(dst / name)
    if (
        original.shape != (SIZE, SIZE)
        or original.dtype != np.uint16
        or saved.dtype != original.dtype
    ):
        raise ValueError(f"Unexpected label format for {dst / name}")
    counts = np.bincount(original[original != 0])
    areas = {int(i): int(counts[i]) for i in np.flatnonzero(counts)}
    table = f"metrics_{scale}.csv"
    _check_table(src / table, areas)
    if not remove <= areas.keys():
        raise ValueError(f"Unknown rejection in {src / name}: {remove - areas.keys()}")
    removed_px = sum(areas.pop(i) for i in remove)
    if retained is not None and retained != areas.keys():
        raise ValueError(f"Retained lineage differs from mask IDs in {dst / name}")
    for i in remove:
        original[original == i] = 0
    if not np.array_equal(original, saved):
        raise ValueError(f"Unexpected change in {dst / name}")
    _check_table(dst / table, areas)
    return Counter(
        before=len(areas) + len(remove),
        removed=len(remove),
        after=len(areas),
        removed_px=removed_px,
    )


def _check_field(src, dst, excluded):
    files = {p.name for p in dst.iterdir() if p.name.startswith(("labels_", "metrics_"))}
    if files != EXPECTED:
        raise ValueError(f"Unexpected or missing artifacts in {dst}: {files ^ EXPECTED}")
    name = "lineage_4-2.json"
    objects = json.loads((src / name).read_text())["objects"]
    removed = {"4-2": excluded, "2": set(), "4": set()}
    for i in excluded:
        obj = objects.pop(str(i), None)
        if not obj or [obj["source"], obj["source_id"]] not in obj["members"]:
            raise ValueError(f"Invalid source lineage for label {i} in {src}")
        for factor, member in obj["members"]:
            removed[str(factor)].add(member)
    if json.loads((dst / name).read_text())["objects"] != objects:
        raise ValueError(f"Unmatched retained lineage in {dst}")
    for obj in objects.values():
        if any(member in removed[str(factor)] for factor, member in obj["members"]):
            raise ValueError(f"Rejected member still present in {dst / name}")
    return {
        s: _check_scale(src, dst, s, removed[s], set(map(int, objects)) if s == "4-2" else None)
        for s in SCALES
    }


def verify(before: Path, after: Path, excluded: set[tuple[int, int]], workers=6):
    """Verify every retained pixel, label identity, lineage and exported area in all 498 fields."""
    groups = defaultdict(set)
    for field, label in excluded:
        if not 1 <= field <= 498 or label <= 0:
            raise ValueError(f"Invalid exclusion {(field, label)}")
        groups[field].add(label)
    names = {f"{i:04d}" for i in range(1, 499)}
    if {p.name for p in after.iterdir() if p.is_dir() and p.name.isdigit()} != names:
        raise ValueError(f"Incomplete or unexpected field inventory in {after}")

    def check(name):
        return _check_field(before / name, after / name, groups.get(int(name), set()))

    totals = {s: Counter() for s in SCALES}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for record in pool.map(check, sorted(names)):
            for scale, counts in record.items():
                totals[scale].update(counts)
    return {
        "ok": True,
        "fields": len(names),
        "affected_fields": len(groups),
        "mask_table_pairs": len(names) * len(SCALES),
        "scales": {s: dict(counts) for s, counts in totals.items()},
    }


if __name__ == "__main__":
    from dmd_1x.pipeline.dataset import BASELINE, TESTS, save_json
    from dmd_1x.pipeline.early_filter import ACTIVE
    from dmd_1x.pipeline.expanded_review import excluded, load_review

    report = verify(BASELINE, ACTIVE, excluded(load_review()))
    checks = TESTS / "checks/filtered"
    checks.mkdir(parents=True, exist_ok=True)
    save_json(checks / "pixel_checks.json", report)
    print(json.dumps(report, indent=2))
