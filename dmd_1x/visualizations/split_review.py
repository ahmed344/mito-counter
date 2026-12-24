"""Audit the origin, neighbouring labels and eligibility of each detached piece."""

import argparse
import json
import shutil
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import tifffile
from scipy.ndimage import find_objects

from dmd_1x.pipeline.components import neighbours, split_labels
from dmd_1x.pipeline.dataset import VIEW, read_table, save_json, sha, write_table
from dmd_1x.pipeline.early_filter import ACTIVE
from dmd_1x.pipeline.early_filter import OUTPUT as PARENT


def _paths(mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    paths = []
    for contour in contours:
        pts = cv2.approxPolyDP(contour, 0.65, True).reshape(-1, 2)
        if len(pts) < 3:
            x, y, w, h = cv2.boundingRect(contour)
            paths.append(f"M{x} {y}h{w}v{h}h-{w}Z")
        else:
            paths.append("M" + " ".join(map(str, pts.ravel())) + "Z")
    return paths


def _field(job):
    i, base, current, processed, site, reserved = job
    regular = reserved is not None
    d, src = processed / f"{i:04d}", ACTIVE / f"{i:04d}"
    ledger = json.loads((d / "lineage_4-2.json").read_text())
    if ledger["parent_mask_sha256"] != sha(src / "labels_4-2.tif"):
        raise ValueError(f"Stale split for field {i}")
    families = defaultdict(list)
    decisions = json.loads((d / "component_decisions.json").read_text()) if regular else {}
    if set(map(int, ledger["objects"])) != set(current):
        raise ValueError(f"Retained mask and measurements disagree in field {i}")
    for key, info in (ledger["objects"] | decisions).items():
        child, parent = int(key), info["parent"]
        if info["parts"] == 1:
            # Removing foreground can change a nonowner flag to owner_miss.
            if bool(base[parent]["exclusion"]) != bool(current[child]["exclusion"]):
                raise ValueError(f"Changed eligibility of connected label {i}/{parent}")
        else:
            families[parent].append((info["rank"], child))
    expected = {k for k, r in base.items() if int(r["Connected_parts"]) > 1}
    if set(families) != expected:
        raise ValueError(f"Missing disconnected labels in field {i}")
    if not families:
        return [], []
    original = tifffile.imread(src / "labels_4-2.tif")
    split = tifffile.imread(d / "labels_4-2.tif")
    if regular:
        # Reconstruct the discarded outlines in memory solely for visual review.
        preview, _ = split_labels(original, reserved)
        lut = np.arange(int(preview.max()) + 1, dtype=np.uint16)
        for key, p in decisions.items():
            if p["decision"] == "discard":
                lut[int(key)] = 0
        if not np.array_equal(lut[preview], split):
            raise ValueError(f"Displayed decisions disagree with saved mask in field {i}")
        split = preview
    native = tifffile.imread(src / "native.tif")
    boxes = find_objects(original)
    sources = {}
    for scale in (2, 4):
        labels = tifffile.imread(src / f"labels_{scale}.tif")
        sources[scale] = labels, find_objects(labels)
    rows, records = [], []
    for parent, items in sorted(families.items()):
        row = base[parent]
        obj = ledger["objects"][str(parent)]
        scale, sid = obj["source"], obj["source_id"]
        labels, source_boxes = sources[scale]
        source = (labels[source_boxes[sid - 1]] == sid).astype(np.uint8)
        source_parts = cv2.connectedComponents(source, connectivity=8)[0] - 1
        box = boxes[parent - 1]
        parent_mask = original[box] == parent
        if not np.all(labels[box][parent_mask] == sid):
            raise ValueError(f"Unexpected source pixels in {i}/{parent}")
        area = int(parent_mask.sum())
        lost = int(source.sum()) - area
        if not lost and len(items) != source_parts:
            raise ValueError(f"Unchanged area with different connectivity in {i}/{parent}")
        margin = max(80, int(max(parent_mask.shape) * 0.18))
        crop = tuple(slice(max(0, s.start - margin), s.stop + margin) for s in box)
        image = native[crop]
        name = f"images/{i}-{parent}.jpg"
        if not cv2.imwrite(str(site / name), image, [cv2.IMWRITE_JPEG_QUALITY, 93]):
            raise OSError(name)
        pieces = []
        for rank, child in sorted(items):
            mask = (split[crop] == child).astype(np.uint8)
            touches, enclosed = neighbours(mask, original[crop])
            count = int(mask.sum())
            decision = decisions[str(child)] if regular else {}
            discarded = decision.get("decision") == "discard"
            if discarded == (child in current) or (
                not discarded and count != float(current[child]["Area"])
            ):
                raise ValueError(f"Incorrect component area in {i}/{child}")
            if regular and (
                count != decision["area"]
                or enclosed != decision["enclosed"]
                or touches != decision["touches"]
                or rank != decision["rank"]
            ):
                raise ValueError(f"Inconsistent geometry for {i}/{child}")
            pieces.append(
                {
                    "id": child,
                    "area": count,
                    "reason": "discard" if discarded else current[child]["exclusion"],
                    "touches": touches,
                    "enclosed": enclosed,
                    "paths": _paths(mask),
                    **{
                        k: decision[k]
                        for k in ("solidity", "circularity", "decision", "why")
                        if regular
                    },
                }
            )
        if len(items) != int(row["Connected_parts"]) or sum(p["area"] for p in pieces) != area:
            raise ValueError(f"Component mismatch for {i}/{parent}")
        main = pieces[0]["area"]
        reason = row["exclusion"]
        candidate = False
        if not regular:
            from dmd_1x.tests.comparisons.split_masks import main_candidate

            candidate = main_candidate(reason, lost, pieces)
        origin = "source" if source_parts > 1 else "fusion"
        rows.append(
            {
                "field": i,
                "id": parent,
                "reason": reason,
                "origin": origin,
                "scale": scale,
                "lost": lost,
                "parts": len(items),
                "kept": sum(not p["reason"] for p in pieces),
                "main": main,
                "extra": area - main,
                "fraction": main / area,
                "conservative": candidate,
                "image": name,
                "nm": float(row["nm"]),
                "width": image.shape[1],
                "height": image.shape[0],
                "contours": pieces,
            }
        )
        for rank, piece in enumerate(pieces, 1):
            child = current.get(piece["id"], {})
            records.append(
                {
                    "field_id": i,
                    "parent": parent,
                    "parent_exclusion": reason,
                    "source_scale": scale,
                    "source_id": sid,
                    "source_parts": source_parts,
                    "parent_pixels_lost": lost,
                    "child": piece["id"],
                    "rank": rank,
                    "area_px": piece["area"],
                    "share": piece["area"] / area,
                    "major_px": child.get("Major_axis_length"),
                    "minor_px": child.get("Minor_axis_length"),
                    "x_px": child.get("x_px"),
                    "y_px": child.get("y_px"),
                    "owner": child.get("owner"),
                    "touches_other": piece["touches"],
                    "enclosed_by": piece["enclosed"] or "",
                    "exclusion": piece["reason"],
                    **(
                        {k: piece[k] for k in ("solidity", "circularity", "decision", "why")}
                        if regular
                        else {"main_candidate": candidate and rank == 1}
                    ),
                }
            )
    return rows, records


def _grouped(path):
    fields = defaultdict(dict)
    for r in read_table(path / "measurements.csv"):
        fields[int(r["field_id"])][int(r["Id"])] = r
    return fields


def run(regular=True):
    cv2.setNumThreads(1)
    if regular:
        from dmd_1x.pipeline import cleanup, expanded_review

        processed, output = cleanup.PROCESSED, cleanup.OUTPUT
        site = VIEW / "components"
        removed = expanded_review.load_review()["fields"]
    else:
        from dmd_1x.tests.comparisons import split_masks

        processed, output = split_masks.PROCESSED, split_masks.OUTPUT
        site = VIEW / "comparisons/split/4-2"
    (site / "images").mkdir(exist_ok=True, parents=True)
    before, after = _grouped(PARENT), _grouped(output)
    if set(before) != set(after) or len(before) != 498:
        raise ValueError("Incomplete fields for component review")
    jobs = [
        (
            i,
            before[i],
            after[i],
            processed,
            site,
            removed.get(str(i), {}).get("ids", []) if regular else None,
        )
        for i in sorted(before)
    ]
    rows, components = [], []
    with ThreadPoolExecutor(6) as pool:
        for field_rows, field_components in pool.map(_field, jobs):
            rows.extend(field_rows)
            components.extend(field_components)
    only = [r for r in rows if r["reason"] == "disconnected"]
    baseline = sum(not r["exclusion"] for group in before.values() for r in group.values())
    split = sum(not r["exclusion"] for group in after.values() for r in group.values())
    if baseline + sum(r["kept"] for r in rows) != split:
        raise ValueError("Counts disagree with split measurements")
    summary = {
        "total": len(rows),
        "only": len(only),
        "source": sum(r["origin"] == "source" for r in rows),
        "fusion": sum(r["origin"] == "fusion" for r in rows),
        "dominant": sum(r["fraction"] >= 0.99 for r in only),
        "baseline": baseline,
        "split": split,
        "conservative": baseline + sum(r["conservative"] for r in rows),
        "only_source": sum(r["origin"] == "source" for r in only),
        "only_fusion": sum(r["origin"] == "fusion" for r in only),
    }
    if regular:
        rule = json.loads((output / "diagnostics.json").read_text())["regular"]
        if (
            split != rule["eligible"]
            or baseline != rule["baseline"]
            or sum(p["decision"] == "discard" for p in components) != rule["discarded"]
            or sum(p["decision"] == "split" and not p["exclusion"] for p in components)
            != rule["extraAdded"]
        ):
            raise ValueError("Display totals disagree with measured 20% run")
        summary.pop("conservative")
        summary["regular"] = rule
    write_table(site / "components.csv", components)
    save_json(site / "split_summary.json", summary)
    payload = json.dumps({"summary": summary, "rows": rows}, separators=(",", ":"), allow_nan=False)
    (site / "data.js").write_text(f"window.SPLIT={payload};\n", encoding="utf-8")
    shutil.copyfile(Path(__file__).with_suffix(".html"), site / "index.html")
    print(summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--comparison", action="store_true", help="Inspect the split-all comparison"
    )
    run(regular=not parser.parse_args().comparison)
