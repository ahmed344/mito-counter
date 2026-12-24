"""Clean the fused repeat masks before saving or measuring the new instances."""

import json
import shutil
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import tifffile
from scipy.ndimage import find_objects
from skimage.measure import regionprops

from . import analysis, early_filter, expanded_review, validate_full
from .components import neighbours, split_labels, verify_split
from .dataset import (
    FIELDS,
    MEASUREMENTS,
    RESULTS,
    inventory,
    read_table,
    save_json,
    sha,
)
from .fragment_qc import audit_fragments

CONFIG = early_filter.CONFIG
PARENT = early_filter.OUTPUT
PROCESSED = FIELDS
OUTPUT = MEASUREMENTS
SOLIDITY = 0.95
CIRCULARITY = 0.55


def rejection(area, total, solidity, circularity, enclosed):
    """Test one extra against its entire original parent, before removing any pixels."""
    if 5 * area <= total:
        return "≤20%"
    reasons = []
    if solidity < SOLIDITY:
        reasons.append("low solidity")
    if circularity < CIRCULARITY:
        reasons.append("low circularity")
    if enclosed:
        reasons.append("enclosed")
    return ", ".join(reasons)


def regularize(original, reserved=()):
    """Preserve the largest ID and leave removed pixels as background."""
    split, pieces = split_labels(original, reserved)
    verify_split(original, split, pieces, reserved)
    totals = np.bincount(original.ravel())
    boxes = find_objects(split)
    keep = np.arange(len(boxes) + 1, dtype=np.uint16)
    decisions = {}
    for prop in regionprops(split):
        i = int(prop.label)
        obj = pieces[i]
        if obj["parts"] == 1:
            continue
        # Include the 8-neighbour rim, clipping only at the native frame boundary.
        box = tuple(slice(max(0, s.start - 1), s.stop + 1) for s in boxes[i - 1])
        mask = (split[box] == i).astype(np.uint8)
        touches, enclosed = neighbours(mask, original[box])
        area = obj["area"]
        total = int(totals[obj["parent"]])
        perimeter = float(prop.perimeter)
        circularity = 4 * np.pi * area / perimeter**2 if perimeter else 0.0
        solidity = float(prop.solidity)
        main = obj["rank"] == 1
        why = "" if main else rejection(area, total, solidity, circularity, enclosed)
        if why:
            keep[i] = 0
        decisions[i] = {
            **obj,
            "parent_area": total,
            "solidity": solidity,
            "circularity": circularity,
            "enclosed": enclosed,
            "touches": touches,
            "decision": "discard" if why else "main" if main else "split",
            "why": why,
        }
    clean = keep[split]
    return clean, {k: v for k, v in pieces.items() if keep[k]}, decisions


def _process(job):
    from .fusion import metrics
    from .segment import write_tif

    field, reserved = job
    name = f"{int(field['id']):04d}"
    src, dest = early_filter.ACTIVE / name, PROCESSED / name
    if not early_filter.complete(src, field):
        raise ValueError(f"Stale filtered segmentation for {src}")
    original = tifffile.imread(src / "labels_4-2.tif")
    parents = json.loads((src / "lineage_4-2.json").read_text())["objects"]
    clean, pieces, decisions = regularize(original, reserved)
    if {str(p["parent"]) for p in pieces.values()} != parents.keys():
        raise ValueError(f"Missing original label in {name}")
    objects = {i: {**parents[str(p["parent"])], **p} for i, p in pieces.items()}
    dest.mkdir(exist_ok=True, parents=True)
    path = dest / "labels_4-2.tif"
    write_tif(path, clean)
    saved = tifffile.imread(path)
    if not np.array_equal(saved, clean):
        raise ValueError(f"Incorrect saved mask in {name}")
    removed = (original != 0) & (saved == 0)
    dropped = [p for p in decisions.values() if p["decision"] == "discard"]
    if int(removed.sum()) != sum(p["area"] for p in dropped):
        raise ValueError(f"Incorrect discarded area in {name}")
    reference = original.copy()
    reference[removed] = 0
    verify_split(reference, saved, pieces, reserved)
    metrics(dest / "metrics_4-2.csv", saved)
    for filename in ("tissue.png", "tissue.json", "input.json"):
        shutil.copyfile(src / filename, dest / filename)
    save_json(
        dest / "lineage_4-2.json",
        {
            "parent_mask_sha256": sha(src / "labels_4-2.tif"),
            "parent_tissue_sha256": sha(src / "tissue.png"),
            "mask_sha256": sha(path),
            "review": expanded_review.PACK_SHA,
            "votes_apply_to": "parent",
            "objects": objects,
        },
    )
    save_json(dest / "component_decisions.json", decisions)
    return Counter(
        discarded=len(dropped),
        removed_px=int(removed.sum()),
        extraSaved=sum(p["decision"] == "split" for p in decisions.values()),
        exact20=sum(
            p["rank"] > 1 and 5 * p["area"] == p["parent_area"] for p in decisions.values()
        ),
        source_px=int(np.count_nonzero(original)),
        saved_px=int(np.count_nonzero(saved)),
    )


def _verify(review, stats, diag):
    def key(r):
        return int(r["field_id"]), int(r["Id"])

    raw = read_table(OUTPUT / "measurements.csv")
    old = read_table(PARENT / "measurements.csv")
    original = {key(r) for r in old}
    baseline = {key(r) for r in old if not r["exclusion"]}
    retained = {key(r) for r in raw if not r["exclusion"]}
    saved = {key(r) for r in raw}
    rejected = expanded_review.excluded(review)
    if (
        not original <= saved
        or not baseline <= retained
        or rejected & saved
        or len(saved - original) != stats["extraSaved"]
        or any(int(r["Connected_parts"]) != 1 for r in raw)
    ):
        raise ValueError("Invalid main, secondary or previously rejected IDs")
    if stats["source_px"] - stats["saved_px"] != stats["removed_px"]:
        raise ValueError("Incorrect foreground loss")
    previous = {(r["field_id"], r["view"]): r for r in read_table(PARENT / "fields.csv")}
    for r in read_table(OUTPUT / "fields.csv"):
        before = previous.pop((r["field_id"], r["view"]))
        if r["owned_tissue_px"] != before["owned_tissue_px"] or int(r["owned_mito_px"]) > int(
            before["owned_mito_px"]
        ):
            raise ValueError("Tissue changed or mitochondrial foreground increased")
    if previous:
        raise ValueError("Missing field views")
    stats.update(
        eligible=len(retained),
        mainAdded=len((retained - baseline) & original),
        extraAdded=len(retained - original),
        baseline=len(baseline),
    )
    diag["regular"] = {
        **stats,
        "solidity": SOLIDITY,
        "circularity": CIRCULARITY,
        "excludeEnclosed": True,
        "restrictMain": False,
    }
    diag["methods"]["regular"] = (
        "Keep the largest 8-connected piece. Keep an individual extra only above 20% "
        f"of its original filtered label, with solidity ≥{SOLIDITY} and circularity "
        f"≥{CIRCULARITY}, excluding pieces surrounded by one other ID. Remove rejected "
        "pixels before measuring. Recheck all retained pieces for ordinary eligibility. "
        "Votes describe parents. Newly eligible pieces lack false-positive review."
    )
    save_json(OUTPUT / "diagnostics.json", diag)
    check = validate_full.validate(RESULTS, CONFIG, folder=OUTPUT)
    check.update(regular=diag["regular"], excluded_ids_absent=len(rejected))
    save_json(OUTPUT / "validation.json", check)
    print(diag["regular"], flush=True)


def run():
    fields, pairs = inventory()
    review = expanded_review.load_review()
    selection = json.loads((PARENT / "selection.json").read_text())
    if selection["early_filter"]["sha256"] != expanded_review.PACK_SHA:
        raise ValueError("Wrong baseline false-positive review")
    jobs = [(f, review["fields"].get(f["id"], {}).get("ids", [])) for f in fields]
    stats = Counter()
    with ProcessPoolExecutor(8, initializer=cv2.setNumThreads, initargs=(1,)) as pool:
        for n, counts in enumerate(pool.map(_process, jobs), 1):
            stats.update(counts)
            if n % 50 == 0 or n == len(jobs):
                print(f"Cleaned and verified {n}/{len(jobs)} fields", flush=True)
    diag = analysis.analyze(fields, pairs, PROCESSED, OUTPUT, CONFIG)
    diag["early_filter"] = selection["early_filter"]
    _verify(review, stats, diag)
    save_json(OUTPUT / "selection.json", {**selection, "regular": diag["regular"]})
    shutil.copyfile(PARENT / "tissue_qc.csv", OUTPUT / "tissue_qc.csv")
    audit_fragments(PROCESSED, OUTPUT, CONFIG)


if __name__ == "__main__":
    run()
