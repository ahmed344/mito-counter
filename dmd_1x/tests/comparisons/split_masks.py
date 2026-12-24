"""Compare alternative splitting rules without changing the filtered masks."""

import argparse
import json
import shutil
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import cv2
import tifffile

from dmd_1x.pipeline import analysis, early_filter, expanded_review, validate_full
from dmd_1x.pipeline.components import split_labels, verify_split
from dmd_1x.pipeline.dataset import (
    RESULTS,
    TESTS,
    inventory,
    read_table,
    save_json,
    sha,
)

CONFIG = early_filter.CONFIG
PARENT = early_filter.OUTPUT
OUTPUT = TESTS / "measurements/4-2-split"
PROCESSED = TESTS / "processed/split"


def main_candidate(reason, lost, pieces):
    """Illustrative 99% rule. Only the main component may pass, with no fusion loss."""
    return (
        reason == "disconnected"
        and lost == 0
        and pieces[0]["area"] * 100 >= 99 * sum(p["area"] for p in pieces)
        and not pieces[0]["reason"]
        and all(p["reason"] for p in pieces[1:])
    )


def _candidates():
    """Select from the full split run using measured pieces and original source areas."""
    base = {(r["field_id"], r["Id"]): r for r in read_table(PARENT / "measurements.csv")}
    split = defaultdict(dict)
    for r in read_table(OUTPUT / "measurements.csv"):
        split[r["field_id"]][r["Id"]] = r
    selected = defaultdict(set)
    for i, children in split.items():
        name = f"{int(i):04d}"
        src = early_filter.ACTIVE / name
        ledger = json.loads((PROCESSED / name / "lineage_4-2.json").read_text())
        if ledger["parent_mask_sha256"] != sha(src / "labels_4-2.tif") or ledger[
            "parent_tissue_sha256"
        ] != sha(src / "tissue.png"):
            raise ValueError(f"Stale full split for {name}")
        sources = {
            (s, int(r["Id"])): int(float(r["Area"]))
            for s in (2, 4)
            for r in read_table(src / f"metrics_{s}.csv")
        }
        families = defaultdict(list)
        for key, obj in ledger["objects"].items():
            if obj["parts"] > 1:
                families[str(obj["parent"])].append((obj["rank"], key))
        for parent, items in families.items():
            first = ledger["objects"][parent]
            row = base[i, parent]
            lost = sources[first["source"], first["source_id"]] - int(float(row["Area"]))
            pieces = [
                {"area": int(float(children[k]["Area"])), "reason": children[k]["exclusion"]}
                for _, k in sorted(items)
            ]
            if main_candidate(row["exclusion"], lost, pieces):
                selected[i].add(int(parent))
    return selected


def _process(args):
    from dmd_1x.pipeline.fusion import metrics
    from dmd_1x.pipeline.segment import write_tif

    field, reserved, processed, selected = args
    name = f"{int(field['id']):04d}"
    src, dst = early_filter.ACTIVE / name, processed / name
    if not early_filter.complete(src, field):
        raise ValueError(f"Stale filtered output in {src}")
    original = tifffile.imread(src / "labels_4-2.tif")
    lineage = json.loads((src / "lineage_4-2.json").read_text())["objects"]
    split, pieces = split_labels(original, reserved, selected)
    if {str(p["parent"]) for p in pieces.values()} != lineage.keys():
        raise ValueError(f"Unmatched parents in {src}")
    # Votes refer to the parent. They are never used as evidence for a new piece.
    objects = {i: {**lineage[str(p["parent"])], **p} for i, p in pieces.items()}
    dst.mkdir(parents=True, exist_ok=True)
    write_tif(dst / "labels_4-2.tif", split)
    verify_split(original, tifffile.imread(dst / "labels_4-2.tif"), pieces, reserved)
    metrics(dst / "metrics_4-2.csv", split)
    shutil.copyfile(src / "tissue.png", dst / "tissue.png")
    save_json(
        dst / "lineage_4-2.json",
        {
            "parent_mask_sha256": sha(src / "labels_4-2.tif"),
            "parent_tissue_sha256": sha(src / "tissue.png"),
            "review": expanded_review.PACK_SHA,
            "votes_apply_to": "parent",
            "objects": objects,
        },
    )
    return len(objects)


def run(conservative=False):
    fields, pairs = inventory()
    review = expanded_review.load_review()
    original = json.loads((PARENT / "diagnostics.json").read_text())
    if original["early_filter"]["sha256"] != expanded_review.PACK_SHA:
        raise ValueError("Split requires the approved filtered cohort")
    processed = PROCESSED.with_name("main") if conservative else PROCESSED
    output = OUTPUT.with_name("4-2-main") if conservative else OUTPUT
    selected = _candidates() if conservative else None
    jobs = [
        (
            f,
            review["fields"].get(f["id"], {}).get("ids", []),
            processed,
            selected[f["id"]] if conservative else None,
        )
        for f in fields
    ]
    with ProcessPoolExecutor(8, initializer=cv2.setNumThreads, initargs=(1,)) as pool:
        for n, _ in enumerate(pool.map(_process, jobs), 1):
            if n % 50 == 0 or n == len(fields):
                print(f"Split and verified {n}/{len(fields)} fields", flush=True)
    diag = analysis.analyze(fields, pairs, processed, output, CONFIG)
    diag["early_filter"] = original["early_filter"]
    scope = "all" if not conservative else "only selected"
    diag["methods"]["split"] = (
        f"Exploratory only. Split {scope} filtered fused IDs into 8-connected pieces before "
        "measurement. Scale votes describe the parent. New profiles were not screened "
        "for muscle false positives. See per-field lineage for parent ID and area rank."
    )
    if conservative:
        diag["methods"]["selection"] = (
            "Disconnection was the only exclusion, no source pixels lost to fusion, "
            "largest piece has at least 99% of pixels and is the only eligible piece."
        )
    save_json(output / "diagnostics.json", diag)
    check = validate_full.validate(RESULTS, CONFIG, folder=output)
    rejected = expanded_review.excluded(review)
    raw = read_table(output / "measurements.csv")
    if any(
        (not conservative and int(r["Connected_parts"]) != 1)
        or (int(r["field_id"]), int(r["Id"])) in rejected
        for r in raw
    ):
        raise ValueError("A disconnected or rejected label survived splitting")
    if conservative:

        def eligible(rows):
            return {(r["field_id"], int(r["Id"])) for r in rows if not r["exclusion"]}

        added = {(i, k) for i in selected for k in selected[i]}
        if eligible(raw) != eligible(read_table(PARENT / "measurements.csv")) | added:
            raise ValueError("Main-only run changed eligibility beyond selected profiles")
        check["main_candidates"] = len(added)

    def areas(path):
        return {
            (r["field_id"], r["view"]): (r["owned_tissue_px"], r["owned_mito_px"])
            for r in read_table(path / "fields.csv")
        }

    if areas(output) != areas(PARENT):
        raise ValueError("Tissue or mitochondrial area changed")
    check.update(filtered_foreground_preserved=True, excluded_ids_absent=len(rejected))
    save_json(output / "validation.json", check)
    print(diag["primary_profiles"], "eligible after splitting", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--conservative", action="store_true", help="Requires the full split run")
    run(parser.parse_args().conservative)
