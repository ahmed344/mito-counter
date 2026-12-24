"""Audit the study's union rule and retain label identities through fusion."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import tifffile
from scipy.ndimage import find_objects

import mitonet_infenence as net

from .dataset import (
    BENCH,
    CONFIGS,
    TESTS,
    baseline_folder,
    inventory,
    pilot,
    raw_plane,
    save_json,
    sha,
    write_table,
)
from .segment import source_file, write_tif


def combine(maps, factors):
    """Same linking, selection, and painting as fuse_label_maps, with source IDs."""
    factors = sorted(factors)
    labels = [maps[f] for f in factors]
    params = net.resolve_fusion_params({})
    areas = [np.bincount(a.ravel()) for a in labels]
    if len(labels) == 1:
        return (
            labels[0],
            {
                int(i): {
                    "source": factors[0],
                    "source_id": int(i),
                    "votes": factors,
                    "members": [[factors[0], int(i)]],
                }
                for i in np.flatnonzero(areas[0])
                if i
            },
            [],
        )
    groups = net.group_instances_across_scales(
        labels,
        areas,
        iou_threshold=params["iou_threshold"],
        containment_threshold=params["containment_threshold"],
    )
    # The study keeps one representative per group, prioritising the finest
    # scale with one sufficiently complete component. Keep the entire lineage.
    chosen = []
    for group in groups:
        s, i = net.select_group_representative(
            group, areas, min_coverage_ratio=params["min_coverage_ratio"]
        )
        votes = sorted({factors[j] for j, _ in group})
        if len(votes) < params["min_votes"]:
            continue
        lineage = {
            "source": factors[s],
            "source_id": int(i),
            "votes": votes,
            "members": [[factors[j], int(k)] for j, k in group],
        }
        chosen.append((int(areas[s][i]), lineage))
    chosen.sort(reverse=True, key=lambda item: item[0])
    if len(chosen) >= 65536:
        raise ValueError("Too many profiles for uint16")
    boxes = {f: find_objects(maps[f]) for f in factors}
    out = np.zeros_like(labels[0], dtype=np.uint16)
    for k, (_, obj) in enumerate(chosen, 1):
        f, i = obj["source"], obj["source_id"]
        sl = boxes[f][i - 1]
        out[sl][maps[f][sl] == i] = k
    counts = np.bincount(out.ravel(), minlength=len(chosen) + 1)
    keep = np.flatnonzero(counts[1:]) + 1
    discarded = [chosen[i][1] for i in np.flatnonzero(counts[1:] == 0)]
    keys = {n: chosen[i - 1][1] for n, i in enumerate(keep, 1)}
    if discarded:
        lut = np.zeros(len(counts), np.uint16)
        lut[keep] = np.arange(1, len(keep) + 1)
        out = lut[out]
    return out, keys, discarded


def metrics(path, labels):
    tmp = path.with_suffix(".tmp")
    net.write_metrics_csv(tmp, net.compute_instance_metrics(labels))
    tmp.replace(path)


def process(row, configs):
    if list(configs) == ["4-2"]:
        raise ValueError("Full 4-2 fusion must run in memory at segmentation")
    d = baseline_folder(row)
    factors = sorted({f for cfg in configs for f in CONFIGS[cfg]})
    paths = {f: source_file(d, f) for f in factors}
    maps = {f: tifffile.imread(p) for f, p in paths.items()}
    for f, labels in maps.items():
        dest = d / f"metrics_{f}.csv"
        if not dest.exists():
            metrics(dest, labels)
    for cfg in configs:
        dest = d / f"labels_{cfg}.tif"
        log = d / f"lineage_{cfg}.json"
        signature = {
            "inputs": {str(f): sha(paths[f]) for f in CONFIGS[cfg]},
            "fusion": net.resolve_fusion_params({}),
            "version": 1,
        }
        if (
            log.exists()
            and dest.exists()
            and (d / f"metrics_{cfg}.csv").exists()
            and json.loads(log.read_text())["signature"] == signature
        ):
            continue
        mask, info, discarded = combine(maps, CONFIGS[cfg])
        if cfg != "4":
            write_tif(dest, mask)
            metrics(d / f"metrics_{cfg}.csv", mask)
        save_json(log, {"signature": signature, "objects": info, "overwritten": discarded})
    return row["id"]


def mask_field(row, processed=None):
    from .coverage import tissue_qc
    from .tissue_review import reviewed_mask

    d = baseline_folder(row) if processed is None else processed / f"{int(row['id']):04d}"
    tissue, info = tissue_qc(raw_plane(row))
    if (row["compartment"] == "SS") != bool(info["margin_components"]):
        info["flags"].append("check_boundary")
        info["needs_review"] = True
    tissue, info = reviewed_mask(d, row, tissue, info)
    if not cv2.imwrite(str(d / "tissue.png"), tissue.astype(np.uint8) * 255):
        raise OSError(d)
    if info.get("reviewed"):
        info["tissue_sha256"] = sha(d / "tissue.png")
    save_json(d / "tissue.json", info)
    # All rows need the same header when automatic and reviewed masks coexist.
    keys = (
        "margin_components",
        "excluded_fraction",
        "rejected_border_fraction",
        "retained_pale_fraction",
        "needs_review",
        "flags",
        "reviewed",
        "reviewer",
        "reason",
        "dm3_sha256",
        "mask_sha256",
        "metadata_sha256",
        "tissue_sha256",
    )
    return dict(field_id=row["id"], **{k: info.get(k) for k in keys})


def run(candidate=None, workers=4):
    from . import early_filter

    cv2.setNumThreads(1)
    fields, _ = inventory()
    rows = fields if candidate else pilot(fields)
    configs = [candidate] if candidate else list(CONFIGS)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        filtered = candidate == early_filter.CONFIG
        if filtered:
            early_filter.load_review()

            def checked_mask(row):
                d = early_filter.ACTIVE / f"{int(row['id']):04d}"
                if not early_filter.complete(d, row):
                    raise ValueError(f"Missing or stale filtered segmentation for {d}")
                return mask_field(row, early_filter.ACTIVE)

            qc = list(pool.map(checked_mask, rows))
            qc_dir = early_filter.OUTPUT
        else:
            qc = list(pool.map(mask_field, rows))
            qc_dir = TESTS / "measurements" / candidate if candidate else BENCH
        qc_dir.mkdir(exist_ok=True, parents=True)
        write_table(qc_dir / "tissue_qc.csv", qc)
        print(f"Checked {len(qc)} fibre masks", flush=True)
        if filtered:
            return  # Early filtering already produced the final fused labels and metrics.
        for i, k in enumerate(pool.map(lambda row: process(row, configs), rows), 1):
            print(f"{i}/{len(rows)} fusion and measurements for {k}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--full", choices=CONFIGS)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    run(a.full, a.workers)
