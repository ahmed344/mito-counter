"""Fuse in RAM, apply the expanded review, then publish only surviving instances."""

import json
import shutil
import tempfile
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import tifffile

from .dataset import (
    CONFIGS,
    FILTERED,
    FILTERED_TABLES,
    SIZE,
    baseline_folder,
    save_json,
    sha,
)
from .expanded_review import PACK_SHA, load_review, reviewed_inputs, signature

CONFIG = "4-2"
SCALES = CONFIGS[CONFIG]
OUTPUT = FILTERED_TABLES
ACTIVE = FILTERED
ARTIFACTS = tuple(
    f"{prefix}_{scale}.{ext}"
    for scale in (*SCALES, CONFIG)
    for prefix, ext in [("labels", "tif"), ("metrics", "csv")]
) + ("lineage_4-2.json",)


def filter_labels(maps, fused, objects, review):
    """Validate identities before mutating any map. Preserve other pixels and IDs."""
    if not review:
        return
    remove = set(review["ids"])
    if (
        not remove
        or 0 in remove
        or not remove.issubset(objects)
        or signature(maps, fused, objects, remove) != review["signature"]
    ):
        raise ValueError("Segmentation differs from the reviewed outlines. No masks written.")
    rejected = {tuple(member) for i in remove for member in objects[i]["members"]}
    if any(
        tuple(m) in rejected
        for i, obj in objects.items()
        if i not in remove
        for m in obj["members"]
    ):
        raise ValueError("A source label belongs to both a retained and a rejected profile")
    for s, i in rejected:
        maps[s][maps[s] == i] = 0
    for i in remove:
        fused[fused == i] = 0
        del objects[i]


def cache_key(row):
    return {"version": 1, "review": PACK_SHA, "dm3": row["sha256"], "config": CONFIG}


def complete(d, row):
    path = d / "screened.json"
    if not path.is_file():
        return False
    saved = json.loads(path.read_text())
    return (
        saved["key"] == cache_key(row)
        and all((d / k).is_file() and saved["files"].get(k) == sha(d / k) for k in ARTIFACTS)
        and all(
            (d / k).is_file() and saved["files"].get(k) == sha(d / k)
            for k in ("native.tif", "corrected.tif", "input.json")
        )
    )


def publish(d, row, maps, review):
    """Every mask writer and metric function receives already-filtered labels."""
    from . import fusion, segment

    if set(maps) != set(SCALES) or any(
        a.shape != (SIZE, SIZE) or a.dtype != np.uint16 for a in maps.values()
    ):
        raise ValueError("Expected native uint16 2× and 4× masks")
    fused, objects, discarded = fusion.combine(maps, SCALES)
    filter_labels(maps, fused, objects, review)
    # Never re-fuse cleaned maps. Doing so could fill occluded regions or renumber IDs.
    with tempfile.TemporaryDirectory(dir=d, prefix=".screened-") as name:
        stage = Path(name)
        for scale, labels in [*maps.items(), (CONFIG, fused)]:
            segment.write_tif(stage / f"labels_{scale}.tif", labels)
            fusion.metrics(stage / f"metrics_{scale}.csv", labels)
        save_json(
            stage / "lineage_4-2.json",
            {"signature": cache_key(row), "objects": objects, "overwritten": discarded},
        )
        files = {a: sha(stage / a) for a in ARTIFACTS}
        for a in ("native.tif", "corrected.tif", "input.json"):
            files[a] = sha(d / a)
        save_json(stage / "screened.json", {"key": cache_key(row), "files": files})
        for a in (*ARTIFACTS, "screened.json"):
            (stage / a).replace(d / a)
    return row["id"]


def prepare_field(row, *, from_cache=False):
    """Only copy source image derivatives. Never stage unfiltered instance files."""
    from .segment import prepare

    d = ACTIVE / f"{int(row['id']):04d}"
    if from_cache and not d.exists():
        src = baseline_folder(row)
        if json.loads((src / "input.json").read_text())["sha256"] != row["sha256"]:
            raise ValueError(f"Wrong cached image at {src}")
        with tempfile.TemporaryDirectory(dir=ACTIVE, prefix=".image-") as tmp:
            stage = Path(tmp) / "input"
            stage.mkdir()
            for a in ("input.json", "native.tif", "corrected.tif", "preprocessing.json"):
                if (src / a).is_file():
                    shutil.copyfile(src / a, stage / a)
            for path in src.glob("reviewed_tissue.*"):
                shutil.copyfile(path, stage / path.name)
            stage.rename(d)
    return prepare(row, destination=d)


def run(rows, infer, *, from_cache=False):
    """Serial GPU work with bounded background fusion, filtering and measurement."""
    review = load_review()
    inputs = reviewed_inputs() if from_cache else None
    ACTIVE.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)

    def process(row, d, maps):
        if maps is None:
            paths = {s: baseline_folder(row) / f"labels_{s}.tif" for s in SCALES}
            expected = inputs[str(row["id"])]
            for path in [*paths.values(), d / "corrected.tif"]:
                if sha(path) != expected[path.name]:
                    raise ValueError(f"Changed input for reviewed segmentation: {path}")
            maps = {s: tifffile.imread(path) for s, path in paths.items()}
        return publish(d, row, maps, review["fields"].get(str(row["id"])))

    pending = deque()
    with ThreadPoolExecutor(6) as pool:
        for i, row in enumerate(rows, 1):
            d = prepare_field(row, from_cache=from_cache)
            if complete(d, row):
                continue
            if len(pending) >= 8:
                pending.popleft().result()
            maps = None
            if not from_cache:
                image = tifffile.imread(d / "corrected.tif")
                maps = {s: infer(image, s) for s in SCALES}
            pending.append(pool.submit(process, row, d, maps))
            if i % 20 == 0 or i == len(rows):
                print(f"Submitted {i}/{len(rows)} fields for early filtering", flush=True)
        for job in pending:
            job.result()
    print(f"Filtered masks and per-image measurements ready for {len(rows)} fields", flush=True)
