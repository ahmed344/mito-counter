"""Mask-level comparisons for blinded review. These are pre-cleaning detections."""

import hashlib
import json
import random
import shutil
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

import cv2 as cv
import numpy as np
import tifffile
from scipy.ndimage import find_objects

from dmd_1x.pipeline.coverage import coverage, geometry
from dmd_1x.pipeline.dataset import (
    BENCH,
    CONFIGS,
    INPUTS,
    PROJECT,
    SEED,
    SIZE,
    VIEW,
    baseline_folder,
    inventory,
    pilot,
    read_table,
    save_json,
    sha,
    snapshot,
    write_table,
)

REPORT = VIEW / "pilot"
KINDS = ("added", "lost", "split", "merge", "complex", "changed", "agreement")
CUTOFF_IOU = 0.10
CONTAINMENT = 0.50
AGREEMENT = 0.80


def overlaps(a, b):
    """Sparse table of (left ID, right ID, intersection, IoU, containment)."""
    inter = (a > 0) & (b > 0)
    if not inter.any():
        return []
    aa = np.bincount(a.ravel())
    bb = np.bincount(b.ravel())
    stride = len(bb)
    ids, nums = np.unique(a[inter].astype(np.int64) * stride + b[inter], return_counts=True)
    links = []
    for val, n in zip(ids.tolist(), nums.tolist()):
        i, j = divmod(val, stride)
        links.append((i, j, n, n / int(aa[i] + bb[j] - n), n / int(min(aa[i], bb[j]))))
    return links


def polygons(a, offset=(0, 0), tol=1.1):
    contours, _ = cv.findContours(
        np.asarray(a, dtype="uint8"), cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE, offset=offset
    )
    paths = []
    for v in contours:
        p = cv.approxPolyDP(v, tol, True).reshape(-1, 2)
        if len(p) < 3:
            x, y, w, h = cv.boundingRect(v)
            paths.append([x, y, x + w, y, x + w, y + h, x, y + h])
        else:
            paths.append(p.ravel().tolist())
    return paths


def objects(d, config, mask, nm):
    origins = json.loads((d / f"lineage_{config}.json").read_text())["objects"]
    rows = {int(r["Id"]): r for r in read_table(d / f"metrics_{config}.csv")}
    boxes = find_objects(mask)
    out = {}
    if set(rows) != set(map(int, origins)) or len(rows) != sum(b is not None for b in boxes):
        raise ValueError(f"Incomplete segmentation outputs for {d} / {config}")
    for i, r in rows.items():
        y, x = boxes[i - 1]
        local = mask[y, x] == i
        n = int(local.sum())
        if n != float(r["Area"]):
            raise ValueError("Mask area differs from source table")
        cx, cy = map(float, r["Centroid"].strip("()").split(","))
        src = origins[str(i)]
        out[i] = {
            "id": i,
            "x": cx,
            "y": cy,
            "area": round(n * (nm / 1000) ** 2, 7),
            "source": src["source"],
            "votes": src["votes"],
            "paths": polygons(local, (x.start, y.start)),
            "bbox": [x.start, y.start, x.stop, y.stop],
        }
    return out


def events(a, b, left, right):
    """Bipartite mask graph. Split/merge are geometric flags for review."""
    neighbours = {(side, i): set() for side, ids in enumerate((left, right)) for i in ids}
    ious = {}
    for i, j, n, iou, contained in overlaps(a, b):
        if iou >= CUTOFF_IOU or contained >= CONTAINMENT:
            neighbours[0, i].add((1, j))
            neighbours[1, j].add((0, i))
            ious[i, j] = iou
    seen = set()
    out = []
    for node in neighbours:
        if node in seen:
            continue
        stack = [node]
        ids = [[], []]
        while stack:
            key = stack.pop()
            if key in seen:
                continue
            seen.add(key)
            ids[key[0]].append(key[1])
            stack.extend(neighbours[key] - seen)
        l, r = map(sorted, ids)
        iou = None
        if not l:
            kind = "added"
        elif not r:
            kind = "lost"
        elif len(l) == len(r) == 1:
            iou = ious[l[0], r[0]]
            kind = "agreement" if iou >= AGREEMENT else "changed"
        elif len(l) == 1:
            kind = "split"
        elif len(r) == 1:
            kind = "merge"
        else:
            kind = "complex"
        boxes = [left[k]["bbox"] for k in l] + [right[k]["bbox"] for k in r]
        x0, y0, x1, y1 = zip(*boxes)
        x, y = (min(x0) + max(x1)) / 2, (min(y0) + max(y1)) / 2
        span = min(SIZE, max(800, round(max(max(x1) - min(x0), max(y1) - min(y0)) * 2)))
        out.append(
            {
                "kind": kind,
                "base": l,
                "test": r,
                "x": x,
                "y": y,
                "span": span,
                "iou": None if iou is None else round(iou, 5),
            }
        )
    return out


def counts(objects, changes):
    kinds = Counter(e["kind"] for e in changes)
    return dict(
        count=len(objects),
        single=sum(len(o["votes"]) == 1 for o in objects.values()),
        **{k: kinds[k] for k in KINDS},
    )


def compact(obj):
    return json.dumps(obj, separators=(",", ":"), allow_nan=False)


def field_review(row, code, geom):
    d = baseline_folder(row)
    i = int(row["id"])
    tissue = cv.imread(str(d / "tissue.png"), cv.IMREAD_GRAYSCALE)
    own, mixed = coverage(i, geom, (SIZE, SIZE))
    if tissue is None or tissue.shape != own.shape:
        raise ValueError(d)
    img = tifffile.imread(d / "native.tif")
    if not cv.imwrite(str(REPORT / "images" / f"{code}.jpg"), img, [cv.IMWRITE_JPEG_QUALITY, 94]):
        raise OSError("Preview encoding failed")
    layers = {
        "tissue": polygons(tissue, tol=2),
        "owned": polygons(own),
        "mixed": polygons(mixed),
        "labels": {},
        "events": {},
    }
    stats = {}
    baseline = tifffile.imread(d / "labels_4.tif")
    ref = objects(d, "4", baseline, float(row["nm"]))
    all_events = []
    for cfg in CONFIGS:
        if cfg == "4":
            found, ev = ref, []
        else:
            mask = tifffile.imread(d / f"labels_{cfg}.tif")
            found = objects(d, cfg, mask, float(row["nm"]))
            ev = events(baseline, mask, ref, found)
            for e in ev:
                # Count the votes of the complete fusion group, not just the
                # source whose contour won. An addition has one candidate ID.
                votes = found[e["test"][0]]["votes"] if e["kind"] == "added" else []
                all_events.append(dict(e, config=cfg, code=code, support=votes))
        layers["labels"][cfg] = list(found.values())
        layers["events"][cfg] = ev
        stats[cfg] = counts(found, ev)
    js = REPORT / "masks" / f"{code}.js"
    js.write_text(f'window.MASKS=window.MASKS||{{}};window.MASKS["{code}"]={compact(layers)};\n')
    qc = json.loads((d / "tissue.json").read_text())
    return {
        "code": code,
        "stats": stats,
        "qc": bool(qc["needs_review"]),
        "excluded": qc["excluded_fraction"],
        "reviewed": bool(qc.get("reviewed")),
        "flags": qc["flags"],
    }, all_events


def review_queue(fields, by_code, rng):
    """Two masked comparisons per field when available, randomise which side is 4×."""
    options = list(CONFIGS)[1:]
    queue = []
    for k, f in enumerate(fields):
        pending = by_code[f["code"]].copy()
        rng.shuffle(pending)
        # One enriched case and a distinct second case. Include agreement controls.
        from_kind = (
            ("agreement",)
            if (k // 4) % 2 == 0
            else ("changed", "merge", "split", "complex", "lost")
        )
        for idx, want in [(k % 4, ("added",)), ((k + 1) % 4, from_kind)]:
            if not pending:
                break

            def rank(e, idx=idx, want=want):
                return (
                    e["config"] != options[idx],
                    e["kind"] not in want,
                    e["kind"] == "agreement" and "agreement" not in want,
                )

            event = min(pending, key=rank)
            queue.append(dict(event, swap=bool(rng.randrange(2))))
            pending = [
                e
                for e in pending
                if (e["x"] - event["x"]) ** 2 + (e["y"] - event["y"]) ** 2 > 160**2
            ]
    rng.shuffle(queue)
    # Start with a clearly visible, interior target to orient the reviewer.
    # This changes neither the sampled profiles nor their A/B assignment.
    for i, e in enumerate(queue):
        if e["span"] >= 850 and all(700 < e[axis] < SIZE - 700 for axis in ("x", "y")):
            queue[i], queue[0] = queue[0], queue[i]
            break
    for n, e in enumerate(queue, 1):
        e.update(id=f"Q{n:03d}")
    return queue


def addition_index(by_code):
    """Map each source category to its field and added instance identifiers."""
    index = {cfg: defaultdict(list) for cfg in CONFIGS if cfg != "4"}
    for code, changes in by_code.items():
        for e in changes:
            if e["kind"] != "added":
                continue
            votes = e["support"]
            if not votes or not set(votes) <= set(CONFIGS[e["config"]]) or len(e["test"]) != 1:
                raise ValueError(f"Unexpected scale provenance for {code}")
            key = str(votes[0]) if len(votes) == 1 else "multi"
            index[e["config"]][key].append([code, e["test"][0]])
    return index


def build(workers=4):
    cv.setNumThreads(1)
    snapshot()
    fields, pairs = inventory()
    geom = geometry(fields, pairs)
    rows = pilot(fields)
    for path in (BENCH, REPORT / "images", REPORT / "masks"):
        path.mkdir(parents=True, exist_ok=True)
    # Keep the private mapping outside the offline browser payload.
    rng = random.Random(SEED + 1)
    rng.shuffle(rows)
    codes = [f"F-{k:03d}" for k in rng.sample(range(100, 999), len(rows))]
    outputs, by_code, links = [], {}, []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for (r, code), (field, changes) in zip(
            zip(rows, codes),
            pool.map(lambda row, key: field_review(row, key, geom), rows, codes),
            strict=True,
        ):
            outputs.append(field)
            by_code[code] = changes
            links.append(
                {
                    "code": code,
                    "id": r["id"],
                    "sha256": r["sha256"],
                    "component": geom[int(r["id"])]["component"],
                }
            )
        print("Prepared all 48 fields.", flush=True)
    write_table(BENCH / "field_key.csv", links)
    queue = review_queue(outputs, by_code, rng)
    stats = [
        dict(code=f["code"], config=cfg, **v) for f in outputs for cfg, v in f["stats"].items()
    ]
    write_table(BENCH / "comparisons.csv", stats)
    write_table(BENCH / "events.csv", [e for subset in by_code.values() for e in subset])
    summary = [
        dict(
            config=cfg,
            fields=len(outputs),
            **{k: sum(f["stats"][cfg][k] for f in outputs) for k in ("count", "single", *KINDS)},
        )
        for cfg in CONFIGS
    ]
    write_table(BENCH / "summary.csv", summary)
    additions = addition_index(by_code)
    if any(s["added"] != sum(map(len, additions[s["config"]].values())) for s in summary[1:]):
        raise ValueError("Incomplete provenance of additions")
    write_table(
        BENCH / "added_support.csv",
        [
            {"config": cfg, "support": k, "added": len(v)}
            for cfg, categories in additions.items()
            for k, v in sorted(categories.items())
        ],
        ["config", "support", "added"],
    )
    tag = hashlib.sha256(
        (
            sha(INPUTS / "protocol.json")
            + compact(queue)
            + compact(outputs)
            + "".join(sha(REPORT / "masks" / f"{k}.js") for k in codes)
        ).encode()
    ).hexdigest()[:14]
    payload = {
        "run": "dmd-" + tag,
        "size": SIZE,
        "nm": float(rows[0]["nm"]),
        "configs": list(CONFIGS),
        "fields": outputs,
        "queue": queue,
        "additions": additions,
    }
    save_json(INPUTS / "review_key.json", {"run": payload["run"], "queue": queue})
    (REPORT / "data.js").write_text("window.PILOT=" + compact(payload) + ";\n")
    shutil.copyfile(PROJECT / "dmd_1x/visualizations/review.html", REPORT / "index.html")
    print("Review", payload["run"], len(queue), Counter(q["kind"] for q in queue))
    print("Raw profile comparisons", summary)


if __name__ == "__main__":
    build()
