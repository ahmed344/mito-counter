"""Register nearby fields of one sample to count shared mitochondria once."""

from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from itertools import combinations, product
from pathlib import Path

import cv2 as cv
import numpy as np

OVERLAP_COLUMNS = (
    "match_id",
    "a",
    "b",
    "source",
    "accept",
    "flip",
    "inliers",
    "patches",
    "votes",
    "median",
    "corr",
    "pct",
    "rotation",
    "scale_min",
    "scale_max",
    "affine",
    "group_a",
    "folder_a",
    "group_b",
    "folder_b",
    "gap_s",
    "path_a",
    "path_b",
)


@dataclass
class _Frame:
    points: np.ndarray
    descriptors: np.ndarray
    highpass: np.ndarray
    small: np.ndarray


def _prepare(cache, field):
    """Compute RootSIFT descriptors and the two images used to score a fit."""
    image = np.load(cache / f"{int(field['id'])}.npy", allow_pickle=False)
    if (
        image.shape != (1024, 1024)
        or image.dtype != np.float32
        or not image.flags.c_contiguous
        or hashlib.sha256(image).hexdigest() != field["frame1024_sha256"]
    ):
        raise ValueError(f"Unexpected registration image for field {field['id']}")
    centered = image - image.mean()
    detail = centered - cv.GaussianBlur(centered, (0, 0), 12)
    contrast = detail.std()
    if not np.isfinite(contrast) or contrast == 0:
        raise ValueError(f"Unusable registration image for field {field['id']}")
    display = np.clip(128 + detail * (43 / contrast), 0, 255).astype(np.uint8)
    keys, descriptors = cv.SIFT_create(
        nfeatures=1700, contrastThreshold=0.024
    ).detectAndCompute(display, None)
    if descriptors is None:
        descriptors = np.empty((0, 128), np.float32)
    return _Frame(
        np.array([key.pt for key in keys], np.float32),
        np.sqrt(descriptors / np.maximum(descriptors.sum(1, keepdims=True), 1)),
        centered - cv.GaussianBlur(centered, (0, 0), 2.5),
        cv.resize(image, (512, 512), interpolation=cv.INTER_AREA),
    )


def _fit(a, b):
    """Estimate the A→B affine transform on 1024² pixel centres."""
    if min(len(a.points), len(b.points)) < 12:
        return None
    matches = cv.BFMatcher(cv.NORM_L2).knnMatch(a.descriptors, b.descriptors, k=2)
    good = (
        first for first, second in matches if first.distance < 0.8 * second.distance
    )
    # SIFT can produce several orientations for the same point. Use it once per image.
    seen_a, seen_b = set(), set()
    points_a, points_b = [], []
    for match in sorted(good, key=lambda m: m.distance):
        p, q = a.points[match.queryIdx], b.points[match.trainIdx]
        key_a, key_b = tuple(p.round(1)), tuple(q.round(1))
        if key_a in seen_a or key_b in seen_b:
            continue
        seen_a.add(key_a)
        seen_b.add(key_b)
        points_a.append(p)
        points_b.append(q)
    if len(points_a) < 12:
        return None
    transform, mask = cv.estimateAffine2D(
        np.array(points_a),
        np.array(points_b),
        ransacReprojThreshold=4.0,
        maxIters=1000,
        confidence=0.999,
        refineIters=10,
    )
    if transform is None:
        return None
    return transform, int(mask.sum())


def _patches(a, b, transform):
    """Score 64² patches on a fixed grid with ±5 pixels of local alignment."""
    aligned = cv.warpAffine(
        b, transform, (1024, 1024), flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP
    )
    grid = np.arange(40, 1000, 64)
    ys, xs = np.meshgrid(grid, grid)
    inside = np.ones_like(ys, bool)
    offsets = (-38, 38)
    for dx, dy in product(offsets, offsets):
        bx = transform[0, 0] * (xs + dx) + transform[0, 1] * (ys + dy) + transform[0, 2]
        by = transform[1, 0] * (xs + dx) + transform[1, 1] * (ys + dy) + transform[1, 2]
        inside &= (bx >= 1) & (bx < 1023) & (by >= 1) & (by < 1023)
    scores = []
    for x, y in zip(xs[inside], ys[inside]):
        search = aligned[y - 37 : y + 37, x - 37 : x + 37]
        patch = a[y - 32 : y + 32, x - 32 : x + 32]
        scores.append(float(cv.matchTemplate(search, patch, cv.TM_CCOEFF_NORMED).max()))
    return (
        len(scores),
        sum(s >= 0.55 for s in scores),
        float(np.median(scores)) if scores else 0,
    )


def _correlation(a, b, transform):
    # Convert pixel centres to fractional edge coordinates before inverting at 512².
    forward = transform.copy()
    forward[:, 2] = (forward[:, 2] + 0.5 - forward[:, :2] @ [0.5, 0.5]) / 1024
    inverse = cv.invertAffineTransform(forward)
    inverse[:, 2] = inverse[:, 2] * 512 + inverse[:, :2] @ [0.5, 0.5] - 0.5
    aligned = cv.warpAffine(b, inverse, (512, 512), flags=cv.INTER_LINEAR)
    mask = (
        cv.erode(
            (aligned > 0).astype(np.uint8), np.ones((9, 9), np.uint8), borderValue=0
        )
        > 0
    )
    corr = float(np.corrcoef(a[mask], aligned[mask])[0, 1]) if mask.any() else 0
    return corr, 100 * mask.mean()


def _register(a, b, frames):
    if (a["group"], a["number"]) != (b["group"], b["number"]):
        raise ValueError("Registration requires fields from one sample")
    first, second = frames[a["id"]], frames[b["id"]]
    fit = _fit(first, second)
    if fit is None:
        return None
    transform, inliers = fit
    linear = transform[:, :2]
    if inliers < 12 or not np.isfinite(transform).all() or np.linalg.det(linear) <= 0:
        return None
    scale = np.linalg.svd(linear, compute_uv=False)
    if max(abs(scale - 1)) > 0.10:
        return None
    box = np.array([[[0, 0], [1024, 0], [1024, 1024], [0, 1024]]], np.float32)
    area = (
        cv.intersectConvexConvex(box, cv.transform(box, transform))[0] / 1024**2 * 100
    )
    if area < 3:
        return None
    patches, votes, score = _patches(first.highpass, second.highpass, transform)
    if not (votes >= 5 and round(score, 4) >= 0.55):
        return None
    corr, pct = _correlation(first.small, second.small, transform)
    gap = datetime.fromisoformat(b["acquired"]) - datetime.fromisoformat(a["acquired"])
    return {
        "a": a["id"],
        "b": b["id"],
        "source": "fine",
        "accept": "1",
        "flip": "0",
        "inliers": str(inliers),
        "patches": str(patches),
        "votes": str(votes),
        "median": str(score),
        "corr": str(corr),
        "pct": str(pct),
        "rotation": str(math.degrees(math.atan2(linear[1, 0], linear[0, 0]))),
        "scale_min": str(scale[1]),
        "scale_max": str(scale[0]),
        "affine": ",".join(map(str, transform.ravel())),
        "group_a": a["group"],
        "folder_a": a["folder"],
        "group_b": b["group"],
        "folder_b": b["folder"],
        "gap_s": str(gap.total_seconds()),
        "path_a": a["path"],
        "path_b": b["path"],
    }


def _sample_overlaps(sample, cache, pool):
    if len({(row["group"], row["number"]) for row in sample}) != 1:
        raise ValueError("Registration requires fields from one sample")
    pairs = [
        (a, b)
        for a, b in combinations(sample, 2)
        if math.hypot(float(a["x"]) - float(b["x"]), float(a["y"]) - float(b["y"]))
        <= 16
    ]
    needed = {field["id"]: field for pair in pairs for field in pair}
    frames = dict(
        zip(needed, pool.map(lambda field: _prepare(cache, field), needed.values()))
    )
    matches = pool.map(lambda pair: _register(*pair, frames), pairs)
    return [match for match in matches if match is not None]


def build_overlaps(
    fields: list[dict[str, str]], cache: Path, workers: int = 4
) -> list[dict[str, str]]:
    """Return accepted registrations for instance counting, in acquisition ID order.

    Partition fields by muscle, genotype and sample number before considering
    distances or loading frames. Both compartments of each sample are eligible.
    """
    if workers < 1:
        raise ValueError("workers must be positive")
    samples = defaultdict(list)
    ids = set()
    for field in sorted(fields, key=lambda row: int(row["id"])):
        index = int(field["id"])
        if index in ids or not field["group"] or not field["number"]:
            raise ValueError(
                f"Duplicate field ID or missing sample information for field {index}"
            )
        ids.add(index)
        samples[field["group"], field["number"]].append(field)

    accepted = []
    previous = cv.getNumThreads()
    cv.setNumThreads(1)
    try:
        # Keep only one sample's image data in memory at a time.
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for sample in samples.values():
                accepted.extend(_sample_overlaps(sample, Path(cache), pool))
    finally:
        cv.setNumThreads(previous)
    accepted.sort(key=lambda row: (int(row["a"]), int(row["b"])))
    return [
        {"match_id": f"R{index:03d}", **row} for index, row in enumerate(accepted, 1)
    ]
