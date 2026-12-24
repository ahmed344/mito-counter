"""DMD repeat fibre masks and field ownership in registered coordinates.

Pairwise transforms map field A to field B in 1024² images. All public point APIs
use zero-based pixel centres (x = column, y = row) at the native resolution.
Each connected component has its own coordinate system, anchored to its
earliest acquisition. No operation here changes the input images.
"""

from __future__ import annotations

from collections import defaultdict

import cv2 as cv
import numpy as np

_REGISTRATION_SIZE = 1024
_NATIVE_SIZE = 4096
_BOUNDARY_EPS = 1e-8  # pixels, to stabilize boundary comparisons after inversion
_DISTANCE_EPS = 1e-6  # squared pixels, for ties in centre distance


def _disk(radius):
    diameter = 2 * max(1, round(radius)) + 1
    return cv.getStructuringElement(cv.MORPH_ELLIPSE, (diameter, diameter))


def tissue_qc(plane):
    """Return a whole-fibre mask and JSON-safe information for visual review.

    Estimate external margins on linear DM3 intensities. A pale area has to
    span a substantial part of the border *and* be broad there relative to its
    area. This helps protect long vacuoles that reach one edge through a small
    opening. No folder labels, scale votes or mitochondrial masks enter the
    estimate. Nuclei and pale intracellular spaces count towards fibre area.

    This is a conservative image heuristic. Dark extracellular material, very
    thin margins and border-touching vacuoles merit inspection on the overlay.
    """
    a = np.asarray(plane)
    if a.ndim != 2 or min(a.shape) < 8:
        raise ValueError("Expected a grayscale 2-D TEM image at least 8 pixels across")
    height, width = a.shape
    h, w = min(512, height), min(512, width)
    a = cv.resize(a.astype(np.float32, copy=False), (w, h), interpolation=cv.INTER_AREA)
    if not np.isfinite(a).all():
        raise ValueError("Nonfinite image intensities")

    side = min(w, h)
    # Pixel distances below are on the 512² reduced grid for this acquisition.
    # Use relative intensity and band-pass energy to identify smooth margins.
    sigma = max(0.6, 2 * side / 512)
    if a.min() < 0:
        a = a - a.min()
    level = cv.GaussianBlur(a, (0, 0), sigma)
    median = float(np.median(level))
    high = a - cv.GaussianBlur(a, (0, 0), 0.8 * sigma)
    rms = np.sqrt(cv.GaussianBlur(high**2, (0, 0), sigma))
    texture = rms / np.maximum(level, max(1e-8, median * 1e-5))
    reference = float(np.median(texture))
    smooth = (level > 1.05 * median) & (texture < max(0.64 * reference, 1e-5))
    flags = []
    if median <= 0 or reference < 1e-5:
        flags.append("low_texture")
    # Label individual pale regions; closing only bridges small interruptions.
    patches = cv.morphologyEx(smooth.astype(np.uint8), cv.MORPH_CLOSE, _disk(2 * sigma))
    n, labels, stats, _ = cv.connectedComponentsWithStats(patches, connectivity=8)
    border = np.concatenate((labels[0], labels[-1], labels[1:-1, 0], labels[1:-1, -1]))
    contact = np.bincount(border, minlength=n)
    area = stats[:, cv.CC_STAT_AREA]
    peripheral = (contact > 0) & (np.arange(n) != 0)
    external = (
        peripheral
        & (contact >= 0.10 * side)
        & (area >= 0.0025 * w * h)
        & (contact**2 >= 0.8 * area)
    )
    # Restore the narrow transition band lost to the local texture window.
    excluded = cv.dilate(external[labels].astype(np.uint8), _disk(2.5 * sigma))
    rejected = float(area[peripheral & ~external].sum() / (w * h))
    retained = float(np.mean(smooth & (excluded == 0)))
    if rejected >= 0.005:
        flags.append("ambiguous_border")
    if retained >= 0.03:
        flags.append("large_pale_interior")
    if excluded.mean() >= 0.15:
        flags.append("large_exclusion")
    if excluded.any():
        native = cv.resize(excluded, (width, height), interpolation=cv.INTER_NEAREST) == 0
    else:
        native = np.ones(plane.shape, dtype=bool)
    return native, {
        "margin_components": int(external.sum()),
        "excluded_fraction": 1.0 - float(native.mean()),
        "rejected_border_fraction": rejected,
        "retained_pale_fraction": retained,
        "needs_review": bool(flags),
        "flags": flags,
    }


def tissue_mask(plane):
    """Boolean whole-fibre mask at the original image resolution."""
    return tissue_qc(plane)[0]


def _transform(matrix, points):
    p = np.asarray(points, dtype=np.float64)
    if p.ndim == 0 or p.shape[-1] != 2:
        raise ValueError("Expected (..., 2) x,y points")
    return p @ matrix[:2, :2].T + matrix[:2, 2]


def _pair_constraints(affine):
    """Positions spanning the measured intersection, in both fields.

    Fit only where both images were observed, avoiding extrapolation of
    small-strip registrations to unobserved, opposite corners of the field.
    """
    corners = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)
    # Unit squares run from the left/top *edges* to the right/bottom edges.
    mapped = _transform(np.linalg.inv(affine), corners).astype(np.float32)
    area, polygon = cv.intersectConvexConvex(corners, mapped)
    if area <= 0 or polygon is None:
        raise ValueError("Accepted field registration has no common area")
    a = polygon.reshape(-1, 2).astype(np.float64)
    a = np.vstack((a, a.mean(axis=0)))
    b = _transform(affine, a)
    return np.column_stack((a, np.ones(len(a)))), np.column_stack((b, np.ones(len(b))))


def _fit_component(members, edges):
    """Fit all direct links together, with the first field fixed as origin."""
    root = members[0]
    matrices = {root: np.eye(3)}
    if len(members) == 1:
        return matrices, 0.0
    offsets = {i: slice(3 * k, 3 * k + 3) for k, i in enumerate(members)}
    blocks = []
    for (a, b), affine in edges:
        u, v = _pair_constraints(affine)
        block = np.zeros((len(u), 3 * len(members)))
        block[:, offsets[a]] = u
        block[:, offsets[b]] = -v
        blocks.append(block)
    # A and B observations of each landmark must have the same world location.
    system = np.vstack(blocks)
    x, _, rank, _ = np.linalg.lstsq(system[:, 3:], -system[:, :2], rcond=None)
    if rank != x.shape[0]:
        raise ValueError(f"Underdetermined field registration in component {root}")
    solution = np.vstack((np.eye(3)[:, :2], x))
    for i in members[1:]:
        matrices[i] = np.vstack((solution[offsets[i]].T, [0.0, 0.0, 1.0]))
    error = np.max(np.linalg.norm(system @ solution, axis=1))
    return matrices, float(error)


def geometry(fields, pairs):
    """Build per-field transforms from the corrected repeat and overlap tables.

    Keys are integer acquisition IDs. Each 'matrix' maps local to common
    native coordinates, 'inverse' maps back. 'fit_error_px' is the largest
    remaining disagreement at any measured intersection landmark within
    the component. It does not estimate local image registration accuracy.
    """
    by_id = {}
    adjacency = defaultdict(set)
    edges = {}
    for row in fields:
        i = int(row["id"])
        if i in by_id:
            raise ValueError(f"Duplicate repeat field {i}")
        if row["compartment"] not in {"SS", "IMF"}:
            raise ValueError(f"Unknown compartment for field {i}")
        by_id[i] = row
    for row in pairs:
        if not int(row.get("accept", 1)):
            continue
        a, b = int(row["a"]), int(row["b"])
        if a == b or a not in by_id or b not in by_id:
            raise ValueError(f"Invalid field registration {a}, {b}")
        if any(by_id[a].get(k) != by_id[b].get(k) for k in ("group", "number")):
            raise ValueError(f"Registration crosses sample boundary: {a}, {b}")
        if b in adjacency[a]:
            raise ValueError(f"Repeated field registration: {a}, {b}")
        m = np.eye(3)
        m[:2] = np.array(row["affine"].split(","), dtype=float).reshape(2, 3)
        if not np.isfinite(m).all() or abs(np.linalg.det(m)) < 1e-10:
            raise ValueError(f"Invalid affine for fields {a}, {b}")
        # Unit coordinates u = (pixel + 0.5) / size at either resolution.
        m[:2, 2] = (m[:2, 2] + 0.5 - 0.5 * m[:2, :2].sum(axis=1)) / _REGISTRATION_SIZE
        edges[a, b] = m
        adjacency[a].add(b)
        adjacency[b].add(a)

    native = np.array([[_NATIVE_SIZE, 0.0, -0.5], [0.0, _NATIVE_SIZE, -0.5], [0.0, 0.0, 1.0]])
    unit = np.linalg.inv(native)
    result = {}
    for root in sorted(by_id):
        if root in result:
            continue
        group = {root}
        pending = [root]
        while pending:
            neighbours = adjacency[pending.pop()] - group
            group.update(neighbours)
            pending.extend(neighbours)
        members = tuple(sorted(group))
        local_edges = sorted((key, m) for key, m in edges.items() if key[0] in group)
        matrices, error = _fit_component(members, local_edges)
        for i in members:
            matrix = native @ matrices[i] @ unit
            result[i] = {
                "matrix": matrix,
                "inverse": np.linalg.inv(matrix),
                "component": root,
                "members": members,
                "compartment": by_id[i]["compartment"],
                "fit_error_px": error * _NATIVE_SIZE,
                "direct": tuple(sorted(adjacency[i])),
            }
    return result


def to_common(field_id, geom, points):
    """Convert native (..., 2) x,y points to component coordinates."""
    return _transform(geom[int(field_id)]["matrix"], points)


def coverage_at(field_id, geom, shape, points):
    """Return nearest covering field IDs and mixed flags at common x,y points.

    The field ID selects a component. An uncovered point returns -1. Distance
    ties go to the lowest acquisition ID. Mixed means both compartments cover
    the location, regardless of which field owns it.
    """
    h, w = shape
    p = np.asarray(points, dtype=np.float64)
    if p.ndim == 0 or p.shape[-1] != 2:
        raise ValueError("Expected (..., 2) x,y points")
    x, y = p[..., 0], p[..., 1]
    ids = np.full(x.shape, -1, dtype=np.int32)
    best = np.full(x.shape, np.inf)
    seen = np.zeros(x.shape, dtype=np.uint8)
    for j in geom[int(field_id)]["members"]:
        entry = geom[j]
        inv = entry["inverse"]
        u = inv[0, 0] * x + inv[0, 1] * y + inv[0, 2]
        v = inv[1, 0] * x + inv[1, 1] * y + inv[1, 2]
        inside = (
            (u >= -0.5 - _BOUNDARY_EPS)
            & (u < w - 0.5 - _BOUNDARY_EPS)
            & (v >= -0.5 - _BOUNDARY_EPS)
            & (v < h - 0.5 - _BOUNDARY_EPS)
        )
        if not np.any(inside):
            continue
        seen[inside] |= 1 if entry["compartment"] == "SS" else 2
        cx, cy = to_common(j, geom, [(w - 1) / 2, (h - 1) / 2])
        distance = (x - cx) ** 2 + (y - cy) ** 2
        wins = inside & (distance < best - _DISTANCE_EPS)
        np.copyto(best, distance, where=wins)
        ids[wins] = j
    return ids, seen == 3


def owner_at(field_id, geom, shape, points):
    """Query nearest centre and mixed coverage at *native* x,y centroids."""
    return coverage_at(field_id, geom, shape, to_common(field_id, geom, points))


def _clip(start, stop, rows, a, b, c, *, strict=False):
    """Intersect integer row intervals [start, stop) with ax+by+c >= 0."""
    t = b * rows + c
    if abs(a) < 1e-14:
        stop[t <= 0 if strict else t < 0] = 0
    elif a > 0:
        lo = np.floor(-t / a) + 1 if strict else np.ceil(-t / a)
        np.maximum(start, lo, out=start)
    else:
        hi = np.ceil(-t / a) if strict else np.floor(-t / a) + 1
        np.minimum(stop, hi, out=stop)


def _paint(mask, start, stop, value):
    for y in np.flatnonzero(start < stop):
        mask[y, int(start[y]) : int(stop[y])] = value


def coverage(field_id, geom, shape):
    """Native boolean masks of owned pixels and all pixels shared by SS and IMF.

    Intersect each peer footprint and its centre bisector row by row to avoid
    materialising 4096² point grids. A site's nearest centre wins among fields
    that actually cover it. Mixed regions include both sides of each bisector.
    """
    i = int(field_id)
    h, w = shape
    own = np.ones(shape, dtype=bool)
    mixed = np.zeros(shape, dtype=bool)
    frame = geom[i]
    m = frame["matrix"]
    centre = [(w - 1) / 2, (h - 1) / 2]
    origin = to_common(i, geom, centre)
    rows = np.arange(h, dtype=np.float64)
    for j in frame["members"]:
        if i == j:
            continue
        peer = geom[j]
        coord = peer["inverse"] @ m
        start = np.zeros(h)
        stop = np.full(h, float(w))
        for (a, b, c), size in zip(coord[:2], (w, h)):
            _clip(start, stop, rows, a, b, c + 0.5 + _BOUNDARY_EPS)
            _clip(start, stop, rows, -a, -b, size - 0.5 - c - _BOUNDARY_EPS, strict=True)
        if not np.any(start < stop):
            continue
        if frame["compartment"] != peer["compartment"]:
            _paint(mixed, start, stop, True)
        other = to_common(j, geom, centre)
        # Difference of squared distances is affine in native x,y.
        delta = 2 * (other - origin)
        a, b = delta @ m[:2, :2]
        c = delta @ (m[:2, 2] - 0.5 * (other + origin))
        c += _DISTANCE_EPS if j < i else -_DISTANCE_EPS
        _clip(start, stop, rows, a, b, c, strict=j > i)
        _paint(own, start, stop, False)
    return own, mixed
