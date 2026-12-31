"""Minimum caliper width for the convex hull of labelled pixel centres."""
import cv2
import numpy as np


def compute_minimum_feret_diameter(mask: np.ndarray) -> float:
    """Return the minimum separation of parallel supporting lines in pixels.

    For a convex polygon an optimum is parallel to a hull edge. Project onto
    the normal of every edge, using integer coordinates until normalization.
    Pixel centres and the native lattice match the original contour convention.
    Empty or collinear inputs have width zero.
    """
    binary = np.ascontiguousarray(mask, dtype=np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0.0
    hull = cv2.convexHull(np.concatenate(contours))[:, 0, :].astype(np.int64)
    if len(hull) < 3:
        return 0.0
    delta = np.roll(hull, -1, axis=0) - hull
    normals = np.column_stack((-delta[:, 1], delta[:, 0]))
    best = np.inf
    for start in range(0, len(hull), 256):
        block = normals[start:start+256]
        spans = np.ptp(hull @ block.T, axis=0)
        lengths = np.hypot(block[:, 0], block[:, 1])
        best = min(best, np.min(spans / lengths))
    return float(best)
