"""Split connected components while preserving label lineage and excluded IDs."""

import cv2
import numpy as np
from scipy.ndimage import find_objects


def neighbours(mask, original):
    """Inspect the one-pixel, eight-neighbour rim in the original filtered map."""
    rim = cv2.dilate(mask, np.ones((3, 3), np.uint8)) > mask
    ids = np.unique(original[rim])
    touches = bool(ids.size and ids[-1])
    border = mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any()
    enclosed = int(ids[0]) if len(ids) == 1 and not border else 0
    return touches, enclosed


def split_labels(labels, reserved=(), selected=None):
    """Keep the largest component's ID. Break area ties by first pixel in row order."""
    if labels.ndim != 2 or labels.dtype != np.uint16:
        raise ValueError("Expected a uint16 instance image")
    result = labels.copy()
    last = max(int(labels.max()), max(reserved, default=0))
    pieces = {}
    for parent, box in enumerate(find_objects(labels), 1):
        if box is None:
            continue
        # SAUF guarantees a stable row-major label order, including for equal areas.
        n, cc, stats, _ = cv2.connectedComponentsWithStatsWithAlgorithm(
            (labels[box] == parent).astype(np.uint8), 8, cv2.CV_32S, cv2.CCL_SAUF
        )
        order = sorted(range(1, n), key=lambda k: -int(stats[k, cv2.CC_STAT_AREA]))
        if selected is not None and parent not in selected:
            # Reserve the same ID range as the full split, even for an unsplit parent.
            last += len(order) - 1
            pieces[parent] = {
                "parent": parent,
                "rank": 1,
                "parts": 1,
                "area": int(stats[1:, cv2.CC_STAT_AREA].sum()),
            }
            continue
        if last + len(order) - 1 > np.iinfo(labels.dtype).max:
            raise OverflowError("No unused uint16 ID for detached component")
        for rank, k in enumerate(order, 1):
            if rank > 1:
                last += 1
                result[box][cc == k] = last
            child = parent if rank == 1 else last
            pieces[child] = {
                "parent": parent,
                "rank": rank,
                "parts": len(order),
                "area": int(stats[k, cv2.CC_STAT_AREA]),
            }
    return result, pieces


def verify_split(original, split, pieces, reserved):
    """Require lossless reconstruction of the filtered mask, including all ID gaps."""
    ids = {int(i) for i in np.flatnonzero(np.bincount(split.ravel())) if i}
    if ids != pieces.keys() or ids.intersection(reserved):
        raise ValueError("Split labels disagree with lineage or reuse a removed ID")
    lookup = np.zeros(max(ids, default=0) + 1, np.uint16)
    for child, info in pieces.items():
        lookup[child] = info["parent"]
    if not np.array_equal(lookup[split], original):
        raise ValueError("Split changed foreground or reassigned parent pixels")
