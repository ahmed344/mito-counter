"""Audit disconnected masks without changing the existing shape filter."""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import tifffile
from scipy.ndimage import find_objects

from .dataset import read_table, write_table


def audit_fragments(processed, out, candidate):
    grouped = defaultdict(list)
    for row in read_table(out / "measurements.csv"):
        if int(row["Connected_parts"]) > 1:
            grouped[int(row["field_id"])].append(row)

    def verify(field):
        a = tifffile.imread(processed / f"{field:04d}" / f"labels_{candidate}.tif")
        slices = find_objects(a)
        records = []
        for r in grouped[field]:
            i = int(r["Id"])
            part = a[slices[i - 1]] == i
            n, _, stats, _ = cv2.connectedComponentsWithStats(part.astype(np.uint8), connectivity=8)
            sizes = stats[1:, cv2.CC_STAT_AREA]
            if n - 1 != int(r["Connected_parts"]) or sizes.sum() != int(float(r["Area"])):
                raise ValueError(f"Inconsistent connected components for field {field}, label {i}")
            records.append(
                {
                    "field_id": field,
                    "Id": i,
                    "parts": n - 1,
                    "largest_fraction": float(max(sizes) / sizes.sum()),
                    "extra_px": int(sizes.sum() - max(sizes)),
                    "exclusion": r["exclusion"],
                    "support": r["scale_votes"],
                }
            )
        return records

    with ThreadPoolExecutor(max_workers=4) as pool:
        records = [item for group in pool.map(verify, sorted(grouped)) for item in group]
    write_table(
        out / "disconnected_qc.csv",
        records,
        columns=["field_id", "Id", "parts", "largest_fraction", "extra_px", "exclusion", "support"],
    )
    return len(records)
