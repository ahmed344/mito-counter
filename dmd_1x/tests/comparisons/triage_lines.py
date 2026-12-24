"""Measure whether a bright or dark line continues into the surrounding tissue."""

from concurrent.futures import ProcessPoolExecutor

import cv2 as cv
import numpy as np
import pandas as pd
import tifffile
from scipy.ndimage import find_objects

from dmd_1x.pipeline.dataset import BASELINE

from .triage_crops import OUT, primary
from .triage_features import orientation


def continuity(im, mask, background):
    """Band-pass correlation across the contour along and across the inner striation axis."""
    sm = cv.GaussianBlur(im.astype("float32"), (0, 0), 1.6)
    band = sm - cv.GaussianBlur(sm, (0, 0), 5)
    core = cv.distanceTransform(mask.astype("uint8"), cv.DIST_L2, 5)
    outside = cv.distanceTransform((~mask).astype("uint8"), cv.DIST_L2, 5)
    core = core > min(core.max() * 0.35, 6.0)
    dx, dy = (cv.Sobel(sm, cv.CV_32F, a, b, scale=1 / 8)[core] for a, b in [(1, 0), (0, 1)])
    vx, vy = orientation(dx, dy)
    theta = np.arctan2(vy, vx) * 0.5
    support = (outside > 6) & background

    # Compare exactly corresponding points without optimizing their offset or polarity.
    def project(angle):
        sums = []
        for distance in (20, 32, 48):
            xs = int(np.round(distance * np.cos(angle)))
            ys = int(np.round(distance * np.sin(angle)))
            left, right = [], []
            for direction in (-1, 1):
                y, x = ys * direction, xs * direction
                src = np.s_[
                    max(-y, 0) : min(im.shape[0] - y, im.shape[0]),
                    max(-x, 0) : min(im.shape[1] - x, im.shape[1]),
                ]
                dst = np.s_[
                    max(y, 0) : min(im.shape[0] + y, im.shape[0]),
                    max(x, 0) : min(im.shape[1] + x, im.shape[1]),
                ]
                if (abs(y) >= im.shape[0]) or (abs(x) >= im.shape[1]):
                    continue
                ok = core[src] & support[dst]
                left.append(band[src][ok])
                right.append(band[dst][ok])
            if not left or sum(map(len, left)) < 100:
                continue
            a, b = np.concatenate(left), np.concatenate(right)
            a, b = a - a.mean(), b - b.mean()
            sums.append(float(np.mean(a * b) / (a.std() * b.std() + 1.0e-6)))
        return float(np.mean(sums)) if len(sums) >= 2 else np.nan

    along = project(theta + np.pi / 2)
    across = project(theta)
    return {"continuity": along, "transverse": across, "excess_continuity": along - across}


def field(job):
    cv.setNumThreads(1)
    fid, rows = job
    d = BASELINE / f"{fid:04d}"
    image = tifffile.imread(d / "corrected.tif")
    tissue = cv.imread(str(d / "tissue.png"), 0) > 0
    labels = tifffile.imread(d / "labels_4-2.tif")
    bounds = find_objects(labels)
    result = []
    for r in rows.itertuples():
        sl = tuple(slice(max(0, b.start - 68), b.stop + 68) for b in bounds[r.Id - 1])
        out = continuity(image[sl], labels[sl] == r.Id, (labels[sl] == 0) & tissue[sl])
        result.append(dict(field_id=fid, Id=r.Id, **out))
    return result


if __name__ == "__main__":
    data = primary()
    with ProcessPoolExecutor(12) as pool:
        out = pd.DataFrame([r for rows in pool.map(field, data.groupby("field_id")) for r in rows])
    out.to_csv(OUT / "lines.csv", index=False)
    print(out.describe().T)
