"""Measure TEM texture and transitions at the boundary of each cleaned 4+2 profile.

All kernel sizes are in native pixels at the single verified repeat calibration.
Use image-derived variables only. Animal and acquisition labels are for evaluation.
"""

import json
from concurrent.futures import ProcessPoolExecutor

import cv2 as cv
import numpy as np
import pandas as pd
import tifffile
from scipy.ndimage import find_objects, gaussian_filter1d

from dmd_1x.pipeline.dataset import BASELINE, sha

from .triage_crops import KEY, OUT, primary

EPS = 1e-6


def orientation(dx, dy):
    # Doubled gradient angle. Lines parallel up to reversal should agree.
    xx, yy, xy = np.mean(dx * dx), np.mean(dy * dy), np.mean(dx * dy)
    return np.array([xx - yy, 2 * xy]) / (xx + yy + EPS)


def alignment(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + EPS))


def border_features(sm, mask, valid, dx, dy):
    """Sample across a smoothed outline. Discard out-of-bounds and impure flanks."""
    contour = max(
        cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)[0], key=cv.contourArea
    )[:, 0, :].astype("float32")
    # The upper cap score is an exploratory directional check, kept separate.
    low = contour.min(0)
    width, height = np.ptp(contour, axis=0)
    top = contour[contour[:, 1] <= low[1] + 0.2 * height]
    top_width = float(np.ptp(top[:, 0]) / max(width, 1))
    arc = gaussian_filter1d(contour, 3.0, axis=0, mode="wrap")
    stride = max(1, len(arc) // 256)
    tangent = (np.roll(arc, -3, axis=0) - np.roll(arc, 3, axis=0))[::stride]
    perp = tangent[:, ::-1] * [1, -1]
    perp /= np.linalg.norm(perp, axis=1, keepdims=True) + EPS
    pts = arc[::stride, None, :] + perp[:, None, :] * np.arange(-24, 25, 2)[None, :, None]
    x, y = np.moveaxis(pts.astype("float32"), 2, 0)

    def at(im, mode=cv.INTER_LINEAR):
        return cv.remap(im, x, y, mode, borderMode=cv.BORDER_CONSTANT)

    sides = at(mask, cv.INTER_NEAREST)
    inside = sides[:, 7] + sides[:, 17] == 1
    clean = at(valid.astype("uint8"), cv.INTER_NEAREST)
    ok = inside & ((clean[:, 7] + clean[:, 17]) == 1)
    fraction = float(ok.mean())
    if ok.sum() < max(10, len(ok) * 0.1):
        # Expose an unusable contour instead of interpreting missing contrast as zero.
        return {
            "rim": np.nan,
            "dark_rim": np.nan,
            "boundary_step": np.nan,
            "rim_fraction": np.nan,
            "boundary_direction": np.nan,
            "crossing": np.nan,
            "valid_arc": fraction,
            "top_width": top_width,
        }
    profile = at(sm)[ok]
    floor = profile[:, 9:16].min(axis=1)
    left = profile[:, 4:9].mean(axis=1)
    right = profile[:, 16:21].mean(axis=1)
    dark = np.minimum(left, right) - floor
    step = np.abs(left - right)
    # Measure tangential edge support close to the estimated membrane.
    gx, gy = at(dx)[ok], at(dy)[ok]
    nx, ny = perp[ok].T
    normal = np.abs(gx * nx[:, None] + gy * ny[:, None])
    strong = normal[:, 8:17].max(axis=1)
    flank = np.maximum(np.hypot(gx, gy).mean(axis=1), 0.01)

    # Axial orientation continuity in paired short strips on either side.
    def strip(sl):
        a, b = gx[:, sl], gy[:, sl]
        vec = np.stack([(a * a - b * b).mean(1), 2 * (a * b).mean(1)], axis=1)
        return vec / ((a * a + b * b).mean(1, keepdims=True) + EPS)

    crossing = np.sum(strip(slice(1, 9)) * strip(slice(16, 24)), axis=1)
    return {
        "rim": np.median(dark),
        "dark_rim": np.median(-floor),
        "rim_fraction": (dark > 0.45).mean(),
        "boundary_step": np.median(step),
        "boundary_direction": np.median(strong / flank),
        "crossing": crossing.mean(),
        "valid_arc": fraction,
        "top_width": top_width,
    }


def image_features(im, labels, tissue, label, center, spread):
    mask = (labels == label).astype("uint8")
    dist = cv.distanceTransform(mask, cv.DIST_L2, 5)
    ext = cv.distanceTransform(1 - mask, cv.DIST_L2, 5)
    core = dist > min(6.0, dist.max() * 0.35)
    allowed = (labels == 0) & tissue
    ring = (ext >= 8) & (ext <= 50) & allowed
    img = (im.astype("float32") - float(center)) / float(spread)
    sm = cv.GaussianBlur(img, (0, 0), 1.6)
    dx = cv.Sobel(sm, cv.CV_32F, 1, 0, scale=1 / 8)
    dy = cv.Sobel(sm, cv.CV_32F, 0, 1, scale=1 / 8)
    out = border_features(sm, mask, allowed, dx, dy)

    a = sm[core]
    p = np.percentile(a, [2, 10, 25, 50, 75, 90, 98])
    inner = orientation(dx[core], dy[core])
    magnitude = cv.magnitude(dx, dy)
    # Difference of Gaussians captures fine internal edges and coarser contrast.
    band = sm - cv.GaussianBlur(sm, (0, 0), 6.0)
    fine = img - sm
    islands = ((sm > 1.0) & core).astype("uint8")
    sizes = cv.connectedComponentsWithStats(islands, 8)[2][1:, cv.CC_STAT_AREA]
    out.update(
        texture=p[5] - p[1],
        bright=np.mean(a > 1.0),
        light_tail=p[6] - p[3],
        island=max(sizes, default=0) / len(a),
        level=p[3],
        low=p[0],
        coherence=np.linalg.norm(inner),
        dark_tail=p[3] - p[0],
        gradient=magnitude[core].mean(),
        fine=fine[core].std(),
        bandpass=band[core].std(),
        crisp=np.mean(band[core] < -0.65),
        inscribed=dist.max(),
        fullness=dist.max() ** 2 * np.pi / mask.sum(),
        ring_pixels=int(ring.sum()),
    )
    if ring.sum() < 150:
        out.update(
            dict.fromkeys(
                [
                    "contrast",
                    "signed",
                    "dist_diff",
                    "rel_texture",
                    "alignment",
                    "parallel",
                    "outer_coherence",
                    "rel_band",
                    "rel_gradient",
                ],
                np.nan,
            )
        )
        return out
    outer = orientation(dx[ring], dy[ring])
    q = np.percentile(sm[ring], [2, 10, 25, 50, 75, 90, 98])
    out.update(
        contrast=abs(p[3] - q[3]),
        signed=p[3] - q[3],
        dist_diff=np.mean(abs(p - q)),
        rel_texture=(p[5] - p[1]) / (q[5] - q[1] + 0.05),
        alignment=alignment(inner, outer),
        parallel=inner @ outer,
        outer_coherence=np.linalg.norm(outer),
        rel_band=band[core].std() / (band[ring].std() + 0.01),
        rel_gradient=magnitude[core].mean() / (magnitude[ring].mean() + 0.005),
    )
    return out


def field(job):
    cv.setNumThreads(1)
    fid, rows = job
    d = BASELINE / f"{fid:04d}"
    image = tifffile.imread(d / "corrected.tif")
    tissue = cv.imread(str(d / "tissue.png"), 0) > 0
    labels = tifffile.imread(d / "labels_4-2.tif")
    bounds = find_objects(labels)
    sample = cv.resize(image, (1024, 1024), interpolation=cv.INTER_AREA)[tissue[2::4, 2::4]]
    q10, center, q90 = np.percentile(sample, [10, 50, 90])
    spread = max(1.0, (q90 - q10) / 2.5631)
    scales = {s: tifffile.imread(d / f"labels_{s}.tif") for s in [2, 4]}
    totals = {s: np.bincount(v.ravel()) for s, v in scales.items()}
    lineage = json.loads((d / "lineage_4-2.json").read_text())["objects"]
    out = []
    for r in rows.itertuples():
        box = bounds[r.Id - 1]
        m = labels[box] == r.Id
        src = lineage[str(r.Id)]
        if (
            m.sum() != r.Area
            or src["source"] != r.outline_scale
            or str(r.scale_votes) != "|".join(map(str, src["votes"]))
        ):
            raise ValueError((fid, r.Id))
        other = 6 - r.outline_scale
        overlap = np.bincount(scales[other][box][m], minlength=len(totals[other]))
        iou = np.max(overlap[1:] / (r.Area + totals[other][1:] - overlap[1:]), initial=0)
        sl = tuple(slice(max(0, b.start - 68), b.stop + 68) for b in box)
        feat = image_features(image[sl], labels[sl], tissue[sl], r.Id, center, spread)
        out.append(
            dict(
                field_id=fid,
                Id=r.Id,
                area=r.Area * (r.nm / 1000) ** 2,
                circularity=r.Circularity,
                elongation=r.Elongation,
                solidity=r.Solidity,
                dual=int(r.n_scales == 2),
                iou=iou,
                original_fraction=r.Area / totals[r.outline_scale][src["source_id"]],
                **feat,
            )
        )
    return out, dict(
        field_id=fid,
        **{
            name: sha(d / name)
            for name in (
                "labels_4-2.tif",
                "corrected.tif",
                "tissue.png",
                "labels_2.tif",
                "labels_4.tif",
            )
        },
    )


def run():
    data = primary()
    if not np.allclose(data.nm, 2.183112083):
        raise ValueError("Check native calibration before transferring pixel-based settings")
    OUT.mkdir(exist_ok=True, parents=True)
    records, hashes = [], []
    with ProcessPoolExecutor(12) as pool:
        for i, (rows, rowhash) in enumerate(pool.map(field, data.groupby("field_id"))):
            records.extend(rows)
            hashes.append(rowhash)
            if (i + 1) % 100 == 0:
                print(i + 1, len(records), flush=True)
    df = pd.DataFrame(records)
    if len(df) != len(data) or df.duplicated(KEY).any():
        raise ValueError("Feature and cohort profiles differ")
    df.to_csv(OUT / "features.csv", index=False)
    pd.DataFrame(hashes).to_csv(OUT / "field_hashes.csv", index=False)
    print(len(df), df.isna().sum().to_dict(), flush=True)


if __name__ == "__main__":
    run()
