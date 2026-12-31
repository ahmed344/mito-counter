"""Reproduce the microscope panels from the new 498-field acquisition.

Run python -B -m dmd_1x.visualizations.manuscript.fields in the project
Dev Container. The complete native image and all final segmented objects
are preserved. Colour distinguishes nearby objects, not groups or QC status.
"""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import pandas as pd
import tifffile
from scipy.ndimage import find_objects


ROOT = Path("data/DMD_1X")
OUT = Path("outputs/manuscript_M1/assets/fields")
GROUPS = ["genotype", "muscle", "compartment"]
METRICS = ["density", "fraction", "profile_area_um2", "feret_um", "nnd_um", "circularity"]
RGB = np.array([
    [6, 185, 225], [242, 125, 38], [167, 112, 225], [98, 193, 53],
    [237, 86, 148], [0, 187, 143], [252, 206, 39], [83, 136, 239],
    [224, 77, 77], [168, 205, 62], [200, 104, 187], [76, 195, 188],
], dtype=np.uint8)


def ranked_fields():
    """Rank unflagged, non-overlapping fields against their entire group."""
    folder = ROOT / "results/measurements"
    df = pd.read_csv(folder / "fields.csv").query('view == "primary"').merge(
        pd.read_csv(folder / "tissue_qc.csv"), on="field_id", validate="one_to_one")
    percentiles = df.groupby(GROUPS)[METRICS].rank(pct=True)
    df["distance"] = ((percentiles - .5).pow(2).mean(axis=1, skipna=False)) ** .5
    return df[
        ~df.component.duplicated(keep=False) & ~df.needs_review &
        (df["count"] >= 5) & df.distance.notna() &
        ((df.compartment == "IMF") | (df.excluded_fraction >= .01))
    ].sort_values(["distance", "field_id"])


def select():
    """Choose sets from the same rat within genotype. Rotate WT samples between
    sets, using the next unused field for repeat appearances. DMD S1 has no
    unflagged singleton TA SS field with complete values for these metrics.
    """
    candidates = ranked_fields()
    batches = ["WT_S1", "DMD_S3", "WT_S3", "DMD_S2", "WT_S1", "WT_S3", "WT_S2"]
    result = []
    for index, rat in enumerate(batches):
        rank = batches[:index].count(rat)
        serial = sum(item.split("_")[0] == rat.split("_")[0] for item in batches[:index+1])
        selected = candidates[candidates.rat == rat].groupby(GROUPS).nth(rank)
        assert len(selected) == 4
        for r in selected.itertuples():
            stem = f"{r.genotype}_{r.muscle}_{r.compartment}_{serial}"
            result.append((stem, r))
    # Additional fields for panels requiring visible mitochondria at the
    # sarcolemmal margin. Select from the same shortlist after visual review.
    for stem, field in [("DMD_TA_SS_3", 249), ("WT_TA_SS_6", 370), ("WT_EOM_SS_6", 455)]:
        row = next(candidates[candidates.field_id == field].itertuples())
        assert stem.startswith(f"{row.genotype}_{row.muscle}_{row.compartment}_")
        result.append((stem, row))
    return result


def paint(gray, labels, instances):
    """Use a masked blend and an inward contour. Never alter background pixels."""
    lut = np.zeros((int(labels.max()) + 1, 3), np.uint8)
    assigned = []
    for row in instances.sort_values("Area", ascending=False).itertuples():
        nearby = sorted(assigned, key=lambda a: (a[0]-row.x_px)**2 + (a[1]-row.y_px)**2)
        avoid = {a[2] for a in nearby[:6]}
        start = (len(assigned) + row.field_id) % len(RGB)
        k = next((start+i) % len(RGB) for i in range(len(RGB)) if (start+i) % len(RGB) not in avoid)
        assigned.append((row.x_px, row.y_px, k))
        lut[row.Id] = RGB[k, ::-1]  # OpenCV writes BGR
    canvas = cv.cvtColor(gray, cv.COLOR_GRAY2BGR)
    mask = labels > 0
    fill = lut[labels[mask]]
    canvas[mask] = cv.addWeighted(canvas[mask], .53, fill, .47, 0)
    rim = mask & (cv.morphologyEx(labels, cv.MORPH_GRADIENT, np.ones((9, 9), np.uint8)) > 0)
    canvas[rim] = cv.addWeighted(canvas[rim], .35, lut[labels[rim]], .15, 0)
    return canvas


def focus(eligible, mask, tissue, ss, nm):
    """Pick a near-median intact instance in a 3.2 µm crop, including SS edge if possible."""
    boxes = find_objects(mask)
    width = round(3200/nm)
    height = round(width*13/17)
    integral = cv.integral((tissue == 0).astype(np.uint8))
    median = eligible.Minimum_Feret_Diameter.median()
    centre_x, centre_y = eligible.x_px.to_numpy(), eligible.y_px.to_numpy()
    candidates = []
    for p in eligible.itertuples():
        ys, xs = boxes[p.Id-1]
        # Try central and off-centre positions without modifying the original image.
        starts = lambda center, size: np.unique(np.clip(
            np.round(center-size*np.arange(.15, .86, .1)).astype(int), 0, len(tissue)-size))
        for x in starts(p.x_px, width):
            for y in starts(p.y_px, height):
                xx, yy = x+width, y+height
                margin = min(xs.start-x, xx-xs.stop, ys.start-y, yy-ys.stop)
                if margin < 0:
                    continue
                outside = (integral[yy, xx] + integral[y, x] - integral[yy, x] -
                           integral[y, xx]) / (width*height)
                neighbors = np.count_nonzero((centre_x > x+60) & (centre_x < xx-60) &
                                              (centre_y > y+60) & (centre_y < yy-60))
                score = (abs(p.Minimum_Feret_Diameter/median - 1) +
                         .10*max(0, 4-neighbors) + .002*max(0, 90-margin) +
                         .1*abs((p.x_px-x)/width-.5) + .1*abs((p.y_px-y)/height-.5))
                if ss:
                    score += 12*max(0, .09-outside) + 2*abs(.15-outside)
                candidates.append((score, dict(profile_id=p.Id, x_px=p.x_px, y_px=p.y_px,
                    xmin=xs.start, ymin=ys.start, xmax=xs.stop, ymax=ys.stop,
                    field_median_feret_um=median, profile_feret_um=p.Minimum_Feret_Diameter,
                    crop_x=x, crop_y=y, crop_w=width, crop_h=height)))
    return min(candidates, key=lambda c: c[0])[1]


def save(path, array):
    assert cv.imwrite(str(path), array, [cv.IMWRITE_PNG_COMPRESSION, 1])
    assert np.array_equal(array, cv.imread(str(path), cv.IMREAD_UNCHANGED))


def render(record, profiles, model, checks, *, dest=OUT):
    stem, row = record
    field = f"{row.field_id:04}"
    src = ROOT / "Processed/filtered" / field
    cleaned = ROOT / "Processed/fields" / field
    info = json.loads((cleaned / "input.json").read_text())
    nm = float(info["nm"])
    assert all(info[k] == getattr(row, k) for k in GROUPS + ["rat", "path"])
    native = src / "native.tif"
    labels = cleaned / "labels_4-2.tif"
    native_hash = sha256(native.read_bytes()).hexdigest()
    labels_hash = sha256(labels.read_bytes()).hexdigest()
    assert native_hash == json.loads((src / "screened.json").read_text())["files"]["native.tif"]
    assert labels_hash == checks[str(row.field_id)]["inputs"][2]
    gray, mask = tifffile.imread(native), tifffile.imread(labels)
    tissue = cv.imread(str(cleaned / "tissue.png"), cv.IMREAD_GRAYSCALE)
    assert gray.shape == mask.shape == tissue.shape == (4096, 4096) and gray.dtype == np.uint8
    instances = profiles[profiles.field_id == row.field_id]
    assert len(instances) == row.raw_count and np.allclose(instances.nm, nm)
    assert set(instances.Id) == set(np.flatnonzero(np.bincount(mask.ravel()))) - {0}
    eligible = instances[instances.exclusion.isna()].merge(
        model[model.image == row.field_id][["Id", "Minimum_Feret_Diameter"]],
        on="Id", validate="one_to_one", how="outer", indicator=True)
    assert len(eligible) == row.count and eligible._merge.eq("both").all()
    region = focus(eligible, mask, tissue, row.compartment == "SS", nm)
    canvas = paint(gray, mask, instances)
    save(dest / f"{stem}_gray.png", gray)
    save(dest / f"{stem}_overlay.png", canvas)
    x, y, w, h = (region[k] for k in ("crop_x", "crop_y", "crop_w", "crop_h"))
    sample = cv.resize(canvas[y:y+h, x:x+w], (374, 286), interpolation=cv.INTER_AREA)
    tile = cv.copyMakeBorder(sample, 0, 28, 0, 4, cv.BORDER_CONSTANT, value=(255, 255, 255))
    cv.putText(tile, f"{stem}  #{field}  {row.sample}", (5, 306),
               cv.FONT_HERSHEY_SIMPLEX, .55, (0,0,0), 1, cv.LINE_AA)
    print(stem, field, "ready", flush=True)
    return dict(stem=stem, field_id=field, sample=row.sample, genotype=row.genotype,
                muscle=row.muscle, compartment=row.compartment, nm_per_px=nm,
                raw_count=row.raw_count, count=row.count, **region,
                width_px=gray.shape[1], height_px=gray.shape[0], percentile_rms=row.distance,
                dm3=row.path, dm3_sha256=info["sha256"], native=str(native),
                native_sha256=native_hash, labels=str(labels), labels_sha256=labels_hash), tile


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    cv.setNumThreads(1)
    profiles = pd.read_csv(ROOT / "results/measurements/measurements.csv")
    model = pd.read_csv(ROOT / "results/statistics/inputs/measurements_cleaned.csv")
    # Keep the M1 values in µm rather than the measurement table's native pixels.
    profiles = profiles.drop(columns=["Minimum_Feret_Diameter"])
    checks = json.loads((ROOT / "results/visualizations/statistics/overlay_qc/overlays.json")
                        .read_text())["fields"]
    rows = []
    tiles = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for row, tile in pool.map(lambda r: render(r, profiles, model, checks), select()):
            rows.append(row)
            tiles.append(tile)
    pd.DataFrame(rows).to_csv(OUT / "fields.csv", index=False)
    while len(tiles) % 4:
        tiles.append(np.full_like(tiles[0], 255))
    sheet = np.vstack([np.hstack(tiles[i:i+4]) for i in range(0, len(tiles), 4)])
    assert cv.imwrite(str(OUT / "crops.jpg"), sheet, [cv.IMWRITE_JPEG_QUALITY, 96])


if __name__ == "__main__":
    main()
