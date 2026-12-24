"""Generate review crops from the repeat's FOVs and a blinded, scale-enriched sample."""

from concurrent.futures import ThreadPoolExecutor

import cv2 as cv
import numpy as np
import pandas as pd
import tifffile
from scipy.ndimage import find_objects

from dmd_1x.pipeline.dataset import BASELINE, TESTS, VIEW, save_json, sha

BASE = TESTS / "measurements/4-2"
OUT = TESTS / "false_positive_screen/4-2"
REPORT = VIEW / "comparisons/triage/4-2"
KEY = ["field_id", "Id"]
SEED = 23041


def primary():
    raw = pd.read_csv(BASE / "measurements.csv")
    clean = pd.read_csv(BASE / "measurements_cleaned.csv")
    clean = clean[clean["view"] == "primary"]
    df = raw[raw.exclusion.isna()].copy()
    if (
        df.duplicated(KEY).any()
        or clean.duplicated(KEY).any()
        or set(df.set_index(KEY).index) != set(clean.set_index(KEY).index)
        or not df.candidate.eq("4-2").all()
        or len(df) != 7953
    ):
        raise ValueError("Unexpected primary cohort")
    return df


def sample(df):
    # Draw up to eight per stratum, shuffle, and hide metadata in the sheets.
    out = (
        df.sample(frac=1, random_state=SEED)
        .groupby(["rat", "muscle", "compartment", "scale_votes"])
        .head(8)
        .sample(frac=1, random_state=SEED + 1)[KEY]
        .copy()
    )
    out["code"] = np.arange(1, len(out) + 1)
    return out


def crop(im, mask, bounds, size=320):
    y, x = bounds
    extent = max(y.stop - y.start, x.stop - x.start)
    side = max(220, int(extent * 1.65))
    left = (x.start + x.stop - side) // 2
    top = (y.start + y.stop - side) // 2
    roi = im[max(0, top) : top + side, max(0, left) : left + side]
    tile = cv.copyMakeBorder(
        roi,
        max(0, -top),
        max(0, top + side - im.shape[0]),
        max(0, -left),
        max(0, left + side - im.shape[1]),
        cv.BORDER_CONSTANT,
        value=32,
    )
    tile = cv.resize(
        tile, (size, size), interpolation=cv.INTER_AREA if side > size else cv.INTER_LINEAR
    )
    contours = cv.findContours(mask.astype("uint8"), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]
    p = max(contours, key=cv.contourArea).reshape(-1, 2)
    p = ((p + [x.start - left + 0.5, y.start - top + 0.5]) * size / side).astype("float32")
    path = cv.approxPolyDP(p, 0.85, True).reshape(-1, 2).round().astype(int)
    return tile, side, "M" + " ".join(f"{a},{b}" for a, b in path) + "Z"


def field_crops(job):
    fid, rows = job
    d = BASELINE / f"{fid:04d}"
    image = tifffile.imread(d / "corrected.tif")
    labels = tifffile.imread(d / "labels_4-2.tif")
    bounds = find_objects(labels)
    for r in rows.itertuples():
        box = bounds[r.Id - 1]
        mask = labels[box] == r.Id
        if mask.sum() != r.Area:
            raise ValueError((fid, r.Id))
        tile, side, outline = crop(image, mask, box)
        name = f"images/{fid:04d}-{r.Id}.jpg"
        if not cv.imwrite(str(REPORT / name), tile, [cv.IMWRITE_JPEG_QUALITY, 94]):
            raise OSError(name)
        yield {
            "field_id": fid,
            "Id": r.Id,
            "thumb": name,
            "outline": outline,
            "width_um": round(side * r.nm / 1000, 5),
            "jpg_sha": sha(REPORT / name),
        }


def sheets(subset, prefix):
    """Show an unobscured interior, thin cyan outline, anonymous consecutive ID."""
    destination = REPORT / "sheets"
    destination.mkdir(exist_ok=True, parents=True)
    codes = list(subset.itertuples())
    for i in range(0, len(codes), 24):
        sheet = np.full((4 * 324, 6 * 324, 3), 23, "uint8")
        for j, r in enumerate(codes[i : i + 24]):
            tile = cv.imread(str(REPORT / r.thumb))
            pts = np.fromstring(r.outline[1:-1].replace(",", " "), sep=" ", dtype="int32").reshape(
                -1, 2
            )
            cv.polylines(tile, [pts], True, (255, 225, 12), 1, cv.LINE_AA)
            cv.rectangle(tile, (0, 0), (62, 28), (20, 20, 20), -1)
            cv.putText(
                tile,
                str(r.code),
                (4, 22),
                cv.FONT_HERSHEY_SIMPLEX,
                0.77,
                (255, 255, 255),
                2,
                cv.LINE_AA,
            )
            y, x = j // 6 * 324, j % 6 * 324
            sheet[y : y + 320, x : x + 320] = tile
        if not cv.imwrite(
            str(destination / f"{prefix}{1 + i // 24:02d}.jpg"),
            sheet,
            [cv.IMWRITE_JPEG_QUALITY, 94],
        ):
            raise OSError(prefix)


def make(job):
    return list(field_crops(job))


def run():
    cv.setNumThreads(1)
    df = primary()
    OUT.mkdir(exist_ok=True, parents=True)
    (REPORT / "images").mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(12) as pool:
        crops = pd.DataFrame([r for rs in pool.map(make, df.groupby("field_id")) for r in rs])
    crops.to_csv(OUT / "crops.csv", index=False)
    key = sample(df)
    key.to_csv(OUT / "key.csv", index=False)
    save_json(
        OUT / "sources.json",
        {s: sha(BASE / s) for s in ("measurements.csv", "measurements_cleaned.csv")},
    )
    print(len(crops), len(key), flush=True)
    sheets(key.merge(crops, on=KEY, validate="1:1"), "dev")


if __name__ == "__main__":
    run()
