"""Read the DMD 1× DM3 acquisition and prepare linear images for field registration."""

from __future__ import annotations

import hashlib
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import cv2
import numpy as np
from rsciio.digitalmicrograph._api import DigitalMicrographReader

from .dataset import SIZE

INVENTORY_COLUMNS = (
    "id",
    "acquired",
    "group",
    "number",
    "compartment",
    "folder",
    "path",
    "sha256",
    "pixel_sha256",
    "frame1024_sha256",
    "nm",
    "mag",
    "x",
    "y",
)
_EPOCH = datetime(1601, 1, 1, tzinfo=UTC)
_LOCAL_TIME = ZoneInfo("Europe/Paris")


def _labels(relative: Path) -> dict[str, str]:
    """Take the sample and compartment from the study directory layout."""
    if len(relative.parts) != 5:
        raise ValueError(f"Unexpected DM3 path: {relative}")
    condition, sample, compartment, native, _ = relative.parts
    if (
        condition not in {"TA WT", "TA DMD", "EOM WT", "EOM DMD"}
        or sample not in {"S1", "S2", "S3"}
        or compartment not in {"SS", "IMF"}
        or native != "ME DATA"
    ):
        raise ValueError(f"Unexpected DM3 path: {relative}")
    return {
        "group": condition.replace(" ", "_"),
        "number": sample[1:],
        "compartment": compartment,
        "folder": f"{compartment}_{sample[1:]}",
        "path": relative.as_posix(),
    }


def _header(path: Path, raw: Path):
    if path.resolve() != path:
        raise ValueError(f"Expected a regular DM3 file under RAW: {path}")
    row = _labels(path.relative_to(raw))
    with path.open("rb") as stream:
        reader = DigitalMicrographReader(stream)
        reader.parse_file()
        image = reader.tags_dict["ImageList"]["TagGroup1"]
    data, tags = image["ImageData"], image["ImageTags"]
    block = data["Data"]
    axes = data["Calibrations"]["Dimension"]
    if (
        data["Dimensions"] != {"Data0": SIZE, "Data1": SIZE}
        or data["DataType"] != 2
        or block["endian"] != "little"
        or block["size_bytes"] != SIZE * SIZE * 4
        or block["offset"] < 0
        or block["offset"] + block["size_bytes"] > path.stat().st_size
        or axes["TagGroup0"] != axes["TagGroup1"]
        or axes["TagGroup0"]["Units"] != "µm"
    ):
        raise ValueError(f"Bad DM3 image layout or calibration: {path}")
    scope = tags["Microscope Info"]
    stage = scope["Stage Position"]
    nm = 1000 * axes["TagGroup0"]["Scale"]
    mag = scope["Indicated Magnification"]
    x, y = stage["Stage X"], stage["Stage Y"]
    if mag != 4800 or nm <= 0 or not np.isfinite([nm, x, y]).all():
        raise ValueError(
            f"Bad DM3 magnification, pixel scale or stage position: {path}"
        )
    # Windows FILETIME uses 100 ns ticks. Keep the UTC order and report local time.
    ticks = int(tags["DataBar"]["Acquisition Time (OS)"])
    acquired = _EPOCH + timedelta(microseconds=ticks // 10)
    row.update(
        acquired=acquired.astimezone(_LOCAL_TIME).isoformat(timespec="microseconds"),
        nm=str(nm),
        mag=str(mag),
        x=str(x),
        y=str(y),
    )
    return acquired, path, block["offset"], row


def _frame(index, header, cache):
    _, path, offset, row = header
    data = path.read_bytes()
    pixels = np.frombuffer(data, dtype="<f4", count=SIZE * SIZE, offset=offset).reshape(
        SIZE, SIZE
    )
    if not np.isfinite(pixels).all():
        raise ValueError(f"Nonfinite DM3 image: {path}")
    frame = cv2.resize(pixels, (1024, 1024), interpolation=cv2.INTER_AREA)
    if not np.isfinite(frame).all() or frame.max() == frame.min():
        raise ValueError(f"Unusable registration image: {path}")
    with (cache / f"{index}.npy").open("xb") as stream:
        np.save(stream, frame, allow_pickle=False)
    row.update(
        id=str(index),
        sha256=hashlib.sha256(data).hexdigest(),
        pixel_sha256=hashlib.sha256(pixels).hexdigest(),
        frame1024_sha256=hashlib.sha256(frame).hexdigest(),
    )
    return {key: row[key] for key in INVENTORY_COLUMNS}


def build_inventory(raw: Path, cache: Path, workers: int = 4) -> list[dict[str, str]]:
    """Return TSV rows ordered by acquisition and write temporary <id>.npy frames.

    Pass the RAW directory and a separate scratch directory. Stage X and Y are
    the microscope coordinates in µm. Registration frames are 1024² float32.
    """
    raw, cache = Path(raw).resolve(strict=True), Path(cache).resolve()
    if workers < 1:
        raise ValueError("workers must be positive")
    if cache.is_relative_to(raw):
        raise ValueError("The registration cache must be outside RAW")
    files = sorted(
        p for p in raw.rglob("*") if p.suffix.lower() == ".dm3" and p.is_file()
    )
    if not files:
        raise ValueError(f"No DM3 fields found in {raw}")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        headers = sorted(pool.map(lambda p: _header(p, raw), files), key=lambda h: h[0])
        if len({h[0] for h in headers}) != len(headers):
            raise ValueError("Field IDs require distinct acquisition timestamps")
        cache.mkdir(parents=True, exist_ok=True)
        return list(pool.map(lambda item: _frame(*item, cache), enumerate(headers, 1)))
