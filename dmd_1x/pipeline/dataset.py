"""Read the corrected inventory. Treat the SSD RAW tree as immutable."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
ROOT = PROJECT / "data/DMD_1X"
RESULTS = ROOT / "results"
INPUTS = RESULTS / "inputs"
FIELDS = ROOT / "Processed/fields"
FILTERED = ROOT / "Processed/filtered"
MEASUREMENTS = RESULTS / "measurements"
FILTERED_TABLES = RESULTS / "intermediate/filtered"
VIEW = RESULTS / "visualizations"
TESTS = RESULTS / "tests"
BENCH = TESTS / "segmentation_benchmark"
# The unfiltered masks are only for comparisons and optional cache import.
BASELINE = TESTS / "processed/baseline"
SOURCE = INPUTS
if not (INPUTS / "repeat.tsv").exists():
    SOURCE = Path(os.getenv("DMD_1X_INPUTS") or INPUTS).expanduser()
CONFIGS = {"4": (4,), "4-1": (1, 4), "4-2": (2, 4), "4-8": (4, 8), "4-1-2-8": (1, 2, 4, 8)}
SEED = 20261222
SIZE = 4096

# Preserve the original pilot order so that blinded review codes and cached
# masks continue to refer to the same fields.
PILOT_IDS = (
    5, 14, 22, 38, 42, 57, 62, 68, 96, 105, 107, 120,
    138, 141, 153, 154, 168, 174, 195, 206, 214, 216, 241, 242,
    268, 270, 274, 289, 304, 305, 317, 320, 332, 335, 362, 363,
    384, 385, 401, 407, 413, 414, 436, 437, 464, 465, 481, 494,
)


def read_table(path):
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh, delimiter="\t" if path.suffix == ".tsv" else ","))


def write_table(path, rows, columns=None):
    rows = list(rows)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=columns or list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def save_json(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def baseline_folder(row):
    return BASELINE / f"{int(row['id']):04d}"


def snapshot():
    """Keep the corrected acquisition tables beside the run, outside the viewer."""
    manifest = json.loads((INPUTS / "protocol.json").read_text())
    for key, name in (("inventory", "repeat.tsv"), ("overlaps", "overlaps.tsv")):
        src, dest = SOURCE / name, INPUTS / name
        if sha(src) != manifest[key]:
            raise ValueError(f"{name} changed after segmentation")
        if not dest.exists():
            tmp = dest.with_suffix(".tmp")
            shutil.copyfile(src, tmp)
            tmp.replace(dest)
        if sha(dest) != manifest[key]:
            raise ValueError(f"Inconsistent run snapshot for {name}")


def inventory():
    fields = read_table(SOURCE / "repeat.tsv")
    pairs = read_table(SOURCE / "overlaps.tsv")
    raw = ROOT / "RAW"
    names = {p.relative_to(raw).as_posix() for p in raw.rglob("*") if p.suffix.lower() == ".dm3"}
    if len(fields) != 498 or len(names) != 498 or names != {r["path"] for r in fields}:
        raise ValueError("The live DM3 tree does not match the corrected 498-field repeat.")
    if any((ROOT / x).is_symlink() for x in ("RAW", "Processed", "results")):
        raise ValueError("Expected distinct SSD directories.")
    by_id = {r["id"]: r for r in fields}
    if set(by_id) != {str(i) for i in range(1, 499)} or len({r["sha256"] for r in fields}) != 498:
        raise ValueError("Missing or repeated field in inventory")
    for r in fields:
        group, sample, comp, native, _name = Path(r["path"]).parts
        if (group.replace(" ", "_"), sample, comp, native) != (
            r["group"],
            "S" + r["number"],
            r["compartment"],
            "ME DATA",
        ):
            raise ValueError(r["path"])
        muscle, genotype = r["group"].split("_")
        if float(r["mag"]) != 4800 or float(r["nm"]) <= 0 or (raw / r["path"]).is_symlink():
            raise ValueError(r["path"])
        r.update(muscle=muscle, genotype=genotype, sample=sample, rat=f"{genotype}_{sample}")
    strata = Counter((r["rat"], r["muscle"], r["compartment"]) for r in fields)
    if len(strata) != 24 or min(strata.values()) < 2:
        raise ValueError(strata)
    if len(pairs) != 168 or len({(p["a"], p["b"]) for p in pairs}) != 168:
        raise ValueError("Unexpected overlap table for repeat")
    for p in pairs:
        a, b = by_id[p["a"]], by_id[p["b"]]
        if (a["path"], b["path"], a["group"], a["number"], p["accept"]) != (
            p["path_a"],
            p["path_b"],
            b["group"],
            b["number"],
            "1",
        ):
            raise ValueError(p["match_id"])
    return fields, pairs


def pilot(fields):
    """Reproduce the 48-field scale comparison, two fields per stratum."""
    by_id = {int(r["id"]): r for r in fields}
    return [by_id[i] for i in PILOT_IDS]


def raw_plane(row):
    from rsciio.digitalmicrograph._api import DigitalMicrographReader

    path = ROOT / "RAW" / row["path"]
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != row["sha256"]:
            raise ValueError(f"Different content at {path}")
        f.seek(0)
        dm = DigitalMicrographReader(f)
        dm.parse_file()
        data = dm.tags_dict["ImageList"]["TagGroup1"]["ImageData"]
        ax = data["Calibrations"]["Dimension"]
        block = data["Data"]
        if (
            data["Dimensions"] != {"Data0": SIZE, "Data1": SIZE}
            or data["DataType"] != 2
            or block["endian"] != "little"
            or ax["TagGroup0"] != ax["TagGroup1"]
            or ax["TagGroup0"]["Units"] != "µm"
            or not np.isclose(1000 * ax["TagGroup0"]["Scale"], float(row["nm"]))
        ):
            raise ValueError(f"Bad native calibration at {path}")
        f.seek(block["offset"])
        plane = np.fromfile(f, dtype="<f4", count=SIZE**2).reshape(SIZE, SIZE)
    if hashlib.sha256(plane).hexdigest() != row["pixel_sha256"] or not np.isfinite(plane).all():
        raise ValueError(f"Bad pixel array at {path}")
    return plane
