"""Generate the inventory and within-sample counting transforms from raw DM3s."""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory

from . import dataset
from .inventory import INVENTORY_COLUMNS, build_inventory
from .registration import OVERLAP_COLUMNS, build_overlaps


def _write(path, columns, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=columns, delimiter="\t", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)


def verify_inputs(folder: Path):
    """Check the DM3 projection and every accepted transform against the article."""
    for name, expected in (
        ("inventory.tsv", dataset.COUNTING_INVENTORY),
        ("overlaps.tsv", dataset.COUNTING_OVERLAPS),
    ):
        if dataset.sha(folder / name) != expected:
            raise ValueError(f"{name} differs from the article acquisition")


def prepare(raw=None, out=None, *, workers=4, verify=False):
    """Build from images alone. Publish the two TSVs together in a fresh directory."""
    raw = Path(raw or dataset.ROOT / "RAW")
    out = Path(out or dataset.INPUTS)
    if workers < 1:
        raise ValueError("workers must be positive")
    if raw.is_symlink() or not raw.is_dir():
        raise ValueError(f"Expected a regular RAW directory: {raw}")
    if out.resolve().is_relative_to(raw.resolve()):
        raise ValueError("Output must be outside RAW")
    if out.is_symlink() or out.exists():
        raise FileExistsError(
            f"Choose a new --out directory to preserve existing files at {out}"
        )
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".counting-", dir=out.parent) as tmp:
        cache = Path(tmp) / "frames"
        tables = Path(tmp) / "tables"
        tables.mkdir()
        fields = build_inventory(raw, cache, workers)
        print(
            f"Read {len(fields)} DM3 fields. Registering within each sample.",
            flush=True,
        )
        pairs = build_overlaps(fields, cache, workers)
        _write(tables / "inventory.tsv", INVENTORY_COLUMNS, fields)
        _write(tables / "overlaps.tsv", OVERLAP_COLUMNS, pairs)
        if verify:
            verify_inputs(tables)
            dataset.inventory(source=tables, raw=raw)
            print("Both counting inputs match the article acquisition.")
        tables.rename(out)
    print(f"Saved {len(fields)} fields and {len(pairs)} registrations in {out}")
